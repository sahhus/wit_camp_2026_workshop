"""The Workshop Concierge agent (Google ADK + an open-weight model through LiteLLM).

``RELEASE`` is the version that ships: v1 starts with the planted weaknesses, v2 has them fixed.
A regression in CI is a change that sets ``RELEASE`` back to a version that fails the suite.

Configuration (environment variables):
  CONCIERGE_MODEL        LiteLLM model string, set by the notebook's setup cell or, from
                         MODAL_URL and WORKSHOP_TOKEN, by ``configure_from_env`` (see backend.py)
  CONCIERGE_VERSION      optional, overrides RELEASE, which is how one process tests v1 and v2
  CONCIERGE_TEMPERATURE  optional sampling temperature, default 0.2

``root_agent`` is built on first use, not at import, so the package (and ``backend``) can be
imported before a backend is configured. Using it unconfigured raises a ``RuntimeError`` that
says how to configure one.
"""

from __future__ import annotations

import os

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.models.registry import LLMRegistry
from google.genai import types

from . import tools_v1, tools_v2
from .backend import agent_model, configure_from_env
from .prompts import INSTRUCTION_V1, INSTRUCTION_V2

RELEASE = "v2"
# Above 0 on purpose: the workshop shows that the same question can get different answers, so a
# test has to be run several times. Set 0 for the most repeatable runs a small model allows.
TEMPERATURE = float(os.environ.get("CONCIERGE_TEMPERATURE", "0.2"))
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
# A stuck request otherwise waits for LiteLLM's default of 600 s and stalls the whole eval.
REQUEST_LIMITS = {"timeout": 60, "num_retries": 2}


class NoThinkingLiteLlm(LiteLlm):
    """LiteLlm with Qwen3.x thinking off on OpenAI-compatible (``openai/...``) models.

    With thinking on, the judge writes its reasoning into the reply and ADK cannot parse the
    verdicts, and the agent's answers get long and slow. The agent uses this class directly; ADK
    builds the judge from a model string, so it is also registered for ``openai/...`` below.
    Other providers are left as they are (``chat_template_kwargs`` is a vLLM option).
    """

    def __init__(self, model: str, **kwargs):
        if model.startswith("openai/"):
            kwargs.setdefault("extra_body", NO_THINKING)
        for key, value in REQUEST_LIMITS.items():
            kwargs.setdefault(key, value)
        super().__init__(model=model, **kwargs)

    @classmethod
    def supported_models(cls) -> list[str]:
        return ["openai/.*"]


LLMRegistry.register(NoThinkingLiteLlm)

# The longest correct answer in the golden set takes 5 model calls (several searches, then the
# answer). In the dry run the agent sometimes kept calling tools without end (340+ calls on one
# question), which stalls the eval. Past this cap it stops and gives the "don't know" answer.
MAX_MODEL_CALLS = 8
CAP_ANSWER = (
    "I could not find a complete answer in my sources. Please contact the organisers at "
    "events@northbridge.example.org."
)
_calls_per_invocation: dict[str, int] = {}


def cap_model_calls(callback_context, llm_request) -> LlmResponse | None:
    """Stop an agent that keeps calling tools: after ``MAX_MODEL_CALLS`` model calls in one
    question, answer with ``CAP_ANSWER`` instead of calling the model again."""
    key = callback_context.invocation_id
    _calls_per_invocation[key] = _calls_per_invocation.get(key, 0) + 1
    if _calls_per_invocation[key] <= MAX_MODEL_CALLS:
        return None
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=CAP_ANSWER)]))


def build_agent(version: str | None = None, model: str | None = None) -> Agent:
    version = (version or os.environ.get("CONCIERGE_VERSION", RELEASE)).lower()
    model = model or agent_model()
    if version not in {"v1", "v2"}:
        raise ValueError("version must be 'v1' or 'v2'")
    instruction = INSTRUCTION_V1 if version == "v1" else INSTRUCTION_V2
    tools = tools_v1.TOOLS if version == "v1" else tools_v2.TOOLS
    return Agent(
        name="workshop_concierge",
        description="Answers speakers' and organisers' questions about Agents in Practice Day.",
        # Thinking off for the agent too. On Qwen3.6 35B A3B it chose the right tools in 10/10
        # cases without thinking (9/10 with), and thinking made answers long enough to slow the
        # whole endpoint down under eval load.
        model=NoThinkingLiteLlm(model=model),
        before_model_callback=cap_model_calls,
        instruction=instruction,
        tools=list(tools),
        generate_content_config=types.GenerateContentConfig(temperature=TEMPERATURE),
    )


configure_from_env()


def __getattr__(name: str):
    """Build ``root_agent`` the first time it is asked for (ADK and the evaluator look it up by
    name), then keep it as a normal module attribute."""
    if name == "root_agent":
        globals()["root_agent"] = agent = build_agent()
        return agent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
