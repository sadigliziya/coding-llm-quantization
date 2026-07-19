"""Request/response schemas.

Pydantic does the validation - types, ranges, unknown-field rejection - so a bad
request becomes a structured error before the model is touched. app.py turns
those into 400s.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator
from .config import ModelConfig

# Used when a request omits temperature. top_p/top_k have no default - if the
# caller omits them, model_runner drops them so transformers' defaults win.
DEFAULT_TEMPERATURE = 1


class GenerationParams(BaseModel):
    """Sampling parameters. ``max_new_tokens`` is required; the rest are
    optional. Ranges are validated here so bad values are rejected with a 400
    rather than crashing generation."""

    # Reject unknown fields (-> 400) so typos in a sweep config surface early.
    model_config = ConfigDict(extra="forbid")

    max_new_tokens: int = Field(gt=0)  # required: caller states the token budget
    # temperature -> DEFAULT_TEMPERATURE; top_p/top_k -> transformers' defaults.
    temperature: Optional[float] = Field(default=None, ge=0)
    top_p: Optional[float] = Field(default=None, gt=0, le=1)
    top_k: Optional[int] = Field(default=None, gt=0)


class GenerateRequest(BaseModel):
    """Input to POST /generate."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, description="The coding prompt to generate from.")
    generation_params: GenerationParams
    # Optional system turn prepended ahead of the user prompt. Omitted -> the
    # only system prompt is whatever the model's chat template supplies.
    system_prompt: Optional[str] = Field(
        default=None, description="Optional system prompt prepended to the conversation."
    )

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be empty or whitespace only")
        return value

    @field_validator("system_prompt")
    @classmethod
    def _system_prompt_not_blank(cls, value: Optional[str]) -> Optional[str]:
        # A blank "" is a caller mistake, distinct from omitting the field (None).
        if value is not None and not value.strip():
            raise ValueError("system_prompt must not be empty or whitespace only")
        return value


class Message(BaseModel):
    """One turn in the chat-format conversation.

    Covers plain user/assistant turns plus the agent-loop turns: an assistant
    turn requesting tools (carries tool_calls, content may be empty) and a
    role="tool" turn carrying a tool's output. extra="allow" lets whatever the
    chat template round-trips (e.g. tool_call_id) survive without a schema bump.
    """

    model_config = ConfigDict(extra="allow")

    role: str
    content: str = ""  # "" so a tool-only assistant turn is still valid
    # OpenAI-style {"type": "function", "function": {...}}, assistant turns only.
    tool_calls: Optional[List[dict]] = None
    name: Optional[str] = None  # role="tool" turns: which tool produced this


class Performance(BaseModel):
    """Metrics measured during generation.

    extra="allow" so a metric not yet declared here (e.g. a future
    time_to_first_token_s) still round-trips. The fields below are the ones
    model_runner always fills in.
    """

    model_config = ConfigDict(extra="allow")

    total_generation_time_s: float
    output_tokens: int
    tokens_per_second: float
    # Prefill accounting; Optional so older records still validate. input_tokens
    # is the first prompt, total_input_tokens sums every turn's prompt.
    input_tokens: Optional[int] = None
    total_input_tokens: Optional[int] = None
    # Agent-loop counters (1/0 for a plain call).
    model_calls: Optional[int] = None
    tool_calls: Optional[int] = None
    # Loop hit max_tool_iterations and a tool-free answer was forced.
    forced_final_answer: Optional[bool] = None
    # Final answer cut off at max_new_tokens instead of an EOS token.
    final_answer_truncated: Optional[bool] = None
    # Peak CUDA MB over the request, summed across GPUs; 0.0 on CPU. The headline
    # number for comparing quantization / pruning configs.
    peak_gpu_memory_mb: Optional[float] = None
    per_call: Optional[List[dict]] = None  # per-model-call breakdown, turn by turn


class GenerateResponse(BaseModel):
    """Output of POST /generate."""

    # The fixed startup config, echoed back for bookkeeping.
    configuration: ModelConfig
    conversation: List[Message]
    performance: Performance
