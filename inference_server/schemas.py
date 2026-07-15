"""Request and response schemas

Validation is declarative: Pydantic enforces types, ranges and rejects unknown
fields, so a malformed request is turned into a structured error *before* the
model is ever touched. app.py converts those validation errors into 400
responses.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import ModelConfig

# Default applied when a request omits temperature. Kept here so the server's
# behaviour is explicit and easy to tune in one place. top_p / top_k have no
# default here: when the caller omits them, model_runner leaves them out of the
# generate() call so transformers' own defaults apply.
DEFAULT_TEMPERATURE = 1


class GenerationParams(BaseModel):
    """Sampling parameters. ``max_new_tokens`` is required; the rest are
    optional. Ranges are validated here so bad values are rejected with a 400
    rather than crashing generation."""

    # extra="forbid" -> unknown fields are rejected with a validation error
    # (surfaced to the caller as 400). We choose rejection over silent
    # ignoring so typos in a sweep config are caught early.
    model_config = ConfigDict(extra="forbid")

    # Required: the caller must state a token budget explicitly.
    max_new_tokens: int = Field(gt=0)
    # Optional. temperature falls back to DEFAULT_TEMPERATURE; top_p / top_k
    # fall back to transformers' defaults (see model_runner.generate).
    temperature: Optional[float] = Field(default=None, ge=0)
    top_p: Optional[float] = Field(default=None, gt=0, le=1)
    top_k: Optional[int] = Field(default=None, gt=0)


class GenerateRequest(BaseModel):
    """Input to POST /generate."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, description="The coding prompt to generate from.")
    # Required: GenerationParams itself requires max_new_tokens, so the caller
    # must always supply generation_params with at least a token budget.
    generation_params: GenerationParams
    # Optional: when provided, seeds the conversation with a system turn ahead of
    # the user prompt. When omitted, behaviour is unchanged and any system prompt
    # comes only from the model's own chat template.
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
        # Reject an explicitly-supplied blank system prompt: sending "" or
        # whitespace is a caller mistake, distinct from omitting the field (None).
        if value is not None and not value.strip():
            raise ValueError("system_prompt must not be empty or whitespace only")
        return value


class Message(BaseModel):
    """One turn in the chat-format conversation.

    Covers plain user/assistant turns and the two agent-loop turns:
      * an assistant turn that *requests* tools carries ``tool_calls`` (and may
        have empty ``content``);
      * a ``role="tool"`` turn carries the tool's output in ``content`` and the
        tool's ``name``.

    ``extra="allow"`` keeps the shape forward-compatible with whatever a chat
    template rounds-trips (e.g. ``tool_call_id``) without a schema change.
    """

    model_config = ConfigDict(extra="allow")

    role: str
    # Defaults to "" so an assistant turn that only requests a tool (no prose)
    # is still a valid Message.
    content: str = ""
    # Present only on assistant turns that call tools; each entry is the
    # OpenAI-style {"type": "function", "function": {"name", "arguments"}} dict.
    tool_calls: Optional[List[dict]] = None
    # Present only on role="tool" turns: which tool produced this content.
    name: Optional[str] = None


class Performance(BaseModel):
    """Metrics measured during generation.

    ``extra="allow"`` keeps this forward-compatible: metrics not yet declared
    here (e.g. a future time_to_first_token_s) still round-trip. The declared
    fields below are the ones model_runner always populates.
    """

    model_config = ConfigDict(extra="allow")

    total_generation_time_s: float
    output_tokens: int
    tokens_per_second: float
    # Prefill accounting. Optional so responses predating these fields still
    # validate. input_tokens is the first turn's prompt size; total_input_tokens
    # sums every agent-loop turn's prompt (which grows as tool output is added).
    input_tokens: Optional[int] = None
    total_input_tokens: Optional[int] = None
    # Agent-loop counters. model_calls/tool_calls are 1/0 for a plain call.
    model_calls: Optional[int] = None
    tool_calls: Optional[int] = None
    # True when the agent loop exhausted max_tool_iterations and a tool-free
    # answer had to be forced (the agent didn't converge on its own).
    forced_final_answer: Optional[bool] = None
    # True when the final answer was cut off at max_new_tokens rather than
    # ending on an EOS token.
    final_answer_truncated: Optional[bool] = None
    # Peak CUDA memory (MB) over the request, summed across visible GPUs; 0.0 on
    # CPU. The headline metric for comparing quantization / pruning configs.
    peak_gpu_memory_mb: Optional[float] = None
    # Per-turn breakdown ({input_tokens, output_tokens, time_s, hit_token_budget}
    # per model call) so agent runs are inspectable turn by turn.
    per_call: Optional[List[dict]] = None


class GenerateResponse(BaseModel):
    """Output of POST /generate."""

    # The fixed startup config, echoed back for bookkeeping.
    configuration: ModelConfig
    conversation: List[Message]
    performance: Performance
