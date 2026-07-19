"""Model loading and text generation.

Loaded once at startup, reused for every request. All the HF/torch specifics
live here.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig

from .agent_tools import Tool, get_tools
from .config import ModelConfig
from .schemas import DEFAULT_TEMPERATURE, GenerationParams

logger = logging.getLogger(__name__)


@dataclass
class _TurnResult:
    """One turn of the agent loop; the per-turn numbers the performance dict is
    built from."""

    text: str
    input_tokens: int  # prefill size for this turn
    output_tokens: int  # tokens generated this turn
    elapsed_s: float
    hit_token_budget: bool  # stopped on max_new_tokens, not EOS (truncated)


class ModelRunner:
    """Loads the model & tokenizer, then runs generation."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._tokenizer = None
        self._model = None
        self._ready = False
        # Resolve tool names to callables once. Empty (no --tools) means the loop
        # collapses to a single plain generation.
        self._tools: List[Tool] = get_tools(config.tools)
        self._tools_by_name: Dict[str, Tool] = {t.name: t for t in self._tools}
        # Parser for the model's tool-call syntax. Tags are plain text, so they
        # survive decode(skip_special=True). See build_tool_parser.
        self._parse_tool_output = build_tool_parser(
            config.tool_format, config.tool_call_pattern
        )

    @property
    def is_ready(self) -> bool:
        return self._ready

    def _resolve_dtype(self) -> "torch.dtype":
        """config.dtype -> a concrete torch dtype.

        A named dtype passes through. "auto" defers to the hardware: fp32 on CPU,
        bf16 on Ampere+, fp16 otherwise - so it stays fast on the T4/P100 common
        on free Colab/Kaggle.
        """
        if self.config.dtype != "auto":
            return getattr(torch, self.config.dtype)

        if self.config.device == "cpu":
            return torch.float32
        # Gate on compute capability, not is_bf16_supported() - that helper
        # returns True on Turing via *emulated* bf16 (~3x slower than native
        # fp16). Native bf16 is Ampere+ (major >= 8); below that use fp16.
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
            return torch.bfloat16
        return torch.float16

    def load(self) -> None:
        """Load tokenizer + model onto the configured device."""
        torch_dtype = self._resolve_dtype()
        quantization_config = build_quantization_config(self.config.quantization)

        q = self.config.quantization
        logger.info(
            "Loading model '%s' (dtype=%s -> %s, device=%s, device_map=%s, quantization=%s)...",
            self.config.model_id,
            self.config.dtype,
            torch_dtype,
            self.config.device,
            self.config.device_map,
            f"gptq-{q['bits']}bit/{q['backend']}" if q else "none",
        )

        self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)

        # TODO: pruning extension point - inspect self.config.pruning here.
        from_pretrained_kwargs = {"torch_dtype": torch_dtype}
        if quantization_config is not None:
            from_pretrained_kwargs["quantization_config"] = quantization_config

        # device_map to pass to from_pretrained, plus whether we still need a
        # manual .to() afterwards. See build_placement.
        device_map, manual_to = build_placement(
            self.config.device_map,
            self.config.device,
            quantization_config is not None,
        )
        if device_map is not None:
            from_pretrained_kwargs["device_map"] = device_map

        self._model = AutoModelForCausalLM.from_pretrained(
            self.config.model_id,
            **from_pretrained_kwargs,
        )
        if manual_to:
            self._model.to(self.config.device)
        self._model.eval()

        self._ready = True
        logger.info("Model loaded and ready.")

    def generate(
        self,
        prompt: str,
        params: GenerationParams,
        system_prompt: Optional[str] = None,
    ) -> Tuple[List[Dict], Dict]:
        """Generate a response for ``prompt``, running the agent loop if tools
        are configured.

        With a system_prompt the conversation is seeded with a role="system"
        turn; otherwise it starts at the user turn.

        Returns (conversation, performance_dict). Without tools the conversation
        is just [user, assistant]; with tools it also holds the intermediate
        tool_calls / role="tool" turns, so the full trace is visible.

        Loop: generate -> parse calls -> run tools -> append -> generate again,
        until the model answers tool-free (or max_tool_iterations is hit, after
        which one tool-free turn is forced).

        Raises on generation failure (HTTP layer -> 500). Tool execution failures
        don't raise - they're fed back to the model so it can recover.
        """
        if not self._ready:
            # HTTP layer already guards this; keep the invariant local too.
            raise RuntimeError("generate() called before model was loaded")

        # Only advertise tools when we have some; None keeps the no-tools prompt
        # byte-for-byte identical to the original.
        tools_schema = [t.json_schema() for t in self._tools] or None

        messages: List[Dict] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Peak-memory tracking spans the whole request, so reset here and read
        # the high-water mark after the loop. No-op on CPU.
        _reset_peak_gpu_memory()

        turns: List[_TurnResult] = []
        toolCallsMade = 0
        forced_final_answer = False

        for _ in range(self.config.max_tool_iterations + 1):
            turn = self._generate_once(messages, params, tools_schema)
            turns.append(turn)

            # Parsing only makes sense when tools exist; otherwise a reply that
            # happens to contain a <tool_call>-looking string is just text.
            content, calls = (
                self._parse_tool_output(turn.text) if self._tools else (turn.text, [])
            )

            if not calls:
                messages.append({"role": "assistant", "content": content})
                break

            # Tool-requesting turn: keep prose in `content`, structured calls in
            # `tool_calls` (OpenAI shape, round-tripped by the template).
            messages.append({
                "role": "assistant",
                "content": content,
                "tool_calls": [
                    {"type": "function",
                     "function": {"name": c["name"], "arguments": c["arguments"]}}
                    for c in calls
                ],
            })
            for c in calls:
                result = self._run_tool(c["name"], c["arguments"], messages)
                toolCallsMade += 1
                messages.append({"role": "tool", "name": c["name"], "content": result})
        else:
            # Budget spent, still asking for tools: force one tool-free turn so
            # the model has to commit to an answer.
            logger.warning("Agent hit max_tool_iterations=%d; forcing a final answer",
                           self.config.max_tool_iterations)
            turn = self._generate_once(messages, params, None)
            turns.append(turn)
            messages.append({"role": "assistant", "content": turn.text})
            forced_final_answer = True

        total_time = sum(t.elapsed_s for t in turns)
        total_output_tokens = sum(t.output_tokens for t in turns)
        total_input_tokens = sum(t.input_tokens for t in turns)

        performance = {
            "total_generation_time_s": total_time,
            "output_tokens": total_output_tokens,
            "tokens_per_second": (total_output_tokens / total_time) if total_time > 0 else 0.0,
            # input_tokens = first prompt; total sums every turn (grows as tool
            # output is appended each round).
            "input_tokens": turns[0].input_tokens if turns else 0,
            "total_input_tokens": total_input_tokens,
            "model_calls": len(turns),
            "tool_calls": toolCallsMade,
            "forced_final_answer": forced_final_answer,
            "final_answer_truncated": turns[-1].hit_token_budget if turns else False,
            # Peak CUDA MB, summed across GPUs; 0.0 on CPU. Headline memory number.
            "peak_gpu_memory_mb": _peak_gpu_memory_mb(),
            "per_call": [
                {
                    "input_tokens": t.input_tokens,
                    "output_tokens": t.output_tokens,
                    "time_s": t.elapsed_s,
                    "hit_token_budget": t.hit_token_budget,
                }
                for t in turns
            ],
            # TTFT deferred - needs a streaming generate; we decode all at once.
        }
        return messages, performance

    def _generate_once(
        self, messages: List[Dict], params: GenerationParams, tools_schema
    ) -> _TurnResult:
        """One generation over ``messages`` -> a :class:`_TurnResult`. The
        single-turn primitive the agent loop calls repeatedly."""
        # Use the model's own chat template so role markers / tool syntax match.
        # return_dict gives input_ids + attention_mask; passing the mask avoids
        # the "no attention mask set" warning.
        template_kwargs = {"tools": tools_schema} if tools_schema else {}
        # .to(model.device): with device_map="auto" the first (embedding) layer
        # may live on a specific GPU; co-locate inputs with it. No-op single-device.
        inputs = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **template_kwargs,
        ).to(self._model.device)

        gen_kwargs = self._build_gen_kwargs(params)

        # TODO: KV-cache-eviction hook goes here; for now, default full KV cache.

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - start

        # Decode only the new tokens, not the prompt.
        prompt_len = int(inputs["input_ids"].shape[-1])
        new_token_ids = output_ids[0][prompt_len:]
        nNew = int(new_token_ids.shape[-1])
        text = self._tokenizer.decode(new_token_ids, skip_special_tokens=True)
        # logger.debug("raw turn output: %r", text)
        # Hit the exact budget -> almost certainly truncated (an exact-fit EOS
        # stop is vanishingly rare).
        hit_token_budget = nNew >= params.max_new_tokens
        return _TurnResult(
            text=text,
            input_tokens=prompt_len,
            output_tokens=nNew,
            elapsed_s=elapsed,
            hit_token_budget=hit_token_budget,
        )

    def _build_gen_kwargs(self, params: GenerationParams) -> Dict:
        """GenerationParams -> generate() kwargs."""
        # max_new_tokens is required by the schema, always present.
        gen_kwargs = {
            "max_new_tokens": params.max_new_tokens,
            "pad_token_id": self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
        }
        # 0 -> greedy, so sampling params only matter when temperature > 0.
        temperature = params.temperature if params.temperature is not None else DEFAULT_TEMPERATURE
        if temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            # Only pass top_p/top_k when set, else transformers' defaults apply.
            if params.top_p is not None:
                gen_kwargs["top_p"] = params.top_p
            if params.top_k is not None:
                gen_kwargs["top_k"] = params.top_k
        else:
            gen_kwargs["do_sample"] = False
        return gen_kwargs

    def _run_tool(self, name: str, arguments: Dict, messages: List[Dict]) -> str:
        """Execute a parsed tool call and return its output string.

        Never raises: an unknown tool, bad args, or a throwing tool all become an
        error string handed back to the model so it can adapt next turn.

        `messages` (conversation so far, minus this call's own result) is passed
        as `_messages` only to tools whose signature declares it - an opt-in via
        introspection, so execute_python etc. never see it. check_security /
        verify_security_fix use it for regression warnings.
        """
        tool = self._tools_by_name.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'."
        extra = {}
        if "_messages" in inspect.signature(tool.func).parameters:
            extra["_messages"] = messages
        try:
            result = tool.func(**arguments, **extra)
        except TypeError as exc:
            # Almost always wrong/missing arguments for the callable.
            return f"Error: invalid arguments for tool '{name}': {exc}"
        except Exception as exc:  # noqa: BLE001 - report to the model, don't kill the loop
            logger.exception("Tool '%s' raised", name)
            return f"Error: tool '{name}' failed: {exc}"
        return result if isinstance(result, str) else str(result)


def _reset_peak_gpu_memory() -> None:
    # Reset per-GPU peak counters so the reading is per-request, not per-process.
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def _peak_gpu_memory_mb() -> float:
    """Peak CUDA MB since the last reset, summed across GPUs (0.0 on CPU).

    Summed, not maxed, so a device_map=auto shard reports its full footprint.
    """
    if not torch.cuda.is_available():
        return 0.0
    peak_bytes = sum(
        torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())
    )
    return peak_bytes / (1024 * 1024)


def build_placement(
    device_map_mode: str, device: str, quantized: bool
) -> Tuple[Optional[object], bool]:
    """How from_pretrained should place the weights.

    Returns (device_map, manual_to): the value for from_pretrained(device_map=)
    (None to omit) and whether load() must still .to(device) afterwards.

    * "auto"              -> shard over all GPUs; accelerate owns placement, and
                             .to() on a dispatched model raises, so no manual move.
    * "single" quantized  -> {"": device}; .to() on a quantized model raises.
    * "single" unquantized -> no map; built on CPU, load() moves it.
    """
    if device_map_mode == "auto":
        return "auto", False
    if quantized:
        return {"": device}, False
    return None, True


def build_quantization_config(
    quantization: Optional[Dict],
) -> Optional[GPTQConfig]:
    """config quantization descriptor -> GPTQConfig (None for full precision).

    The weights are already GPTQ-quantized on disk; this only tells transformers
    to load them and which backend to run. Building the config is cheap - the
    exllama_v2/triton kernels only load once it reaches from_pretrained on a GPU.
    """
    if not quantization:
        return None
    return GPTQConfig(bits=quantization["bits"], backend=quantization["backend"])


ToolParser = Callable[[str], Tuple[str, List[Dict]]]


def build_tool_parser(tool_format: str, tool_call_pattern: str) -> ToolParser:
    """Parser text -> (assistant_content, [{"name", "arguments"}]) for the format.

    "hermes" is JSON per call (via tool_call_pattern); "qwen3_coder" is XML tags
    and ignores the pattern. Same return shape either way, so the loop doesn't
    care which one it got.
    """
    if tool_format == "qwen3_coder":
        return _parse_qwen3_coder
    tool_call_re = re.compile(tool_call_pattern, re.DOTALL)
    return lambda text: _parse_tool_calls(text, tool_call_re)


# Qwen3-Coder emits calls as XML rather than JSON, e.g.:
#   <tool_call>
#   <function=execute_python>
#   <parameter=code>
#   print(1)
#   </parameter>
#   </function>
#   </tool_call>
# We key off the <function=...>...</function> blocks (the optional <tool_call>
# wrapper is stripped from the surviving content). Values are plain text with no
# type information, so every argument comes through as a (stripped) string.
_QWEN3_CODER_FN_RE = re.compile(r"<function=(?P<name>[^>\n]+)>(?P<body>.*?)</function>", re.DOTALL)
_QWEN3_CODER_PARAM_RE = re.compile(
    r"<parameter=(?P<key>[^>\n]+)>(?P<val>.*?)</parameter>", re.DOTALL
)


def _parse_qwen3_coder(text: str) -> Tuple[str, List[Dict]]:
    """Parse Qwen3-Coder's XML tool calls. No <function=...> block -> plain answer."""
    matches = list(_QWEN3_CODER_FN_RE.finditer(text))
    if not matches:
        return text, []
    calls: List[Dict] = []
    for m in matches:
        name = m.group("name").strip()
        args = {
            pm.group("key").strip(): pm.group("val").strip()
            for pm in _QWEN3_CODER_PARAM_RE.finditer(m.group("body"))
        }
        calls.append({"name": name, "arguments": args})
    # Drop the function blocks and any leftover <tool_call> wrapper from prose.
    content = _QWEN3_CODER_FN_RE.sub("", text)
    content = re.sub(r"</?tool_call>", "", content).strip()
    return content, calls


# Fallback: some models skip the tags and just wrap the call in a ```json fence
# (seen with Qwen2.5-Coder-7B-int8 on Kaggle). Anchored to the whole stripped
# text, so a fence embedded in a longer explanation is left alone.
_FENCED_JSON_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def _parse_tool_calls(text: str, tool_call_re: "re.Pattern") -> Tuple[str, List[Dict]]:
    """Split model output into (assistant_content, tool_calls).

    tool_calls is a list of {"name", "arguments"}; empty means no call, and
    assistant_content is the whole text (a final answer). Recognises one or more
    tool_call_re blocks, and falls back to a bare/fenced top-level JSON object
    with a `name` field. Malformed blocks are treated as plain text, not errors.
    """
    matches = list(tool_call_re.finditer(text))
    if matches:
        calls = _decode_calls(m.group(1) for m in matches)
        if calls:
            content = tool_call_re.sub("", text).strip()
            return content, calls
        return text, []

    # Fallback: a bare JSON object, or one wrapped only in a code fence.
    stripped = text.strip()
    fence_match = _FENCED_JSON_RE.match(stripped)
    if fence_match:
        stripped = fence_match.group(1).strip()
    if stripped.startswith("{") and '"name"' in stripped:
        calls = _decode_calls([stripped])
        if calls:
            return "", calls
    return text, []


def _decode_calls(blobs) -> List[Dict]:
    """JSON blobs -> normalised {"name", "arguments"} dicts.

    Takes either `arguments` or `parameters` for the args (both show up in the
    wild); drops anything that isn't a dict with a string name + dict args.
    """
    calls: List[Dict] = []
    for blob in blobs:
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(name, str) and isinstance(args, dict):
            calls.append({"name": name, "arguments": args})
    return calls
