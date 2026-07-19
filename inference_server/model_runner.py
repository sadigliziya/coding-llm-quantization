"""Model loading and text generation.

The model is loaded at server startup and reused for every
request. All Hugging Face / torch specifics should be in this script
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
from .schemas import (
    DEFAULT_TEMPERATURE,
    GenerationParams,
)

logger = logging.getLogger(__name__)


@dataclass
class _TurnResult:
    """Result of a single ``_generate_once`` call — one turn of the agent loop.

    Carries the per-turn measurements the aggregate ``performance`` dict is built
    from, so the loop stays readable and every new metric has one obvious home.
    """

    text: str
    input_tokens: int  # prompt tokens fed to this generation (the prefill size)
    output_tokens: int  # newly generated tokens this turn
    elapsed_s: float
    # True when this turn stopped because it hit max_new_tokens rather than
    # emitting an end-of-sequence token — i.e. the output was truncated.
    hit_token_budget: bool


class ModelRunner:
    """Loads the model & tokenizer, then handles the generation.
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._tokenizer = None
        self._model = None
        self._ready = False
        # Resolve configured tool names into callables once, up front. Empty
        # unless the server was launched with --tools; empty means the agent
        # loop degenerates to a single plain generation (the original behaviour).
        self._tools: List[Tool] = get_tools(config.tools)
        self._tools_by_name: Dict[str, Tool] = {t.name: t for t in self._tools}
        # Build the parser for the model's tool-call syntax once. Tool calls
        # arrive as text (the tags are ordinary text, not special tokens, so
        # they survive decode(skip_special=True)). Which parser depends on the
        # configured tool_format; see build_tool_parser.
        self._parse_tool_output = build_tool_parser(
            config.tool_format, config.tool_call_pattern
        )

    @property
    def is_ready(self) -> bool:
        return self._ready

    def _resolve_dtype(self) -> "torch.dtype":
        """Resolve config.dtype to a concrete torch dtype.

        A concrete dtype ("float16"/"bfloat16"/"float32") maps straight through.
        "auto" defers to the hardware known only at load time: fp32 on CPU, else
        bf16 when the GPU supports it natively (Ampere+), else fp16. This keeps
        the server working across environments — notably the T4/P100 on free
        Colab/Kaggle, which lack native bf16 — without the caller needing to know
        the GPU's compute capability.
        """
        if self.config.dtype != "auto":
            return getattr(torch, self.config.dtype)

        if self.config.device == "cpu":
            return torch.float32
        # Gate on compute capability, not torch.cuda.is_bf16_supported(): recent
        # PyTorch has that helper return True on Turing (T4) and other pre-Ampere
        # GPUs by counting *emulated* bf16, which is ~3x slower than native fp16
        # on those cards. Native bf16 starts at Ampere (sm_80, major >= 8); below
        # that we want fp16. This keeps "auto" fast on the T4/P100 common on free
        # Colab/Kaggle.
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
            return torch.bfloat16
        return torch.float16

    def load(self) -> None:
        """Load tokenizer and model onto the configured device"""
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

        # NOTE: pruning / KV-cache extension point. A future iteration inspects
        # self.config.pruning here (e.g. loads pre-pruned weights). Quantization
        # is wired below via GPTQConfig for pre-quantized (GPTQ) checkpoints.
        from_pretrained_kwargs = {"torch_dtype": torch_dtype}
        if quantization_config is not None:
            from_pretrained_kwargs["quantization_config"] = quantization_config

        # Placement: a device_map handed to from_pretrained (and, when set,
        # whether load() must still move the model with .to()). See
        # build_placement for the three cases.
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

        When ``system_prompt`` is given, the conversation is seeded with a
        ``role="system"`` turn ahead of the user prompt; otherwise the message
        list starts at the user turn and any system prompt comes only from the
        model's own chat template.

        Returns (conversation, performance_dict). ``conversation`` is a
        chat-format list of message dicts. Without tools it is simply
        ``[user, assistant]``. With tools it also contains the intermediate
        turns: an assistant turn carrying ``tool_calls`` and a ``role="tool"``
        turn carrying each tool's output — so the full trace of what the agent
        did is visible to the caller.

        The loop is: generate -> parse tool calls -> run tools -> append results
        -> generate again, until the model answers without calling a tool (or
        config.max_tool_iterations is hit, after which one final tool-free turn
        is forced so the conversation ends on an assistant reply).

        Raises on any generation failure; the HTTP layer catches that and
        returns a generic 500. Tool *execution* failures do not raise — they are
        fed back to the model as the tool's output so it can recover.
        """
        if not self._ready:
            # the HTTP layer should already guards this, but keep the
            # invariant local too.
            raise RuntimeError("generate() called before model was loaded")

        # Only advertise tools to the template when we actually have some; a
        # None here keeps the no-tools path byte-for-byte the original prompt.
        tools_schema = [t.json_schema() for t in self._tools] or None

        messages: List[Dict] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Peak-memory tracking spans the whole request (all agent-loop turns), so
        # reset the CUDA peak counters once here and read the high-water mark
        # after the loop. On CPU this is a no-op.
        _reset_peak_gpu_memory()

        # Per-turn measurements; the aggregate metrics below are derived from
        # these so an agent run remains inspectable turn by turn.
        turns: List[_TurnResult] = []
        tool_calls_made = 0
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

            # Assistant turn that requests tools: keep any prose it produced in
            # `content` and the structured calls in `tool_calls` (OpenAI shape,
            # which the chat template round-trips on the next iteration).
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
                tool_calls_made += 1
                messages.append({"role": "tool", "name": c["name"], "content": result})
        else:
            # Loop ran the full budget still asking for tools. Force one last
            # turn with tools withheld so the model has to commit to an answer.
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
            # Prefill accounting. input_tokens is the first turn's prompt (the
            # user/system request); total_input_tokens sums every turn's prompt,
            # which grows each agent round as tool output is appended.
            "input_tokens": turns[0].input_tokens if turns else 0,
            "total_input_tokens": total_input_tokens,
            # Agent-loop metrics: how many model generations ran and how many
            # tool invocations happened. Both are 1/0 for a plain no-tools call.
            "model_calls": len(turns),
            "tool_calls": tool_calls_made,
            # True when the loop exhausted max_tool_iterations and a final answer
            # had to be forced (tools withheld) rather than the model stopping on
            # its own — a sign the agent didn't converge.
            "forced_final_answer": forced_final_answer,
            # Whether the final answer was cut off at max_new_tokens rather than
            # ending on an EOS token — flags truncated outputs when reading them.
            "final_answer_truncated": turns[-1].hit_token_budget if turns else False,
            # Peak CUDA memory (MB) over the whole request, summed across visible
            # GPUs; 0.0 on CPU. The headline number for comparing the memory cost
            # of quantization / pruning / device-map configurations.
            "peak_gpu_memory_mb": _peak_gpu_memory_mb(),
            # Per-turn breakdown so an agent run can be analysed turn by turn.
            "per_call": [
                {
                    "input_tokens": t.input_tokens,
                    "output_tokens": t.output_tokens,
                    "time_s": t.elapsed_s,
                    "hit_token_budget": t.hit_token_budget,
                }
                for t in turns
            ],
            # Deferred metric — time_to_first_token_s needs a streaming generate
            # (TextIteratorStreamer + a worker thread); the current path decodes
            # the whole output at once, so TTFT isn't observable here yet.
        }
        return messages, performance

    def _generate_once(
        self, messages: List[Dict], params: GenerationParams, tools_schema
    ) -> _TurnResult:
        """Run one model generation over ``messages`` and return a
        :class:`_TurnResult` (decoded text plus this turn's measurements).

        This is the single-turn primitive the agent loop calls repeatedly.
        """
        # Format the conversation with the model's own chat template so we
        # respect whatever role markers / system prompt / tool syntax the model
        # expects. return_dict gives us a BatchEncoding (input_ids +
        # attention_mask) that we splat into generate(); passing the attention
        # mask is the correct way to call generate() and avoids the "no
        # attention mask set" warning.
        template_kwargs = {"tools": tools_schema} if tools_schema else {}
        # Send inputs to wherever the model's input side actually lives. With
        # device_map="auto" the model can span several GPUs; self._model.device
        # reports the device of the first (embedding) layer, so inputs and the
        # first weight matrix are co-located. In single-device mode this equals
        # self.config.device, so it's a no-op there.
        inputs = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **template_kwargs,
        ).to(self._model.device)

        gen_kwargs = self._build_gen_kwargs(params)

        # NOTE: KV-cache-eviction extension point. A future iteration wires
        # self.config.kv_cache_eviction into the generate() call here (e.g. a
        # custom cache implementation or generation-time hooks). For now we use
        # the default full KV cache.

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - start

        # Only decode the newly generated tokens, not the prompt.
        prompt_len = int(inputs["input_ids"].shape[-1])
        new_token_ids = output_ids[0][prompt_len:]
        n_new = int(new_token_ids.shape[-1])
        text = self._tokenizer.decode(new_token_ids, skip_special_tokens=True)
        # If the model emitted exactly its token budget it almost certainly ran
        # out of room rather than stopping on EOS, so treat the output as
        # truncated. (An exact-fit natural stop is possible but vanishingly rare
        # and harmless to flag.)
        hit_token_budget = n_new >= params.max_new_tokens
        return _TurnResult(
            text=text,
            input_tokens=prompt_len,
            output_tokens=n_new,
            elapsed_s=elapsed,
            hit_token_budget=hit_token_budget,
        )

    def _build_gen_kwargs(self, params: GenerationParams) -> Dict:
        """Translate the request's GenerationParams into generate() kwargs."""
        # max_new_tokens is required by the request schema, so it is always set.
        gen_kwargs = {
            "max_new_tokens": params.max_new_tokens,
            "pad_token_id": self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
        }
        # temperature falls back to DEFAULT_TEMPERATURE when omitted; == 0 means
        # deterministic/greedy, so sampling params only apply when sampling.
        temperature = params.temperature if params.temperature is not None else DEFAULT_TEMPERATURE
        if temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            # Only forward top_p / top_k when the caller set them; otherwise
            # leave them out so transformers' own defaults apply.
            if params.top_p is not None:
                gen_kwargs["top_p"] = params.top_p
            if params.top_k is not None:
                gen_kwargs["top_k"] = params.top_k
        else:
            gen_kwargs["do_sample"] = False
        return gen_kwargs

    def _run_tool(self, name: str, arguments: Dict, messages: List[Dict]) -> str:
        """Execute a parsed tool call, returning its output as a string.

        Never raises: an unknown tool, bad arguments, or a tool that throws all
        become an error string that is handed back to the model as the tool's
        result, so the agent can read the failure and adapt on its next turn.

        ``messages`` (the conversation so far, NOT including this call's own
        result) is passed to the tool as ``_messages`` ONLY if its function
        signature declares that parameter - an opt-in via signature
        introspection so existing tools (execute_python,
        check_python_syntax, ...) are completely unaffected and never see
        it. check_security/verify_security_fix use this to warn the model
        when its current attempt is a regression vs. an earlier attempt in
        the same conversation - see
        security/PROPOSAL_regression_protection_for_agent.md.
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
    """Reset CUDA peak-memory counters on every visible GPU (no-op on CPU).

    Called at the start of each request so ``_peak_gpu_memory_mb`` reports the
    high-water mark for *that request* rather than the process lifetime.
    """
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def _peak_gpu_memory_mb() -> float:
    """Peak CUDA memory in MB since the last reset, summed across visible GPUs.

    Returns 0.0 on CPU. The sum (not the max) is used so a model sharded across
    several GPUs via ``device_map=auto`` reports its full footprint.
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
    """Decide how from_pretrained should place the model's weights.

    Returns ``(device_map, manual_to)`` where ``device_map`` is the value to
    pass as ``from_pretrained(device_map=...)`` (or ``None`` to omit it) and
    ``manual_to`` says whether :meth:`ModelRunner.load` must call
    ``model.to(device)`` afterwards. The three cases:

    * ``"auto"`` — accelerate shards the layers across every visible GPU
      (``device_map="auto"``); it owns placement, so no manual ``.to()`` (and
      calling ``.to()`` on a dispatched model raises). Composes with
      quantization: the same map spreads the quantized shards. This is how a
      model too big for one card (e.g. a 4-bit 32B on 2xT4) is run.
    * ``"single"`` + quantized — the GPTQ weights are placed on the one GPU via
      ``device_map={"": device}``; a post-load ``.to()`` on a quantized model
      raises, so no manual move.
    * ``"single"`` + unquantized — no ``device_map``; the model is constructed
      on CPU and :meth:`load` moves it with ``.to(device)``.
    """
    if device_map_mode == "auto":
        return "auto", False
    if quantized:
        return {"": device}, False
    return None, True


def build_quantization_config(
    quantization: Optional[Dict],
) -> Optional[GPTQConfig]:
    """Translate a config quantization descriptor into a GPTQConfig.

    Returns None when ``quantization`` is falsy (a full-precision checkpoint,
    loaded without a GPTQConfig). The descriptor is the dict produced by
    config.detect_quantization from the model path:

        {"bits": 4, "backend": "exllama_v2"}
        {"bits": 8, "backend": "triton"}

    The model is *already* GPTQ-quantized on disk; GPTQConfig here only tells
    transformers to load those quantized weights and which kernel backend to run
    them on. No quantization happens at load time and the compute dtype comes
    from the model's own --dtype, so — unlike the old bitsandbytes path — there
    is nothing to derive here.

    The GPTQ kernels (exllama_v2 / triton) load only when this config is handed
    to from_pretrained on a GPU; building the config itself is cheap.
    """
    if not quantization:
        return None
    return GPTQConfig(bits=quantization["bits"], backend=quantization["backend"])


ToolParser = Callable[[str], Tuple[str, List[Dict]]]


def build_tool_parser(tool_format: str, tool_call_pattern: str) -> ToolParser:
    """Return a parser ``text -> (assistant_content, [{"name", "arguments"}])``
    for the configured ``tool_format``.

    * ``"hermes"`` (default) — a JSON object per call, extracted by the
      ``tool_call_pattern`` regex (see :func:`_parse_tool_calls`). This covers
      Hermes / Qwen2.5-Instruct / Qwen3 with the default pattern, and
      Qwen2.5-Coder's ``<tools>{json}</tools>`` with a pattern override.
    * ``"qwen3_coder"`` — Qwen3-Coder's XML tags (see
      :func:`_parse_qwen3_coder`). ``tool_call_pattern`` is not used.

    All parsers share the return shape, so the agent loop is oblivious to the
    format; only the raw-output parsing differs.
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
    """Parse Qwen3-Coder's XML tool-call syntax.

    Returns ``(assistant_content, tool_calls)`` with the same shape as
    :func:`_parse_tool_calls`. When no ``<function=...>`` block is present the
    whole text is returned as content and the turn is a plain answer.
    """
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


# Fallback for models that skip tool_call_re's tags entirely and instead wrap
# the call in a plain markdown code fence, e.g. ```json\n{...}\n``` - live
# verified against Qwen2.5-Coder-7B-int8 on Kaggle (see
# security_eval/agent/tool_call_format_findings.md). Anchored to the whole (stripped)
# text rather than searched, so it only strips a fence that wraps the ENTIRE
# turn - a fenced JSON snippet embedded in a longer explanation is left alone,
# same as the bare-JSON fallback below only firing when the whole turn is JSON.
_FENCED_JSON_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def _parse_tool_calls(text: str, tool_call_re: "re.Pattern") -> Tuple[str, List[Dict]]:
    """Split model output into (assistant_content, tool_calls).

    ``tool_calls`` is a list of ``{"name", "arguments"}`` dicts, empty when the
    model isn't calling a tool — in which case ``assistant_content`` is the
    whole text and the caller treats the turn as a final answer.

    ``tool_call_re`` is the model's tool-call syntax (from the config), a
    compiled regex whose group(1) is the tool-call JSON. Recognises one or more
    such blocks, and falls back to a bare top-level JSON object - optionally
    wrapped in a ```json code fence - with a ``name`` field for models that
    omit the configured wrapper. Malformed blocks are ignored rather than
    erroring: a half-formed call is treated as plain text.
    """
    matches = list(tool_call_re.finditer(text))
    if matches:
        calls = _decode_calls(m.group(1) for m in matches)
        if calls:
            content = tool_call_re.sub("", text).strip()
            return content, calls
        return text, []

    # Fallback: some models emit a bare JSON object with no wrapping tags, or
    # only wrap it in a markdown code fence instead of tool_call_re's tags.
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
    """Parse tool-call JSON blobs into normalised {"name", "arguments"} dicts.

    Accepts ``arguments`` or ``parameters`` for the args object (both appear in
    the wild); silently drops any blob that isn't a JSON object with a string
    ``name`` and a dict of arguments.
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
