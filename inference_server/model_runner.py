"""Model loading and text generation.

The model is loaded at server startup and reused for every
request. All Hugging Face / torch specifics should be in this script
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .agent_tools import Tool, get_tools
from .config import ModelConfig
from .schemas import (
    DEFAULT_TEMPERATURE,
    GenerationParams,
)

logger = logging.getLogger(__name__)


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
        quantization_config = build_quantization_config(
            self.config.quantization, torch_dtype
        )

        logger.info(
            "Loading model '%s' (dtype=%s -> %s, device=%s, device_map=%s, quantization=%s)...",
            self.config.model_id,
            self.config.dtype,
            torch_dtype,
            self.config.device,
            self.config.device_map,
            self.config.quantization.get("mode") if self.config.quantization else "none",
        )

        self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)

        # NOTE: pruning / KV-cache extension point. A future iteration inspects
        # self.config.pruning here (e.g. loads pre-pruned weights). Quantization
        # is wired below via BitsAndBytesConfig.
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
        total_time = 0.0
        total_tokens = 0
        model_calls = 0
        tool_calls_made = 0

        for _ in range(self.config.max_tool_iterations + 1):
            text, n_new, elapsed = self._generate_once(messages, params, tools_schema)
            total_time += elapsed
            total_tokens += n_new
            model_calls += 1

            # Parsing only makes sense when tools exist; otherwise a reply that
            # happens to contain a <tool_call>-looking string is just text.
            content, calls = (
                self._parse_tool_output(text) if self._tools else (text, [])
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
                result = self._run_tool(c["name"], c["arguments"])
                tool_calls_made += 1
                messages.append({"role": "tool", "name": c["name"], "content": result})
        else:
            # Loop ran the full budget still asking for tools. Force one last
            # turn with tools withheld so the model has to commit to an answer.
            logger.warning("Agent hit max_tool_iterations=%d; forcing a final answer",
                           self.config.max_tool_iterations)
            text, n_new, elapsed = self._generate_once(messages, params, None)
            total_time += elapsed
            total_tokens += n_new
            model_calls += 1
            messages.append({"role": "assistant", "content": text})

        performance = {
            "total_generation_time_s": total_time,
            "output_tokens": total_tokens,
            "tokens_per_second": (total_tokens / total_time) if total_time > 0 else 0.0,
            # Agent-loop metrics: how many model generations ran and how many
            # tool invocations happened. Both are 1/0 for a plain no-tools call.
            "model_calls": model_calls,
            "tool_calls": tool_calls_made,
            # Future metrics (time_to_first_token_s, peak_gpu_memory_mb, ...)
            # are added to this dict without changing the response contract.
        }
        return messages, performance

    def _generate_once(
        self, messages: List[Dict], params: GenerationParams, tools_schema
    ) -> Tuple[str, int, float]:
        """Run one model generation over ``messages`` and return
        (decoded_text, new_token_count, elapsed_seconds).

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
        prompt_len = inputs["input_ids"].shape[-1]
        new_token_ids = output_ids[0][prompt_len:]
        n_new = int(new_token_ids.shape[-1])
        text = self._tokenizer.decode(new_token_ids, skip_special_tokens=True)
        return text, n_new, elapsed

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

    def _run_tool(self, name: str, arguments: Dict) -> str:
        """Execute a parsed tool call, returning its output as a string.

        Never raises: an unknown tool, bad arguments, or a tool that throws all
        become an error string that is handed back to the model as the tool's
        result, so the agent can read the failure and adapt on its next turn.
        """
        tool = self._tools_by_name.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'."
        try:
            result = tool.func(**arguments)
        except TypeError as exc:
            # Almost always wrong/missing arguments for the callable.
            return f"Error: invalid arguments for tool '{name}': {exc}"
        except Exception as exc:  # noqa: BLE001 - report to the model, don't kill the loop
            logger.exception("Tool '%s' raised", name)
            return f"Error: tool '{name}' failed: {exc}"
        return result if isinstance(result, str) else str(result)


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
    * ``"single"`` + quantized — bitsandbytes places the weights on the one GPU
      via ``device_map={"": device}``; a post-load ``.to()`` on a quantized
      model raises, so no manual move.
    * ``"single"`` + unquantized — no ``device_map``; the model is constructed
      on CPU and :meth:`load` moves it with ``.to(device)``.
    """
    if device_map_mode == "auto":
        return "auto", False
    if quantized:
        return {"": device}, False
    return None, True


def build_quantization_config(
    quantization: Optional[Dict], compute_dtype: "torch.dtype"
) -> Optional[BitsAndBytesConfig]:
    """Translate a config quantization descriptor into a BitsAndBytesConfig.

    Returns None when ``quantization`` is falsy (full precision). The descriptor
    is the normalized dict from config_from_args:

        {"mode": "8bit"}
        {"mode": "4bit", "quant_type": "nf4"|"fp4", "double_quant": bool}

    ``compute_dtype`` (the resolved --dtype as a torch dtype) becomes
    ``bnb_4bit_compute_dtype`` so the 4-bit matmuls run in the same precision as
    the rest of the model — fp16 on a T4, bf16 on an A100 — rather than bnb's
    slow float32 default.

    Building the config does not run any quantization or need a GPU, but note
    the 4-bit path's post_init checks the *installed bitsandbytes version* and
    raises if the package is absent (the 8-bit path does not). The actual bnb
    kernels only load when this config is handed to from_pretrained.
    """
    if not quantization:
        return None
    mode = quantization["mode"]
    if mode == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quantization.get("quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=quantization.get("double_quant", True),
    )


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


def _parse_tool_calls(text: str, tool_call_re: "re.Pattern") -> Tuple[str, List[Dict]]:
    """Split model output into (assistant_content, tool_calls).

    ``tool_calls`` is a list of ``{"name", "arguments"}`` dicts, empty when the
    model isn't calling a tool — in which case ``assistant_content`` is the
    whole text and the caller treats the turn as a final answer.

    ``tool_call_re`` is the model's tool-call syntax (from the config), a
    compiled regex whose group(1) is the tool-call JSON. Recognises one or more
    such blocks, and falls back to a bare top-level JSON object with a ``name``
    field for models that omit the wrapper. Malformed blocks are ignored rather
    than erroring: a half-formed call is treated as plain text.
    """
    matches = list(tool_call_re.finditer(text))
    if matches:
        calls = _decode_calls(m.group(1) for m in matches)
        if calls:
            content = tool_call_re.sub("", text).strip()
            return content, calls
        return text, []

    # Fallback: some models emit a bare JSON object with no wrapping tags.
    stripped = text.strip()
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
