"""Model loading and text generation.

The model is loaded at server startup and reused for every
request. All Hugging Face / torch specifics should be in this script
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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

    @property
    def is_ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        """Load tokenizer and model onto the configured device"""
        torch_dtype = getattr(torch, self.config.dtype)

        logger.info(
            "Loading model '%s' (dtype=%s, device=%s)...",
            self.config.model_id,
            self.config.dtype,
            self.config.device,
        )

        self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)

        # NOTE: quantization / pruning extension point. A future iteration
        # inspects self.config.quantization / self.config.pruning here and
        # passes the appropriate from_pretrained kwargs (e.g. a
        # BitsAndBytesConfig / GPTQConfig, or loads pre-pruned weights). For
        # now we load the model unmodified.
        
        self._model = AutoModelForCausalLM.from_pretrained(
            self.config.model_id,
            torch_dtype=torch_dtype,
        )
        self._model.to(self.config.device)
        self._model.eval()

        self._ready = True
        logger.info("Model loaded and ready.")

    def generate(self, prompt: str, params: GenerationParams) -> Tuple[List[Dict], Dict]:
        """Generate a response for ``prompt``.

        Returns (conversation, performance_dict), where ``conversation`` is a
        chat-format list of {"role", "content"} dicts ending with the
        assistant's reply. Returning the whole conversation (rather than just
        the assistant text) is what a future agent loop needs: it can run
        several generate/tool turns and accumulate them here before returning.

        Raises on any generation failure; the HTTP layer catches that and
        returns a generic 500.
        """
        if not self._ready:
            # the HTTP layer should already guards this, but keep the
            # invariant local too.
            raise RuntimeError("generate() called before model was loaded")

        # Format the prompt with the model's own chat template so we respect
        # whatever role markers / system prompt the model expects. return_dict
        # gives us a BatchEncoding (input_ids + attention_mask) that we splat
        # into generate(); passing the attention mask is the correct way to
        # call generate() and avoids the "no attention mask set" warning.
        messages = [{"role": "user", "content": prompt}]
        inputs = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.config.device)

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
        output_tokens = int(new_token_ids.shape[-1])
        text = self._tokenizer.decode(new_token_ids, skip_special_tokens=True)

        # Append the assistant reply to the conversation. A future agent loop
        # would instead loop here (generate -> parse tool call -> run tool ->
        # append result -> generate again), growing this same list.
        conversation = messages + [{"role": "assistant", "content": text}]

        performance = {
            "total_generation_time_s": elapsed,
            "output_tokens": output_tokens,
            "tokens_per_second": (output_tokens / elapsed) if elapsed > 0 else 0.0,
            # Future metrics (time_to_first_token_s, peak_gpu_memory_mb, ...)
            # are added to this dict without changing the response contract.
        }
        return conversation, performance
