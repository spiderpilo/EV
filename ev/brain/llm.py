import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextStreamer

from pathlib import Path
from typing import Callable

from ev.brain.messages import build_messages
from ev.config import LLM_MODEL, LLM_ADAPTER


class _CallbackStreamer(TextStreamer):
    """Hands text to a callback as it is generated."""

    def __init__(self, tokenizer, on_text: Callable[[str], None]):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self._on_text = on_text

    def on_finalized_text(self, text: str, stream_end: bool = False):
        self._on_text(text)


class LLMBrain:
    def __init__(self, model_path: str | None = None, adapter_path: str | None = None):
        self._model_path = model_path or LLM_MODEL
        self._adapter_path = adapter_path or LLM_ADAPTER
        print(f"  Loading LLM: {self._model_path}")

        self._tokenizer = AutoTokenizer.from_pretrained(self._model_path)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_path,
                device_map="auto",
                torch_dtype=torch.float16,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    llm_int8_enable_fp32_cpu_offload=True,
                ),
                attn_implementation="sdpa",
            )
        except (ValueError, RuntimeError) as e:
            print(f"  WARNING: GPU load failed ({e}), falling back to CPU.")
            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_path,
                device_map="cpu",
                torch_dtype=torch.float32,
            )

        if self._adapter_path and Path(self._adapter_path).exists():
            from peft import PeftModel
            print(f"  Loading adapter: {self._adapter_path}")
            self._model = PeftModel.from_pretrained(self._model, self._adapter_path)
        elif self._adapter_path:
            print(f"  No adapter found at {self._adapter_path} — run scripts/fine_tune.py to train one.")

        self._model.eval()
        print("  LLM loaded.")

    def think(
        self,
        user_message: str,
        context: dict | None = None,
        system_prompt: str | None = None,
        history: list[dict] | None = None,
        on_text: Callable[[str], None] | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        messages = build_messages(user_message, context, system_prompt, history)

        inputs = self._tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
            return_dict=True,
        ).to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                **({"do_sample": True, "temperature": temperature, "top_p": 0.9} if temperature else {"do_sample": False}),
                streamer=_CallbackStreamer(self._tokenizer, on_text) if on_text else None,
            )

        response = self._tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        )
        return response.strip()
