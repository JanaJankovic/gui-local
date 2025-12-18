from dataclasses import dataclass
from typing import Dict, List, Optional
import os
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.environ["HF_TOKEN"]

# ----------------------------
# Providers
# ----------------------------
@dataclass
class GenConfig:
    max_new_tokens: int = 256
    temperature: float = 0.2
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    max_input_tokens: int = 4096


class HFLocalChatModel:
    def __init__(
        self,
        model_id: str,
        tokenizer_id: str,
        dtype: str = "bfloat16",
        trust_remote_code: bool = False,
        revision: Optional[str] = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_id = model_id
        self.tokenizer_id = tokenizer_id

        tok_kwargs = {"use_fast": True, "trust_remote_code": trust_remote_code}
        if revision:
            tok_kwargs["revision"] = revision
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, token=HF_TOKEN, **tok_kwargs)

        # Ensure pad token exists (common for causal LMs).
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        torch_dtype = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "auto": "auto",
        }.get((dtype or "auto").lower(), "auto")

        mdl_kwargs = {"device_map": "auto", "trust_remote_code": trust_remote_code}
        if revision:
            mdl_kwargs["revision"] = revision
        if torch_dtype != "auto":
            mdl_kwargs["torch_dtype"] = torch_dtype

        self.model = AutoModelForCausalLM.from_pretrained(model_id, token=HF_TOKEN, **mdl_kwargs)
        self.model.eval()

    def _apply_chat_template_or_fallback(self, messages: List[Dict[str, str]]):
        # Prefer chat templates when available.
        if (
            hasattr(self.tokenizer, "apply_chat_template")
            and self.tokenizer.chat_template
        ):
            return self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                truncation=False,
            )
        # Fallback: simple concatenation.
        sys = ""
        usr = ""
        for m in messages:
            if m.get("role") == "system":
                sys = m.get("content", "")
            if m.get("role") == "user":
                usr = m.get("content", "")
        prompt = f"SISTEM:\n{sys}\n\nUPORABNIK:\n{usr}\n\nASISTENT:\n"
        return self.tokenizer(prompt, return_tensors="pt").input_ids

    def generate(self, messages: List[Dict[str, str]], gen: GenConfig) -> str:
        import torch

        input_ids = self._apply_chat_template_or_fallback(messages)

        # Truncate to max_input_tokens from the left (keep the most recent part).
        max_in = int(gen.max_input_tokens)
        if max_in > 0 and input_ids.shape[-1] > max_in:
            input_ids = input_ids[:, -max_in:]

        input_ids = input_ids.to(self.model.device)

        do_sample = float(gen.temperature) > 0.0
        with torch.no_grad():
            out_ids = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=int(gen.max_new_tokens),
                do_sample=do_sample,
                temperature=float(gen.temperature) if do_sample else None,
                top_p=float(gen.top_p) if do_sample else None,
                repetition_penalty=float(gen.repetition_penalty),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        gen_ids = out_ids[0, input_ids.shape[-1] :]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text
