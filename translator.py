# translator.py
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.environ["HF_TOKEN"]


@dataclass
class TranslationConfig:
    model_id: str
    tokenizer_id: str
    dtype: str = "float16"
    device: str = "cuda"
    lang_code: Dict[str, str] = None  # {"en": "eng_Latn", "sl": "slv_Latn"}


class HFLocalTranslatorNLLB:
    """
    NLLB-style MT. Default use: EN -> SL (eng_Latn -> slv_Latn).
    Translate-only model; no instructions, no RAG logic inside.
    """

    def __init__(
        self,
        model_id: str,
        tokenizer_id: str,
        dtype: str = "float16",
        device: str = "cuda",
        lang_code: Optional[Dict[str, str]] = None,
    ):
        self.device = device
        self.lang_code = lang_code or {"en": "eng_Latn", "sl": "slv_Latn"}

        torch_dtype = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }.get((dtype or "float16").lower(), torch.float16)

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, token=HF_TOKEN)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id, token=HF_TOKEN, torch_dtype=torch_dtype
        ).to(device)
        self.model.eval()

    def translate(
        self, text: str, src_lang: str, tgt_lang: str, max_new_tokens: int = 256
    ) -> str:
        if not text or not text.strip():
            return ""

        src_code = self.lang_code.get(src_lang, src_lang)
        tgt_code = self.lang_code.get(tgt_lang, tgt_lang)

        # NLLB uses `src_lang` on tokenizer in many setups; keep robust:
        try:
            self.tokenizer.src_lang = src_code
        except Exception:
            pass

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True).to(
            self.device
        )

        forced_bos = self.tokenizer.convert_tokens_to_ids(tgt_code)
        out = self.model.generate(
            **inputs,
            forced_bos_token_id=forced_bos,
            max_new_tokens=int(max_new_tokens),
        )
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
