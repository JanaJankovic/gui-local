from typing import Any, Dict, List

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ----------------------------
# Utilities
# ----------------------------
def _read_csv_text_column(csv_path: str) -> List[str]:
    df = pd.read_csv(csv_path)
    if df.shape[1] == 0:
        raise ValueError(f"{csv_path}: no columns found")

    # Prefer common column names, fallback to first column.
    preferred = ["text", "chunk", "content", "page_content", "snippet"]
    for col in preferred:
        if col in df.columns:
            return df[col].astype(str).fillna("").tolist()
    return df.iloc[:, 0].astype(str).fillna("").tolist()


def _read_questions(csv_path: str) -> List[str]:
    qs = _read_csv_text_column(csv_path)
    qs = [q.strip() for q in qs if isinstance(q, str) and q.strip()]
    if not qs:
        raise ValueError(f"{csv_path}: no questions found")
    return qs


def _safe_name(name: str) -> str:
    out = []
    for ch in name:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "model"


def _build_system_text(instructions: Dict[str, Any]) -> str:
    sys = (instructions.get("system") or "").strip()
    rules = instructions.get("rules") or []
    rules_txt = "\n".join(
        [f"- {r}".strip() for r in rules if isinstance(r, str) and r.strip()]
    )
    if sys and rules_txt:
        return sys + "\n\nPravila:\n" + rules_txt
    if sys:
        return sys
    return "Odgovori izključno v slovenščini. Uporabi samo podani kontekst."


def _retrieve_topk(
    question: str,
    chunks: List[str],
    tfidf_matrix,
    vectorizer: TfidfVectorizer,
    top_k: int,
) -> List[str]:
    q_vec = vectorizer.transform([question])
    sims = cosine_similarity(q_vec, tfidf_matrix).ravel()
    if sims.size == 0:
        return []
    top_k = max(1, min(top_k, len(chunks)))
    idx = sims.argsort()[::-1][:top_k]
    return [chunks[i] for i in idx]


def _truncate_context_by_chars(chunks: List[str], max_chars: int) -> str:
    max_chars = max(0, int(max_chars))
    if max_chars == 0:
        return ""
    parts = []
    total = 0
    for i, ch in enumerate(chunks, start=1):
        block = f"[{i}]\n{ch}\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n".join(parts).strip()


def _load_translation_model(cfg: Dict[str, Any]):
    """
    Loads translator if cfg has translation.enabled = true.
    Expects cfg["translation"] block like the JSON you requested earlier.
    """
    tr = cfg.get("translation") or {}
    if not tr or not tr.get("enabled", False):
        return None

    provider = (tr.get("provider") or "").strip().lower()
    if provider != "hf_local_mt":
        raise ValueError(f"Unknown translation provider '{provider}'")

    from translator import HFLocalTranslatorNLLB

    return HFLocalTranslatorNLLB(
        model_id=str(tr["model_id"]),
        tokenizer_id=str(tr.get("tokenizer_id") or tr["model_id"]),
        dtype=str(tr.get("dtype") or "float16"),
        device=str(tr.get("device") or "cuda"),
        lang_code=tr.get("lang_code") or {"en": "eng_Latn", "sl": "slv_Latn"},
    )


def _should_translate_answer(
    model_cfg: Dict[str, Any], global_cfg: Dict[str, Any]
) -> bool:
    """
    Decide whether to run EN->SL translation for this model.
    Priority:
      1) model_cfg["translate_output"] if present
      2) global cfg["translation"]["enabled"] + global cfg["translation"]["default_for_all_models"]
    """
    if "translate_output" in model_cfg:
        return bool(model_cfg["translate_output"])

    tr = global_cfg.get("translation") or {}
    return bool(tr.get("enabled", False) and tr.get("default_for_all_models", False))


def _make_prompt_for_language(mode: str, context: str, question: str) -> str:
    """
    mode:
      - "sl": model answers in Slovene directly
      - "en_draft": model writes an English draft that will be translated to Slovene
    """
    if mode == "en_draft":
        return (
            "CONTEXT (excerpt from the document; keep facts strictly within it):\n"
            f"{context}\n\n"
            "QUESTION:\n"
            f"{question}\n\n"
            "INSTRUCTION:\n"
            "Write the answer in English as a factual draft strictly based on the context. "
            "If the answer is not in the context, write exactly: Not found in provided context."
        )

    # default: Slovene direct
    return (
        "KONTEKST (izsek iz dokumenta):\n"
        f"{context}\n\n"
        "VPRAŠANJE:\n"
        f"{question}\n\n"
        "NAVODILO:\n"
        "Odgovori izključno v slovenščini. Uporabi samo kontekst. "
        "Če odgovora ni v kontekstu, napiši: Ni podatkov v podanem kontekstu."
    )
