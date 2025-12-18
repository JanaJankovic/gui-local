# main.py
import gc
import json
import os
from pathlib import Path

import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

import utils
from model import GenConfig, HFLocalChatModel


def _cleanup_chat_model(chat_model) -> None:
    """
    Best-effort release of CPU + GPU memory without requiring changes in model.py.
    """
    if chat_model is None:
        return

    # move weights off GPU if possible
    try:
        mdl = getattr(chat_model, "model", None)
        if mdl is not None and hasattr(mdl, "to"):
            mdl.to("cpu")
    except Exception:
        pass

    # drop common heavy attributes if they exist
    for attr in ("model", "tokenizer", "pipe", "generator"):
        try:
            if hasattr(chat_model, attr):
                setattr(chat_model, attr, None)
        except Exception:
            pass

    # drop reference
    try:
        del chat_model
    except Exception:
        pass

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def main(config_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    paths = cfg.get("paths") or {}
    chunks_csv = paths.get("chunks_csv", "chunks.csv")
    questions_csv = paths.get("questions_csv", "questions.csv")
    out_dir = Path(paths.get("out_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rag_cfg = cfg.get("rag") or {}
    top_k = int(rag_cfg.get("top_k", 4))
    max_context_chars = int(rag_cfg.get("max_context_chars", 14000))

    instructions = cfg.get("instructions") or {}
    system_text = utils._build_system_text(instructions)

    gen_cfg_raw = cfg.get("generation") or {}
    gen_cfg = GenConfig(
        max_new_tokens=int(gen_cfg_raw.get("max_new_tokens", 256)),
        temperature=float(gen_cfg_raw.get("temperature", 0.2)),
        top_p=float(gen_cfg_raw.get("top_p", 0.9)),
        repetition_penalty=float(gen_cfg_raw.get("repetition_penalty", 1.0)),
        max_input_tokens=int(gen_cfg_raw.get("max_input_tokens", 4096)),
    )

    # Load translator once (optional)
    translator = utils._load_translation_model(cfg)

    chunks = utils._read_csv_text_column(chunks_csv)
    questions = utils._read_questions(questions_csv)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        max_features=250_000,
    )
    tfidf_matrix = vectorizer.fit_transform(chunks)

    models = cfg.get("models") or []
    if not models:
        raise ValueError("config.json: models list is empty")

    for m in models:
        if not m.get("enabled", True):
            continue

        name = utils._safe_name(str(m.get("name") or "model"))
        provider = str(m.get("provider") or "").strip().lower()

        chat_model = None
        try:
            if provider == "hf_local":
                # IMPORTANT:
                # tokenizer_id must point to a repo that actually contains the tokenizer files
                # (e.g., tokenizer.model / tokenizer.json). If model_id is an adapter/quant repo,
                # set tokenizer_id to the base model repo.
                chat_model = HFLocalChatModel(
                    model_id=str(m["model_id"]),
                    tokenizer_id=str(m.get("tokenizer_id") or m["model_id"]),
                    dtype=str(m.get("dtype") or "bfloat16"),
                    trust_remote_code=bool(m.get("trust_remote_code", False)),
                    revision=m.get("revision"),
                )
            else:
                raise ValueError(f"Unknown provider '{provider}' for model '{name}'")

            translate_out = utils._should_translate_answer(m, cfg)
            if translate_out and translator is None:
                raise RuntimeError(
                    f"Model '{name}' requests translate_output=true but translation is not enabled/loaded."
                )

            rows = []
            qa_txt_path = out_dir / f"{name}_qa.txt"
            csv_path = out_dir / f"{name}.csv"

            with open(qa_txt_path, "w", encoding="utf-8") as qa_f:
                for q in questions:
                    top_chunks = utils._retrieve_topk(
                        q, chunks, tfidf_matrix, vectorizer, top_k=top_k
                    )
                    context = utils._truncate_context_by_chars(
                        top_chunks, max_chars=max_context_chars
                    )

                    prompt_mode = "en_draft" if translate_out else "sl"
                    user_text = utils._make_prompt_for_language(
                        prompt_mode, context=context, question=q
                    )

                    messages = [
                        {"role": "system", "content": system_text},
                        {"role": "user", "content": user_text},
                    ]

                    ans = chat_model.generate(messages, gen_cfg).strip()
                    if not ans:
                        ans = "Ni podatkov v podanem kontekstu."

                    if translate_out:
                        if ans.strip() == "Not found in provided context.":
                            ans = "Ni podatkov v podanem kontekstu."
                        else:
                            ans = translator.translate(
                                ans,
                                src_lang="en",
                                tgt_lang="sl",
                                max_new_tokens=gen_cfg.max_new_tokens,
                            )
                            if not ans:
                                ans = "Ni podatkov v podanem kontekstu."

                    rows.append({"question": q, "answer": ans})

                    qa_f.write(q.strip() + "\n")
                    qa_f.write(ans.strip() + "\n\n")

            pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")

        finally:
            _cleanup_chat_model(chat_model)

    print(f"Done. Outputs in: {out_dir.resolve()}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json", help="Path to config.json")
    args = ap.parse_args()
    main(args.config)
