# make_chunks.py
# Turn a full text document into token-sized chunks suitable for RAG.
# Outputs chunks.csv with columns: chunk_id, tokens, text
#
# Example:
#   python make_chunks.py --input document.txt --output chunks.csv \
#     --tokenizer xlm-roberta-base --chunk_tokens 900 --overlap_tokens 120

import re
import argparse
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from transformers import AutoTokenizer


def read_text(input_path: Path) -> str:
    if input_path.suffix.lower() in {".txt", ".md"}:
        return input_path.read_text(encoding="utf-8", errors="replace")

    if input_path.suffix.lower() == ".csv":
        df = pd.read_csv(input_path)
        if df.shape[1] == 0:
            raise ValueError(f"{input_path}: no columns found")
        # Prefer common names, else first column.
        for col in ["text", "content", "body", "document", "page_content"]:
            if col in df.columns:
                return "\n\n".join(df[col].astype(str).fillna("").tolist())
        return "\n\n".join(df.iloc[:, 0].astype(str).fillna("").tolist())

    raise ValueError(f"Unsupported input type: {input_path.suffix}")


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def split_paragraphs(text: str) -> List[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return paras


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZČŠŽ])")


def split_sentences(paragraph: str) -> List[str]:
    # Conservative: split only on obvious sentence breaks.
    parts = _SENT_SPLIT.split(paragraph.strip())
    return [p.strip() for p in parts if p.strip()]


def token_len(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def make_chunks(
    tokenizer,
    paragraphs: List[str],
    chunk_tokens: int,
    overlap_tokens: int,
    min_chunk_tokens: int,
) -> List[Tuple[str, int]]:
    chunks: List[Tuple[str, int]] = []
    i = 0
    overlap_text = ""

    def finalize(buf_parts: List[str]) -> None:
        nonlocal overlap_text
        txt = "\n\n".join([p for p in buf_parts if p.strip()]).strip()
        if not txt:
            overlap_text = ""
            return
        tlen = token_len(tokenizer, txt)
        if tlen < min_chunk_tokens and chunks:
            # Merge tiny tail into previous chunk.
            prev_txt, prev_len = chunks[-1]
            merged = (prev_txt.rstrip() + "\n\n" + txt).strip()
            merged_len = token_len(tokenizer, merged)
            chunks[-1] = (merged, merged_len)
            ids = tokenizer.encode(merged, add_special_tokens=False)
            overlap_ids = ids[-overlap_tokens:] if overlap_tokens > 0 else []
            overlap_text = tokenizer.decode(
                overlap_ids, skip_special_tokens=True
            ).strip()
            return

        chunks.append((txt, tlen))
        ids = tokenizer.encode(txt, add_special_tokens=False)
        overlap_ids = ids[-overlap_tokens:] if overlap_tokens > 0 else []
        overlap_text = tokenizer.decode(overlap_ids, skip_special_tokens=True).strip()

    while i < len(paragraphs):
        buf: List[str] = []
        if overlap_text:
            buf.append(overlap_text)

        # Fill buffer up to chunk_tokens using paragraph boundaries first
        while i < len(paragraphs):
            candidate = "\n\n".join(buf + [paragraphs[i]]).strip()
            if token_len(tokenizer, candidate) <= chunk_tokens:
                buf.append(paragraphs[i])
                i += 1
                continue

            # Paragraph too big for remaining space; if buffer already has content, finalize it.
            if len(buf) > (1 if overlap_text else 0):
                break

            # Single paragraph itself too large: split into sentences
            sents = split_sentences(paragraphs[i])
            if not sents:
                # Fallback: hard split by characters if it’s weird text
                hard = paragraphs[i]
                step_chars = max(1000, len(hard) // 4)
                parts = [
                    hard[j : j + step_chars] for j in range(0, len(hard), step_chars)
                ]
            else:
                parts = sents

            j = 0
            sent_buf: List[str] = []
            if overlap_text:
                sent_buf.append(overlap_text)

            while j < len(parts):
                cand2 = (" ".join(sent_buf + [parts[j]])).strip()
                if token_len(tokenizer, cand2) <= chunk_tokens:
                    sent_buf.append(parts[j])
                    j += 1
                    continue

                # finalize current sentence-chunk
                finalize([" ".join(sent_buf).strip()])
                sent_buf = [overlap_text] if overlap_text else []

                # if a single sentence is longer than chunk_tokens, hard cut by tokens
                if j < len(parts) and token_len(tokenizer, parts[j]) > chunk_tokens:
                    ids = tokenizer.encode(parts[j], add_special_tokens=False)
                    start = 0
                    while start < len(ids):
                        end = min(start + chunk_tokens, len(ids))
                        piece = tokenizer.decode(
                            ids[start:end], skip_special_tokens=True
                        ).strip()
                        if piece:
                            finalize([piece])
                        start = end - overlap_tokens if overlap_tokens > 0 else end
                    j += 1

            if sent_buf and (len(sent_buf) > (1 if overlap_text else 0)):
                finalize([" ".join(sent_buf).strip()])

            i += 1
            buf = []
            break

        if buf and (len(buf) > (1 if overlap_text else 0) or not chunks):
            finalize(buf)

        if not buf and i < len(paragraphs):
            # Safety: advance to avoid infinite loops
            i += 1

    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to input .txt/.md/.csv")
    ap.add_argument("--output", default="chunks.csv", help="Output chunks.csv")
    ap.add_argument(
        "--tokenizer", default="xlm-roberta-base", help="Tokenizer for token counting"
    )
    ap.add_argument(
        "--chunk_tokens",
        type=int,
        default=900,
        help="Target tokens per chunk (fits 4x into 4096-style prompts)",
    )
    ap.add_argument(
        "--overlap_tokens", type=int, default=120, help="Token overlap between chunks"
    )
    ap.add_argument(
        "--min_chunk_tokens",
        type=int,
        default=200,
        help="Merge tiny tail chunks into previous",
    )
    args = ap.parse_args()

    inp = Path(args.input)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)

    text = normalize(read_text(inp))
    paragraphs = split_paragraphs(text)

    chunks = make_chunks(
        tokenizer=tok,
        paragraphs=paragraphs,
        chunk_tokens=int(args.chunk_tokens),
        overlap_tokens=int(args.overlap_tokens),
        min_chunk_tokens=int(args.min_chunk_tokens),
    )

    df = pd.DataFrame(
        [
            {"chunk_id": i, "tokens": tlen, "text": txt}
            for i, (txt, tlen) in enumerate(chunks)
        ]
    )
    df.to_csv(out, index=False, encoding="utf-8")

    print(f"Wrote {len(df)} chunks -> {out.resolve()}")
    print(
        f"Token stats: min={df.tokens.min()} max={df.tokens.max()} mean={df.tokens.mean():.1f}"
    )


if __name__ == "__main__":
    main()
