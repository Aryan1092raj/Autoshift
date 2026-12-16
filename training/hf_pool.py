"""Build an unlabeled pool of real user prompts from WildChat-1M (allenai, ODC-BY) for distillation.

Every user turn becomes one row, with up to four earlier turns as context, in the same shape import_transcripts.py
writes. Toxic conversations and languages other than --langs are skipped; duplicate messages are kept once.

    python training/hf_pool.py --n 60000 --out data/pool-wildchat.jsonl
"""

from __future__ import annotations

import argparse

from common import make_id, write_jsonl


def rows_from(conv: list[dict], cid: str, context_turns: int = 4):
    turns: list[tuple[str, str]] = []
    for t in conv:
        role, text = t.get("role"), (t.get("content") or "").strip()
        if role not in ("user", "assistant") or not text:
            continue
        if role == "user" and 2 <= len(text) <= 4000:
            yield {
                "id": make_id("wildchat", cid, str(len(turns)), text),
                "next_message": text,
                "recent_conversation": "\n".join(f"{r}: {x[:600]}" for r, x in turns[-context_turns:]),
                "current_model": None,
                "current_effort": None,
                "source": "wildchat",
                "group": cid,
            }
        turns.append((role, text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--langs", default="English,Hindi")
    ap.add_argument("--out", default="data/pool-wildchat.jsonl")
    a = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    langs = set(a.langs.split(","))
    out, seen = [], set()
    for shard in range(14):
        path = hf_hub_download("allenai/WildChat-1M", f"data/train-{shard:05d}-of-00014.parquet", repo_type="dataset")
        t = pq.read_table(path, columns=["conversation_hash", "conversation", "language", "toxic"]).to_pylist()
        for c in t:
            if c["toxic"] or c["language"] not in langs:
                continue
            for r in rows_from(c["conversation"], c["conversation_hash"]):
                if r["next_message"] not in seen:
                    seen.add(r["next_message"])
                    out.append(r)
        print(f"  shard {shard}: {len(out)} prompts", flush=True)
        if len(out) >= a.n:
            break
    print(f"wrote {write_jsonl(a.out, out[: a.n])} prompts to {a.out}")


if __name__ == "__main__":
    main()
