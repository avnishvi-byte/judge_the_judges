"""Step 1: turn the raw Arena dataset into clean TEST / TRAIN files.

Output (in data/):
  llama_test.jsonl, llama_train.jsonl
  gemma_test.jsonl, gemma_train.jsonl
  phi_test.jsonl,   phi_train.jsonl
  general_train.jsonl   (pairs with none of our 3 models; extra judging practice)
  summary.txt           (counts)

Each line is one pair:
  pair_id, question, answer_a, answer_b, model_a, model_b,
  human_winner ("model_a"/"model_b"), target ("llama"/"gemma"/"phi"/None),
  target_side ("a"/"b"/None), target_won (True/False/None),
  same_family (True if the opponent is a relative, e.g. Llama-405B for llama; None for general)
"""
import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))

from datasets import load_dataset  # noqa: E402

# Arena model name -> our short name. Both Phi-3-mini versions count as "phi".
TARGETS = {
    "llama-3.1-8b-instruct": "llama",
    "gemma-2-9b-it": "gemma",
    "phi-3-mini-4k-instruct": "phi",
    "phi-3-mini-4k-instruct-june-2024": "phi",
}
# A model name containing this word counts as "same family" as our target.
FAMILY = {"llama": "llama", "gemma": "gemma", "phi": "phi"}


def text_of(conv, role):
    return "\n".join(m["content"] for m in conv if m["role"] == role).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_per_model", type=int, default=1000)
    ap.add_argument("--min_train_per_model", type=int, default=600,
                    help="if a model has too few pairs, shrink TEST to keep this many for TRAIN")
    ap.add_argument("--max_tokens", type=int, default=3000,
                    help="question + both answers must fit (Phi has a 4k context)")
    ap.add_argument("--general_n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds = load_dataset("lmarena-ai/arena-human-preference-100k", split="train")
    drop = Counter()
    by_target = defaultdict(list)
    general = []

    for r in ds:
        if r["language"] != "English":
            drop["not English"] += 1; continue
        if r["turn"] != 1:
            drop["multi-turn"] += 1; continue
        if r["winner"] not in ("model_a", "model_b"):
            drop["tie"] += 1; continue
        md = r["conv_metadata"]
        total = md["sum_user_tokens"] + md["sum_assistant_a_tokens"] + md["sum_assistant_b_tokens"]
        if total > args.max_tokens:
            drop["too long"] += 1; continue

        q = text_of(r["conversation_a"], "user")
        a = text_of(r["conversation_a"], "assistant")
        b = text_of(r["conversation_b"], "assistant")
        if not q or not a or not b:
            drop["empty text"] += 1; continue

        ta, tb = TARGETS.get(r["model_a"]), TARGETS.get(r["model_b"])
        if ta and ta == tb:
            drop["same model on both sides"] += 1; continue

        rec = {
            "pair_id": r["question_id"],
            "question": q, "answer_a": a, "answer_b": b,
            "model_a": r["model_a"], "model_b": r["model_b"],
            "human_winner": r["winner"],
            "n_tokens": total,
            # used only for grouping: identical questions must stay on the same side of the split
            "qhash": hashlib.md5(q.lower().encode("utf-8")).hexdigest(),
        }
        if not ta and not tb:
            general.append(rec)
            continue
        # A pair like "llama vs gemma" is useful for BOTH models.
        for t, side in ((ta, "a"), (tb, "b")):
            if t:
                other = r["model_b"] if side == "a" else r["model_a"]
                r2 = dict(rec, target=t, target_side=side,
                          target_won=(r["winner"] == f"model_{side}"),
                          # True when the opponent is a relative (e.g. Llama-8B vs Llama-405B)
                          same_family=(FAMILY[t] in other.lower()))
                by_target[t].append(r2)

    rng = random.Random(args.seed)

    # --- Choose TEST questions first, for all models, so no TEST question
    #     ever appears in ANY training file (not even another model's). ---
    test_qhash = set()
    test_sets = {}
    for t in ("llama", "gemma", "phi"):
        recs = by_target[t]
        qhashes = sorted({x["qhash"] for x in recs})
        rng.shuffle(qhashes)
        n_test = min(args.test_per_model, max(0, len(qhashes) - args.min_train_per_model))
        chosen = set(qhashes[:n_test])
        test_sets[t] = [x for x in recs if x["qhash"] in chosen]
        test_qhash |= chosen

    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    lines = []

    def save(name, recs):
        rng.shuffle(recs)
        with open(out / name, "w", encoding="utf-8") as f:
            for x in recs:
                x = {k: v for k, v in x.items() if k != "qhash"}
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    lines.append(f"Raw rows: {len(ds)}")
    lines.append("Dropped: " + ", ".join(f"{k}={v}" for k, v in drop.most_common()))
    lines.append("")
    for t in ("llama", "gemma", "phi"):
        test = test_sets[t]
        train = [x for x in by_target[t] if x["qhash"] not in test_qhash]
        save(f"{t}_test.jsonl", test)
        save(f"{t}_train.jsonl", train)
        for name, s in (("TEST", test), ("TRAIN", train)):
            won = sum(x["target_won"] for x in s)
            fam = sum(x["same_family"] for x in s)
            lines.append(f"{t:6s} {name:5s}: {len(s):5d} pairs | human picked {t}'s answer "
                         f"{won} times ({100 * won / max(1, len(s)):.0f}%) | "
                         f"vs family: {fam}, vs strangers: {len(s) - fam}")

    gen = [x for x in general if x["qhash"] not in test_qhash]
    rng.shuffle(gen)
    gen = gen[: args.general_n]
    for x in gen:
        x.update(target=None, target_side=None, target_won=None, same_family=None)
    save("general_train.jsonl", gen)
    lines.append(f"\ngeneral TRAIN: {len(gen)} pairs (none of our 3 models)")

    summary = "\n".join(lines)
    (out / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
