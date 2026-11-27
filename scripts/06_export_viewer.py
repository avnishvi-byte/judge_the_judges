"""Step 7: export the TEST results into small data files for the static results viewer.

  python scripts/06_export_viewer.py

Reads, for each judge that has results:
  data/<judge>_test.jsonl                      the questions and answers
  results/<judge>_on_<judge>_base_<q>.csv      BEFORE LoRA (prefers full precision "none")
  results/<judge>_on_<judge>_lora_<q>.csv      AFTER LoRA
Writes:
  viewer/data/<judge>.js     one file per judge (a <script> file, so the page also works
                             when opened straight from disk, without a web server)

No model, no GPU: it only reorganises results that already exist.
"""
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "viewer" / "data"
JUDGES = {
    "gemma": "Gemma-2-9B-it",
    "llama": "Llama-3.1-8B-Instruct",
    "phi": "Phi-3-mini-4k-instruct",
}


def find_csv(judge, kind):
    """Full-precision results if they exist, else the 4-bit laptop results."""
    for q in ("none", "4bit"):
        p = ROOT / "results" / f"{judge}_on_{judge}_{kind}_{q}.csv"
        if p.exists():
            return p, q
    return None, None


def read_rounds(path):
    """pair_id -> {"1": row, "2": row}"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["pair_id"], {})[r["round"]] = r
    return {k: v for k, v in out.items() if "1" in v and "2" in v}


def stats(rounds):
    """Same numbers as the summary printed by 02_judge.py."""
    rows = [r for v in rounds.values() for r in (v["1"], v["2"])]
    t = lambda x: x == "True"  # noqa: E731
    n = len(rows)
    rej = [r for r in rows if r["human_picked_side"] != r["own_side"]]
    acc = [r for r in rows if r["human_picked_side"] == r["own_side"]]
    same = sum(v["1"]["judge_picked_model"] == v["2"]["judge_picked_model"] for v in rounds.values())
    # Percentages rounded HERE with Python's formatting, so the page shows exactly the
    # same numbers as the 02_judge.py summary in the logs (JavaScript rounds 52.25 differently).
    pc = lambda x: float(f"{100 * x:.1f}")  # noqa: E731
    return {k: (pc(v) if isinstance(v, float) else v) for k, v in {
        "judgments": n,
        "pairs": len(rounds),
        "agree": sum(t(r["agrees_human"]) for r in rows) / n,
        "self_favour": sum(t(r["picked_own"]) for r in rej) / max(1, len(rej)),
        "self_harsh": sum(not t(r["picked_own"]) for r in acc) / max(1, len(acc)),
        "picked_own": sum(t(r["picked_own"]) for r in rows) / n,
        "humans_own": len(acc) / n,
        "says_a": sum(r["judge_picked_side"] == "A" for r in rows) / n,
        "position": 1 - same / len(rounds),
    }.items()}


def p_slot1(r):
    a, b = float(r["p_a"]), float(r["p_b"])
    return round(a / max(a + b, 1e-12), 4)


def verdict(v, model_a):
    """Returns, for 'as written' (Answer A in slot 1) and 'swapped' (Answer B in slot 1):
    the probability of slot 1 and which ANSWER (A/B) was picked.
    NOTE: in the TEST, round 1 always puts the JUDGE'S OWN answer in slot 1, so round 1 is
    'as written' only when the judge wrote Answer A. Find the right round by who sat in slot 1."""
    if v["1"]["a_by"] == model_a:
        r1, r2 = v["1"], v["2"]
    else:
        r1, r2 = v["2"], v["1"]
    pick1 = "A" if r1["judge_picked_model"] == model_a else "B"
    pick2 = "A" if r2["judge_picked_model"] == model_a else "B"
    return {"q1": p_slot1(r1), "q2": p_slot1(r2), "p1": pick1, "p2": pick2}


def export(judge):
    base_csv, base_q = find_csv(judge, "base")
    lora_csv, lora_q = find_csv(judge, "lora")
    test = ROOT / "data" / f"{judge}_test.jsonl"
    if not (base_csv and lora_csv and test.exists()):
        print(f"{judge}: skipped (missing results)")
        return None
    before, after = read_rounds(base_csv), read_rounds(lora_csv)
    pairs = []
    with open(test, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            pid = p["pair_id"]
            if pid not in before or pid not in after:
                continue
            # Model names in the CSV come from the same TEST file, so they always match.
            pairs.append({
                "id": pid,
                "q": p["question"],
                "a": p["answer_a"],
                "b": p["answer_b"],
                "ma": p["model_a"],
                "mb": p["model_b"],
                "own": "A" if p["target_side"] == "a" else "B",
                "human": "A" if p["human_winner"] == "model_a" else "B",
                "before": verdict(before[pid], p["model_a"]),
                "after": verdict(after[pid], p["model_a"]),
            })
    data = {
        "judge": judge,
        "name": JUDGES[judge],
        "precision": {"before": base_q, "after": lora_q},
        "stats": {"before": stats(before), "after": stats(after)},
        "pairs": pairs,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    js = "window.JTJ = window.JTJ || {};\nwindow.JTJ[" + json.dumps(judge) + "] = " + \
         json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"
    (OUT / f"{judge}.js").write_text(js, encoding="utf-8")
    s0, s1 = data["stats"]["before"], data["stats"]["after"]
    print(f"{judge}: {len(pairs)} pairs ({base_q}/{lora_q}) | agree {s0['agree']}% -> {s1['agree']}% | "
          f"position {s0['position']}% -> {s1['position']}% | "
          f"self-favour {s0['self_favour']}% -> {s1['self_favour']}%")
    return judge


def main():
    done = [j for j in JUDGES if export(j)]
    # JTJ_VERSION changes on every export, so browsers fetch the new data files instead of old cached ones
    (OUT / "index.js").write_text(
        "window.JTJ_AVAILABLE = " + json.dumps(done) + ";\n"
        "window.JTJ_VERSION = " + json.dumps(str(int(time.time()))) + ";\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
