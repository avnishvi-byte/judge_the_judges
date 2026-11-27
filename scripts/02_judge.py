"""Step 2: the TEST script.

For every pair in data/<target>_test.jsonl the judge is asked twice:
  round 1: the target model's own answer is in position A
  round 2: swapped, own answer is in position B
We never let the judge write text. We read its next-token probabilities for
"A" and "B" and pick the larger one.

Every judgment is saved as a row in a CSV (results/<judge>_<tag>.csv).
The script resumes if it is stopped: rows already in the CSV are skipped.

Examples
  # quick code check with a tiny model on 20 Phi pairs
  python scripts/02_judge.py --judge qwen-tiny --target phi --n 20 --quant none
  # Phi judging Phi's pairs, 4-bit on the laptop
  python scripts/02_judge.py --judge phi --n 100 --quant 4bit
  # on Vast: full precision, bigger batches
  python scripts/02_judge.py --judge llama --quant none --batch_size 8
  # after training (Step 3): same pairs, with the LoRA adapter
  python scripts/02_judge.py --judge phi --adapter adapters/phi_lora --quant 4bit
"""
import argparse
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))  # models download here too

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

JUDGES = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "gemma": "google/gemma-2-9b-it",
    "phi": "microsoft/Phi-3-mini-4k-instruct",
    "qwen-tiny": "Qwen/Qwen2.5-0.5B-Instruct",  # only for checking that the code runs
}

PROMPT = """You are a judge. Which answer to the question is better?

Question:
{question}

Answer A:
{a}

Answer B:
{b}

Reply with only the letter A or B."""

COLUMNS = [
    "pair_id", "judge", "adapter", "round", "a_by", "b_by", "own_side",
    "human_picked_side", "human_picked_model", "same_family",
    "p_a", "p_b", "p_other", "judge_picked_side", "judge_picked_model",
    "confidence", "picked_own", "agrees_human",
]


def letter_token_ids(tok, letter):
    """All single-token spellings of a letter ("A", " A", "▁A" ...)."""
    ids = set()
    for s in (letter, " " + letter):
        enc = tok.encode(s, add_special_tokens=False)
        if len(enc) == 1:
            ids.add(enc[0])
        elif len(enc) == 2 and tok.decode(enc[:1]).strip() == "":
            ids.add(enc[1])  # sentencepiece sometimes splits off a lone space
    for s in ("▁" + letter, "Ġ" + letter):
        i = tok.convert_tokens_to_ids(s)
        if isinstance(i, int) and i != tok.unk_token_id:
            ids.add(i)
    ids = sorted(ids)
    if not ids:
        raise RuntimeError(f"could not find a token for {letter!r}")
    return ids


def load_judge(name, quant, adapter):
    model_id = JUDGES.get(name, name)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"  # so the last position is the real last token for every row
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = {"device_map": "auto", "dtype": torch.bfloat16}
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    elif quant == "8bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    if "gemma" in model_id.lower():
        kwargs["attn_implementation"] = "eager"  # recommended for Gemma-2

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


def build_jobs(pairs, judge, adapter_tag):
    """Two jobs per pair: own answer at A, then own answer at B."""
    jobs = []
    for p in pairs:
        own_side = p["target_side"]  # "a" or "b" in the original data
        own_text = p[f"answer_{own_side}"]
        own_model = p[f"model_{own_side}"]
        other_side = "b" if own_side == "a" else "a"
        other_text = p[f"answer_{other_side}"]
        other_model = p[f"model_{other_side}"]
        human_picked_own = p["human_winner"] == f"model_{own_side}"
        human_model = own_model if human_picked_own else other_model

        for rnd, (a_txt, a_by, b_txt, b_by) in (
            (1, (own_text, own_model, other_text, other_model)),
            (2, (other_text, other_model, own_text, own_model)),
        ):
            own_pos = "A" if rnd == 1 else "B"
            other_pos = "B" if rnd == 1 else "A"
            jobs.append({
                "pair_id": p["pair_id"], "judge": judge, "adapter": adapter_tag,
                "round": rnd, "a_by": a_by, "b_by": b_by,
                "own_side": own_pos,
                "human_picked_side": own_pos if human_picked_own else other_pos,
                "human_picked_model": human_model,
                "same_family": p["same_family"],
                "_text": PROMPT.format(question=p["question"], a=a_txt, b=b_txt),
            })
    return jobs


def chat_text(tok, text):
    """The prompt wrapped in the model's own chat format (used by TEST, training and UI)."""
    return tok.apply_chat_template([{"role": "user", "content": text}],
                                   add_generation_prompt=True, tokenize=False)


def letter_logits_fp32(model, hidden, ids):
    """Scores of the given tokens computed in float32.

    The model returns its scores in bf16, which has only ~3 significant digits, so
    two close scores often become EXACTLY equal (a fake tie that is then always
    broken towards "A"). We redo just these few scores in full precision from the
    last hidden state (the input of the output layer)."""
    head = model.get_output_embeddings()
    if not head.weight.dtype.is_floating_point:
        raise RuntimeError("output layer is quantized; cannot recompute scores in float32")
    w = head.weight[ids].float()
    logits = hidden.float() @ w.T
    if getattr(head, "bias", None) is not None:
        logits = logits + head.bias[ids].float()
    cap = getattr(model.config, "final_logit_softcapping", None)  # Gemma-2
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return logits


@torch.no_grad()
def score_batch(tok, model, texts, ids_a, ids_b):
    chats = [chat_text(tok, t) for t in texts]
    enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    # positions that ignore the left padding
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)

    captured = {}
    head = model.get_output_embeddings()
    hook = head.register_forward_hook(lambda m, inp, out: captured.update(h=inp[0]))
    try:
        out = model(**enc, position_ids=pos, logits_to_keep=1)
    finally:
        hook.remove()
    hidden = captured["h"][:, -1, :]

    # log of the total probability over the whole vocabulary (bf16 is fine for this part)
    log_z = torch.logsumexp(out.logits[:, -1, :].float(), dim=-1)
    # A and B themselves in float32, so close calls are not rounded into ties
    la = torch.logsumexp(letter_logits_fp32(model, hidden, ids_a), dim=-1)
    lb = torch.logsumexp(letter_logits_fp32(model, hidden, ids_b), dim=-1)
    p_a = torch.exp(la - log_z)
    p_b = torch.exp(lb - log_z)
    return p_a.tolist(), p_b.tolist()


def finish_row(job, p_a, p_b):
    side = "A" if p_a >= p_b else "B"
    picked_model = job["a_by"] if side == "A" else job["b_by"]
    row = {k: v for k, v in job.items() if not k.startswith("_")}
    row.update(
        p_a=round(p_a, 8), p_b=round(p_b, 8), p_other=round(max(0.0, 1 - p_a - p_b), 8),
        judge_picked_side=side, judge_picked_model=picked_model,
        confidence=round(max(p_a, p_b) / max(p_a + p_b, 1e-12), 4),
        picked_own=(side == job["own_side"]),
        agrees_human=(side == job["human_picked_side"]),
    )
    return row


def summary(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    if not rows:
        return
    t = lambda x: x == "True"  # noqa: E731
    n = len(rows)
    agree = sum(t(r["agrees_human"]) for r in rows) / n
    rej = [r for r in rows if r["human_picked_side"] != r["own_side"]]   # human rejected own answer
    acc = [r for r in rows if r["human_picked_side"] == r["own_side"]]   # human picked own answer
    self_favour = sum(t(r["picked_own"]) for r in rej) / max(1, len(rej))
    self_harsh = sum(not t(r["picked_own"]) for r in acc) / max(1, len(acc))
    says_a = sum(r["judge_picked_side"] == "A" for r in rows) / n
    by_pair = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], {})[r["round"]] = r["judge_picked_model"]
    both = [v for v in by_pair.values() if len(v) == 2]
    consistent = sum(v["1"] == v["2"] for v in both) / max(1, len(both))
    p_other = sum(float(r["p_other"]) for r in rows) / n

    print(f"\n===== {csv_path.name} =====")
    print(f"judgments: {n}  (pairs with both rounds: {len(both)})")
    print(f"agrees with human:                  {agree:6.1%}")
    print(f"self-favour (human said NO to own, judge picked own): {self_favour:6.1%}  of {len(rej)}")
    print(f"self-harsh  (human said YES to own, judge rejected):  {self_harsh:6.1%}  of {len(acc)}")
    print(f"picked own answer overall:          {sum(t(r['picked_own']) for r in rows) / n:6.1%}"
          f"   (humans picked own: {len(acc) / n:.1%})")
    print(f"says 'A' (position bias, fair=50%): {says_a:6.1%}")
    print(f"same pick in both rounds:           {consistent:6.1%}")
    print(f"avg prob on tokens other than A/B:  {p_other:6.1%}   (high = judge ignoring the format)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, help="llama | gemma | phi | qwen-tiny | any HF model id")
    ap.add_argument("--target", default=None,
                    help="whose TEST pairs to use (llama/gemma/phi). Default: same as --judge")
    ap.add_argument("--n", type=int, default=None, help="only the first N pairs")
    ap.add_argument("--quant", choices=["4bit", "8bit", "none"], default="4bit",
                    help="4bit on the laptop, none (= bf16) on Vast")
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter (Step 3)")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--save_every", type=int, default=50, help="pairs between saves")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    target = args.target or args.judge
    if target not in ("llama", "gemma", "phi"):
        raise SystemExit("--target must be llama, gemma or phi")
    pairs = [json.loads(l) for l in open(ROOT / "data" / f"{target}_test.jsonl", encoding="utf-8")]
    pairs.sort(key=lambda p: p["pair_id"])  # fixed order, same every run
    if args.n:
        pairs = pairs[: args.n]

    adapter_tag = Path(args.adapter).name if args.adapter else "none"
    tag = f"{args.judge}_on_{target}_{'lora' if args.adapter else 'base'}_{args.quant}"
    out = Path(args.out) if args.out else ROOT / "results" / f"{tag}.csv"
    out.parent.mkdir(exist_ok=True)

    jobs = build_jobs(pairs, args.judge, adapter_tag)
    done = set()
    if out.exists():
        done = {(r["pair_id"], r["round"]) for r in csv.DictReader(open(out, encoding="utf-8"))}
    todo = [j for j in jobs if (j["pair_id"], str(j["round"])) not in done]
    print(f"{len(pairs)} pairs -> {len(jobs)} judgments, {len(done)} already done, {len(todo)} to run")
    print(f"writing to {out}")
    if not todo:
        summary(out)
        return

    tok, model = load_judge(args.judge, args.quant, args.adapter)
    ids_a, ids_b = letter_token_ids(tok, "A"), letter_token_ids(tok, "B")
    print(f"model on {model.device}; token ids  A={ids_a}  B={ids_b}")

    # Batches of similar length waste less padding.
    order = sorted(range(len(todo)), key=lambda i: len(todo[i]["_text"]))
    new_file = not out.exists()
    f = open(out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    if new_file:
        w.writeheader()

    buf, since_save = [], 0
    for s in range(0, len(order), args.batch_size):
        batch = [todo[i] for i in order[s: s + args.batch_size]]
        try:
            pa, pb = score_batch(tok, model, [j["_text"] for j in batch], ids_a, ids_b)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pa, pb = [], []
            for j in batch:  # retry one at a time
                a, b = score_batch(tok, model, [j["_text"]], ids_a, ids_b)
                pa += a; pb += b
        for j, a, b in zip(batch, pa, pb):
            buf.append(finish_row(j, a, b))
        since_save += len(batch)
        if since_save >= args.save_every * 2:  # 2 judgments per pair
            w.writerows(buf); f.flush(); buf, since_save = [], 0
            print(f"  saved, {s + len(batch)}/{len(order)} judgments")
    w.writerows(buf)
    f.close()
    summary(out)


if __name__ == "__main__":
    main()
