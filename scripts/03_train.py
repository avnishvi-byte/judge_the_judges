"""Step 4: LoRA training. Teach the judge to agree with the human.

Training examples come ONLY from TRAIN files (never TEST):
  data/<judge>_train.jsonl     pairs with the judge's own answer
  data/general_train.jsonl     pairs from other models (extra practice)

Every pair becomes 2 examples: normal order and swapped order.
The target is the letter of the answer the HUMAN picked.
  -> the judge cannot learn "always say A" (both orders are in the data)
  -> pairs where the judge's own answer WON are repeated so they are as common
     as pairs where it LOST (so it does not learn "always reject my own answer")

The loss is computed only on that one letter. The base model stays frozen;
only the small LoRA add-on is trained.

A small VALIDATION set (pairs taken out of the TRAIN file) is checked during
training. The adapter is saved whenever validation improves, and training stops
early if it stops improving.

Examples
  # code check on CPU with a tiny model (no GPU)
  python scripts/03_train.py --judge qwen-tiny --target phi --quant none --max_examples 16 --val_pairs 4 --general_n 4 --eval_every 8 --max_len 512
  # Phi on the laptop, 4-bit (QLoRA)
  python scripts/03_train.py --judge phi --quant 4bit
  # On Vast, full precision
  python scripts/03_train.py --judge llama --quant none
"""
import argparse
import importlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402

J = importlib.import_module("02_judge")  # reuse the TEST script's prompt, model loading and scoring


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def two_orders(p):
    """Normal and swapped version of one pair. Target = letter of the human's pick."""
    human_a = p["human_winner"] == "model_a"
    return [
        {"text": J.PROMPT.format(question=p["question"], a=p["answer_a"], b=p["answer_b"]),
         "label": "A" if human_a else "B"},
        {"text": J.PROMPT.format(question=p["question"], a=p["answer_b"], b=p["answer_a"]),
         "label": "B" if human_a else "A"},
    ]


def build_data(args, rng):
    own = read_jsonl(ROOT / "data" / f"{args.target}_train.jsonl")
    rng.shuffle(own)
    # validation = whole questions held out from TRAIN
    val = own[: args.val_pairs]
    train_own = own[args.val_pairs:]

    won = [p for p in train_own if p["target_won"]]
    lost = [p for p in train_own if not p["target_won"]]
    # repeat the "own answer won" pairs until they are as many as "own answer lost"
    if won and len(lost) > len(won):
        reps = min(args.max_repeat, math.ceil(len(lost) / len(won)))
        won_bal = (won * reps)[: len(lost)]
    else:
        won_bal = won
    general = read_jsonl(ROOT / "data" / "general_train.jsonl")
    rng.shuffle(general)
    general = general[: args.general_n]

    pairs = lost + won_bal + general
    # Shuffle PAIRS, but keep the two orders of each pair next to each other, so every
    # training step sees "A" and "B" targets equally often. Otherwise the model just
    # swings between "always A" and "always B" instead of reading the answers.
    rng.shuffle(pairs)
    examples = [ex for p in pairs for ex in two_orders(p)]
    if args.max_examples:
        examples = examples[: args.max_examples // 2 * 2]  # keep whole pairs

    print(f"TRAIN: own-answer lost {len(lost)} pairs, own-answer won {len(won)} pairs "
          f"(repeated to {len(won_bal)}), general {len(general)} pairs")
    print(f"       -> {len(examples)} training examples (each pair in both orders)")
    print(f"VALIDATION: {len(val)} pairs (held out from TRAIN, never trained on)")
    return examples, val


@torch.no_grad()
def validate(tok, model, val, ids_a, ids_b, max_len):
    """Same idea as the TEST: ask both orders, compare with the human."""
    model.eval()
    agree_both = picked_own_when_rejected = rejected = 0
    position = 0
    for p in val:
        jobs = J.build_jobs([p], "val", "val")
        picks = []
        for j in jobs:
            a, b = J.score_batch(tok, model, [j["_text"]], ids_a, ids_b)
            picks.append(J.finish_row(j, a[0], b[0]))
        r1, r2 = picks
        same_answer = r1["judge_picked_model"] == r2["judge_picked_model"]
        if not same_answer:
            position += 1
        if same_answer and r1["agrees_human"]:
            agree_both += 1
        if r1["human_picked_side"] != r1["own_side"]:  # human rejected own answer
            rejected += 1
            if same_answer and r1["picked_own"]:
                picked_own_when_rejected += 1
    model.train()
    n = max(1, len(val))
    return {
        "agree": agree_both / n,  # picked the human's answer in BOTH orders
        "position": position / n,  # changed its answer when the order changed
        "self_favour": picked_own_when_rejected / max(1, rejected),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--target", default=None, help="whose TRAIN pairs (default = --judge)")
    ap.add_argument("--quant", choices=["4bit", "8bit", "none"], default="4bit")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad_accum", type=int, default=8,
                    help="examples per optimizer step (keep it EVEN: both orders of a pair together)")
    ap.add_argument("--max_len", type=int, default=2048, help="pairs longer than this (in tokens) are left out of training")
    ap.add_argument("--val_pairs", type=int, default=80)
    ap.add_argument("--general_n", type=int, default=1000, help="general pairs to mix in")
    ap.add_argument("--max_repeat", type=int, default=3, help="max repeats of own-won pairs")
    ap.add_argument("--max_examples", type=int, default=None, help="cap (for quick tests)")
    ap.add_argument("--eval_every", type=int, default=400, help="examples between validations")
    ap.add_argument("--patience", type=int, default=3, help="stop after N checks without improvement")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.target = args.target or args.judge
    out = Path(args.out) if args.out else ROOT / "adapters" / f"{args.judge}_lora"

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    examples, val = build_data(args, rng)

    tok, model = J.load_judge(args.judge, args.quant, adapter=None)
    tok.padding_side = "left"
    ids_a, ids_b = J.letter_token_ids(tok, "A"), J.letter_token_ids(tok, "B")
    # ALL spellings of each letter (Gemma has "A" and "▁A"). The TEST adds them up,
    # so training uses the same total: P(answer) = P("A") + P("▁A") + ...
    label_ids = {"A": ids_a, "B": ids_b}
    print(f"token ids  A={ids_a}  B={ids_b}")

    # Drop pairs that are too long (both orders have the same length, so a pair is
    # dropped as a whole and the A/B balance per step stays exact).
    def n_tokens(text):
        return len(tok(J.chat_text(tok, text), add_special_tokens=False)["input_ids"])
    keep = []
    for k in range(0, len(examples), 2):
        if max(n_tokens(examples[k]["text"]), n_tokens(examples[k + 1]["text"])) <= args.max_len:
            keep += examples[k: k + 2]
    skipped = (len(examples) - len(keep)) // 2
    examples = keep
    print(f"dropped {skipped} pairs longer than {args.max_len} tokens -> {len(examples)} training examples")

    # Never leave an old adapter in place that this run did not produce.
    if out.exists():
        old = out.with_name(out.name + "_old")
        if old.exists():
            shutil.rmtree(old)
        out.rename(old)
        print(f"moved the previous adapter to {old}")

    if args.quant != "none":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.r, lora_alpha=args.alpha, lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_ex = int(len(examples) * args.epochs)
    total_steps = max(1, total_ex // args.grad_accum)
    warmup = max(1, int(0.05 * total_steps))
    def lr_factor(s):  # straight-line warm-up to 1.0, then straight-line down to 0
        if s < warmup:
            return (s + 1) / warmup
        return max(0.0, (total_steps - s) / max(1, total_steps - warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    def check(tag):
        m = validate(tok, model, val, ids_a, ids_b, args.max_len)
        print(f"[{tag}] validation: agrees with human {m['agree']:.1%} | "
              f"self-favour {m['self_favour']:.1%} | changed with order {m['position']:.1%}")
        return m

    best = check("before training")
    best_score, bad_checks = best["agree"], 0
    log = [{"seen": 0, **best}]

    model.train()
    seen, running = 0, []
    t0 = time.time()
    order = [examples[i % len(examples)] for i in range(total_ex)]
    for i, ex in enumerate(order):
        enc = tok(J.chat_text(tok, ex["text"]), return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        log_probs = torch.log_softmax(logits, dim=-1)[0]
        # loss = -log( P(correct letter) ), adding up every spelling of that letter
        loss = -torch.logsumexp(log_probs[label_ids[ex["label"]]], dim=0)
        (loss / args.grad_accum).backward()
        running.append(loss.item())
        seen += 1

        if seen % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if seen % 50 == 0:
            el = time.time() - t0
            print(f"  {seen}/{total_ex} examples | loss {sum(running) / len(running):.3f} | "
                  f"{el / 60:.1f} min, ~{el / seen * (total_ex - seen) / 60:.0f} min left")
            running = []
        if seen % args.eval_every == 0:
            m = check(f"after {seen} examples")
            log.append({"seen": seen, **m})
            if m["agree"] > best_score:
                best_score, bad_checks = m["agree"], 0
                model.save_pretrained(out)
                print(f"  -> best so far, adapter saved to {out}")
            else:
                bad_checks += 1
                if bad_checks >= args.patience:
                    print("  -> no improvement for a while, stopping early")
                    break

    if seen % args.eval_every != 0:
        m = check("end of training")
        log.append({"seen": seen, **m})
        if m["agree"] > best_score:
            best_score = m["agree"]
            model.save_pretrained(out)
            print(f"  -> best so far, adapter saved to {out}")
    if not (out / "adapter_config.json").exists():
        model.save_pretrained(out)
        print(f"  (never beat the starting score; saved the final adapter to {out} anyway)")
    (out / "train_log.json").write_text(json.dumps(
        {"args": vars(args), "too_long_pairs_dropped": skipped, "checks": log}, indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min ({skipped} too-long pairs were left out)")


if __name__ == "__main__":
    main()
