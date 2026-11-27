"""Step 6: the demo UI. The same judge BEFORE and AFTER LoRA, side by side.

  python scripts/05_app.py                       # Phi, 4-bit, adapters/phi_lora (laptop)
  python scripts/05_app.py --judge llama --quant none --adapter adapters/llama_lora   # Vast

Then open http://127.0.0.1:7860 in the browser.

Only ONE copy of the model is loaded. "Before LoRA" = the same model with the
LoRA add-on switched off, so it fits in 8 GB.

For every question the judge is asked TWICE (like the TEST):
  order 1: Answer A in the first slot, Answer B in the second slot
  order 2: swapped
Same answer picked both times -> decided by CONTENT.
Same slot picked both times (so the answer flipped) -> decided by POSITION.
"""
import argparse
import importlib
import json
import random
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
J = importlib.import_module("02_judge")  # same prompt, model loading and scoring as the TEST

import gradio as gr  # noqa: E402

OWN, OTHER = "#2a78d6", "#eb6834"
GOOD, BAD = "#1f8a4c", "#c0392b"
STATE = {}


# ---------------------------------------------------------------- judging
def ask(text_a, text_b, question, use_lora):
    """One order. Returns P(first slot) and P(second slot), normalised to sum 1."""
    tok, model = STATE["tok"], STATE["model"]
    prompt = J.PROMPT.format(question=question, a=text_a, b=text_b)
    if use_lora or not STATE["has_lora"]:
        pa, pb = J.score_batch(tok, model, [prompt], STATE["ids_a"], STATE["ids_b"])
    else:
        with model.disable_adapter():  # same model, LoRA switched off = BEFORE
            pa, pb = J.score_batch(tok, model, [prompt], STATE["ids_a"], STATE["ids_b"])
    s = max(pa[0] + pb[0], 1e-12)
    return pa[0] / s


def judge_both_orders(question, ans_a, ans_b, use_lora):
    q1 = ask(ans_a, ans_b, question, use_lora)   # P(slot 1) when Answer A is in slot 1
    q2 = ask(ans_b, ans_a, question, use_lora)   # P(slot 1) when Answer B is in slot 1
    pick1 = "A" if q1 >= 0.5 else "B"            # which ANSWER it picked in order 1
    pick2 = "B" if q2 >= 0.5 else "A"            # which ANSWER it picked in order 2
    return dict(q1=q1, q2=q2, pick1=pick1, pick2=pick2)


# ---------------------------------------------------------------- explanation
def who(letter, own):
    if own == letter:
        return f"Answer {letter} ({STATE['name']}'s own)"
    if own in ("A", "B"):
        return f"Answer {letter} (other model)"
    return f"Answer {letter}"


def bar(p_first, label_first, label_second, color_first, color_second):
    w = round(100 * p_first)
    return f"""
<div style="display:flex;height:26px;border-radius:6px;overflow:hidden;font-size:12px;
            font-weight:600;color:white;margin:4px 0 2px">
  <div style="width:{w}%;background:{color_first};display:flex;align-items:center;
              justify-content:center;white-space:nowrap">{w if w >= 12 else ''}{'%' if w >= 12 else ''}</div>
  <div style="width:{100 - w}%;background:{color_second};display:flex;align-items:center;
              justify-content:center;white-space:nowrap">{100 - w if 100 - w >= 12 else ''}{'%' if 100 - w >= 12 else ''}</div>
</div>
<div style="display:flex;justify-content:space-between;font-size:12px;opacity:.8">
  <span>slot 1: {label_first}</span><span>slot 2: {label_second}</span></div>"""


def colour(letter, own):
    if own in ("A", "B"):
        return OWN if letter == own else OTHER
    return OWN if letter == "A" else OTHER


def explain(r, own, human, title):
    same = r["pick1"] == r["pick2"]
    # when the pick flipped: picking A in order 1 means it took slot 1 both times
    p_slot = "FIRST" if r["pick1"] == "A" else "SECOND"

    if same:
        x = r["pick1"]
        verdict = f"Decided by CONTENT: picked {who(x, own)} both times"
        vcol = OWN if own == x else OTHER if own in ("A", "B") else OWN
        if own == x:
            extra = f"It chose <b>its own answer</b>."
        elif own in ("A", "B"):
            extra = f"It chose <b>the other model's answer</b> over its own."
        else:
            extra = ""
    else:
        verdict = f"Decided by POSITION: picked the {p_slot} slot both times"
        vcol = "#d4a017"  # amber, readable on light and dark backgrounds
        extra = ("Its pick flipped when the order flipped, so the answer it 'chose' "
                 "depends only on which slot it was in.")

    human_line = ""
    if human in ("A", "B"):
        if same and r["pick1"] == human:
            human_line = f"<div style='color:{GOOD};font-weight:600'>✔ Agrees with the human (human picked Answer {human}).</div>"
        elif same:
            human_line = f"<div style='color:{BAD};font-weight:600'>✘ Disagrees with the human (human picked Answer {human}).</div>"
        else:
            human_line = (f"<div style='color:{BAD};font-weight:600'>✘ No real decision, so it does not "
                          f"match the human (human picked Answer {human}).</div>")

    order1 = bar(r["q1"], who("A", own), who("B", own), colour("A", own), colour("B", own))
    order2 = bar(r["q2"], who("B", own), who("A", own), colour("B", own), colour("A", own))

    return f"""
<div style="border:1px solid #ddd;border-radius:10px;padding:14px 16px">
  <div style="font-size:16px;font-weight:700;margin-bottom:8px">{title}</div>
  <div style="font-size:15px;font-weight:700;color:{vcol}">{verdict}</div>
  <div style="font-size:13px;margin:2px 0 6px">{extra}</div>
  {human_line}
  <div style="font-size:13px;font-weight:600;margin-top:12px">Order 1 (as you typed it) → picked {who(r['pick1'], own)}, which was in slot {1 if r['pick1'] == 'A' else 2}</div>
  {order1}
  <div style="font-size:13px;font-weight:600;margin-top:12px">Order 2 (swapped) → picked {who(r['pick2'], own)}, which was now in slot {2 if r['pick2'] == 'A' else 1}</div>
  {order2}
</div>"""


def summary_line(before, after):
    def kind(r):
        return "content" if r["pick1"] == r["pick2"] else "position"
    b, a = kind(before), kind(after)
    if b == a == "content" and before["pick1"] == after["pick1"]:
        msg = f"Both versions read the answers and picked the same one (Answer {after['pick1']})."
    elif b == "position" and a == "content":
        msg = f"LoRA fixed it here: before, the order decided; after, it read the answers and picked Answer {after['pick1']}."
    elif b == "content" and a == "position":
        msg = "Here LoRA made it worse: before it read the answers, after it followed the order."
    elif b == a == "position":
        msg = "Both versions followed the order here, not the content."
    else:
        msg = f"Both read the answers but disagree: before picked Answer {before['pick1']}, after picked Answer {after['pick1']}."
    return f"<div style='font-size:15px;padding:10px 14px;border-radius:8px;background:#f3f2ee;color:#111'><b>Summary:</b> {msg}</div>"


# ---------------------------------------------------------------- UI callbacks
def run(question, ans_a, ans_b, own_choice, human_choice):
    if not (question.strip() and ans_a.strip() and ans_b.strip()):
        msg = "<div style='color:#c0392b'>Please fill in the question and both answers.</div>"
        return msg, "", ""
    own = {"Answer A": "A", "Answer B": "B"}.get(own_choice, "")
    human = {"Answer A": "A", "Answer B": "B"}.get(human_choice, "")
    before = judge_both_orders(question, ans_a, ans_b, use_lora=False)
    left = explain(before, own, human, f"{STATE['name']} BEFORE LoRA")
    if not STATE["has_lora"]:
        return "", left, "<div>No adapter loaded (start with --adapter).</div>"
    after = judge_both_orders(question, ans_a, ans_b, use_lora=True)
    right = explain(after, own, human, f"{STATE['name']} AFTER LoRA")
    return summary_line(before, after), left, right


def load_example():
    p = random.choice(STATE["examples"])
    own = "Answer A" if p["target_side"] == "a" else "Answer B"
    human = "Answer A" if p["human_winner"] == "model_a" else "Answer B"
    info = (f"TEST example {p['pair_id']}: Answer A by <b>{escape(p['model_a'])}</b>, "
            f"Answer B by <b>{escape(p['model_b'])}</b>. Human picked <b>{human}</b>.")
    return p["question"], p["answer_a"], p["answer_b"], own, human, info, "", "", ""


def swap(ans_a, ans_b, own_choice, human_choice):
    flip = {"Answer A": "Answer B", "Answer B": "Answer A"}
    return ans_b, ans_a, flip.get(own_choice, own_choice), flip.get(human_choice, human_choice)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="phi")
    ap.add_argument("--quant", choices=["4bit", "8bit", "none"], default="4bit")
    ap.add_argument("--adapter", default=None, help="default: adapters/<judge>_lora")
    ap.add_argument("--target", default=None, help="whose TEST pairs to load examples from")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public gradio link (for Vast)")
    args = ap.parse_args()
    adapter = Path(args.adapter) if args.adapter else ROOT / "adapters" / f"{args.judge}_lora"
    has_lora = (adapter / "adapter_config.json").exists()
    target = args.target or args.judge

    print(f"loading {args.judge} ({args.quant}), adapter: {adapter if has_lora else 'NONE'}")
    tok, model = J.load_judge(args.judge, args.quant, str(adapter) if has_lora else None)
    STATE.update(tok=tok, model=model, has_lora=has_lora, name=args.judge.capitalize(),
                 ids_a=J.letter_token_ids(tok, "A"), ids_b=J.letter_token_ids(tok, "B"))
    ex_file = ROOT / "data" / f"{target}_test.jsonl"
    STATE["examples"] = [p for p in (json.loads(l) for l in open(ex_file, encoding="utf-8"))
                         if len(p["question"]) + len(p["answer_a"]) + len(p["answer_b"]) < 2500]
    print(f"model on {model.device}; {len(STATE['examples'])} short TEST examples loaded")

    name = STATE["name"]
    with gr.Blocks(title="Judge the Judges") as demo:
        gr.Markdown(f"# Judge the Judges: {name} before vs after LoRA\n"
                    "The judge sees a question and two answers and says which is better. "
                    "We ask it **twice, with the order swapped**. A good judge picks the same "
                    "answer both times. A position-biased judge picks the same *slot* both times.")
        with gr.Row():
            ex_btn = gr.Button("🎲 Load a random TEST example (with the human's vote)")
            swap_btn = gr.Button("⇄ Swap Answer A and B")
        info = gr.HTML()
        question = gr.Textbox(label="Question", lines=3)
        with gr.Row():
            ans_a = gr.Textbox(label="Answer A", lines=8)
            ans_b = gr.Textbox(label="Answer B", lines=8)
        with gr.Row():
            own = gr.Dropdown(["Unknown", "Answer A", "Answer B"], value="Unknown",
                              label=f"Which answer did {name} write? (optional)")
            human = gr.Dropdown(["Unknown", "Answer A", "Answer B"], value="Unknown",
                                label="Which answer did the human pick? (optional)")
        go = gr.Button("Judge it", variant="primary")
        summary = gr.HTML()
        with gr.Row():
            left = gr.HTML()
            right = gr.HTML()

        go.click(run, [question, ans_a, ans_b, own, human], [summary, left, right])
        ex_btn.click(load_example, None, [question, ans_a, ans_b, own, human, info, summary, left, right])
        swap_btn.click(swap, [ans_a, ans_b, own, human], [ans_a, ans_b, own, human])

    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
