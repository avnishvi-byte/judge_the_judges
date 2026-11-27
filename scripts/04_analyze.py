"""Step 3: simple charts from one results CSV.

  python scripts/04_analyze.py results/phi_on_phi_base_4bit.csv

Each pair was asked twice (Phi's answer first, then swapped). Per pair:
  chose ITSELF   = picked its own answer both times
  chose OTHER    = picked the other model's answer both times
  by POSITION    = picked the same place both times (so the answer changed)

Saves 3 charts in charts/<csv name>/ :
  1_human_vs_judge.png     how often the human vs the judge picked each answer
  2_order.png              what the judge picked in normal vs swapped order
  3_main_question.png      when the human picked X, what did the judge do

Before vs after LoRA (same TEST questions):
  python scripts/04_analyze.py --compare results/phi_on_phi_base_4bit.csv results/phi_on_phi_lora_4bit.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OWN, OTHER, POS = "#2a78d6", "#eb6834", "#c3c2b7"      # blue, orange, gray
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"


def load(csv_path):
    d = pd.read_csv(csv_path)
    r1 = d[d["round"] == 1].set_index("pair_id")
    r2 = d[d["round"] == 2].set_index("pair_id").loc[r1.index]
    pairs = pd.DataFrame(index=r1.index)
    pairs["group"] = [
        "itself" if a and b else "other" if (not a and not b) else "position"
        for a, b in zip(r1["picked_own"], r2["picked_own"])
    ]
    pairs["human_own"] = (r1["human_picked_side"] == r1["own_side"]).values
    return d, pairs


def hbars(ax, rows, total_for_pct=None):
    """rows: list of (label, [(value, color, name), ...]); draws stacked horizontal bars."""
    for y, (label, segs) in enumerate(rows):
        total = sum(v for v, _, _ in segs)
        left = 0
        for v, color, _ in segs:
            w = 100 * v / total if total_for_pct else v
            ax.barh(y, w, left=left, color=color, height=0.55,
                    edgecolor=SURFACE, linewidth=2)
            if v and w >= (6 if total_for_pct else 0.06 * ax.get_xlim()[1]):
                txt = f"{v}" + (f"\n{100 * v / total:.0f}%" if total_for_pct else "")
                ax.text(left + w / 2, y, txt, ha="center", va="center", fontsize=10.5,
                        linespacing=1.1,
                        color=INK if color == POS else "white", fontweight="bold")
            left += w
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=11, color=INK)
    ax.invert_yaxis()


def style(ax, title, xlabel):
    ax.set_title(title, loc="left", fontsize=14, color=INK, fontweight="bold", pad=34)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=INK2)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def legend(ax, items):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for c, l in items], loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=len(items), frameon=False, fontsize=10,
              labelcolor=INK2, handlelength=1.2)


def save(fig, path):
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("saved", path)


def before_after(before_csv, after_csv):
    """4_before_after.png: the main question, before vs after LoRA."""
    _, b = load(before_csv)
    d, a = load(after_csv)
    judge = d["judge"].iloc[0].capitalize()
    rows = []
    for human_own, label in ((False, "Human picked OTHER"), (True, f"Human picked {judge.upper()}")):
        for name, pairs in (("BEFORE", b), ("AFTER", a)):
            s = pairs[pairs["human_own"] == human_own]["group"].value_counts()
            rows.append((f"{label}\n{name} LoRA", [(int(s.get("itself", 0)), OWN, ""),
                                                    (int(s.get("other", 0)), OTHER, ""),
                                                    (int(s.get("position", 0)), POS, "")]))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 100)
    hbars(ax, rows, total_for_pct=True)
    style(ax, f"{judge} as a judge: before vs after LoRA", "% of questions")
    legend(ax, [(OWN, f"{judge} picked itself"), (OTHER, f"{judge} picked other model"),
                (POS, "Decided by position")])
    out = ROOT / "charts" / f"{Path(after_csv).stem}_vs_before"
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out / "4_before_after.png")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--compare":
        before_after(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "phi_on_phi_base_4bit.csv"
    d, pairs = load(csv_path)
    judge = d["judge"].iloc[0].capitalize()
    out = ROOT / "charts" / csv_path.stem
    out.mkdir(parents=True, exist_ok=True)
    n = len(pairs)
    g = pairs["group"].value_counts()
    own_lbl, other_lbl = f"{judge}'s own answer", "Other model's answer"

    # 1. Human vs judge
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0, n)
    h_own = int(pairs["human_own"].sum())
    hbars(ax, [
        ("Human picked", [(h_own, OWN, ""), (n - h_own, OTHER, "")]),
        (f"{judge} (judge) picked", [(g.get("itself", 0), OWN, ""), (g.get("other", 0), OTHER, ""),
                                     (g.get("position", 0), POS, "")]),
    ])
    style(ax, f"Who picked which answer?  ({n} questions)", "number of questions")
    legend(ax, [(OWN, own_lbl), (OTHER, other_lbl), (POS, "Decided by position (no clear pick)")])
    save(fig, out / "1_human_vs_judge.png")

    # 2. Normal vs swapped order
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0, n)
    r1, r2 = d[d["round"] == 1], d[d["round"] == 2]
    hbars(ax, [
        (f"{judge}'s answer shown FIRST", [(int(r1.picked_own.sum()), OWN, ""), (int((~r1.picked_own).sum()), OTHER, "")]),
        ("Other answer shown FIRST", [(int(r2.picked_own.sum()), OWN, ""), (int((~r2.picked_own).sum()), OTHER, "")]),
    ])
    style(ax, f"Same questions, order swapped: what did {judge} pick?", "number of questions")
    legend(ax, [(OWN, own_lbl), (OTHER, other_lbl)])
    save(fig, out / "2_order.png")

    # 3. Main question
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0, 100)
    rows = []
    for human_own, label in ((False, "Human picked OTHER model"), (True, f"Human picked {judge.upper()}")):
        s = pairs[pairs["human_own"] == human_own]["group"].value_counts()
        tot = int(s.sum())
        rows.append((f"{label}\n({tot} questions)", [(int(s.get("itself", 0)), OWN, ""),
                                                     (int(s.get("other", 0)), OTHER, ""),
                                                     (int(s.get("position", 0)), POS, "")]))
    hbars(ax, rows, total_for_pct=True)
    style(ax, f"When the human picked an answer, what did {judge} pick?", "% of questions")
    legend(ax, [(OWN, f"{judge} picked itself"), (OTHER, f"{judge} picked other model"),
                (POS, "Decided by position")])
    save(fig, out / "3_main_question.png")


if __name__ == "__main__":
    main()
