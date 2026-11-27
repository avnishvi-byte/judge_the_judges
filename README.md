# Judge the Judges

**Do LLM judges read the answers, or just pick the first one?**

LLMs are widely used to grade other LLMs ("LLM-as-a-judge"). I tested three open judges on real
Chatbot Arena battles with human votes, measured how often their verdict depends on the **order**
of the answers or on **who wrote** the answer, and fixed it with a small LoRA.

**Demo video:** [judge_the_judges_demo.mp4](judge_the_judges_demo.mp4) (live before/after runs of all three judges)

Built on rented GPUs from [Vast.ai](https://vast.ai) · #BuiltOnVast

## The test

- **Data:** 2,074 held-out English, single-turn battles from
  [lmarena-ai/arena-human-preference-100k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-100k)
  with a clear human winner. In every pair, one of the two answers was written by the judge itself.
- **Ask twice:** each pair is judged in both orders (A/B, then swapped). A fair judge picks the same
  *answer* both times; a position-biased judge picks the same *slot*.
- **Score:** the judge's preference is read from the next-token probabilities of "A" vs "B"
  (all spellings of each letter, computed in fp32).
- **Judges:** Llama-3.1-8B-Instruct, Gemma-2-9B-it, Phi-3-mini-4k-instruct, all at full precision (bf16).

## The fix

A LoRA adapter (r=16, alpha=32, all linear layers, under 1% of the weights) trained on separate
Arena battles (no test question appears in training). Every training pair is shown in **both
orders**, with the human's vote as the target; pairs where the judge's own answer won are
up-sampled so it cannot learn "always reject my own answer". The best checkpoint is chosen on a
held-out validation set, with early stopping.

## Results (held-out test, before → after LoRA)

| Judge | Test pairs | Verdict flips when order is swapped | Agrees with human | Self-favour* | Picks first slot (fair = 50%) |
|---|---|---|---|---|---|
| Llama-3.1-8B | 600 | 64.5% → **25.3%** | 52.2% → **57.8%** | 51.8% → 47.4% | 79.8% → **54.2%** |
| Phi-3-mini | 450 | 48.7% → **22.4%** | 59.9% → **64.1%** | 36.2% → **29.3%** | 55.2% → **49.7%** |
| Gemma-2-9B | 1024 | 32.0% → **24.2%** | 55.6% → **63.8%** | 53.8% → **37.2%** | 57.3% → **53.3%** |

\*Self-favour: of the judgments where the human rejected the judge's own answer, how often the judge still picked it.

**Finding:** position bias is easy to reduce with a cheap LoRA. Self-preference depends on the
model: it dropped a lot for Gemma, but barely for Llama (Llama still picks its own answer 54.5% of
the time, vs 36% for humans).

Before/after charts are in `charts/*_vs_before/4_before_after.png`.

## Run it

```bash
# PyTorch first (CUDA 12.8 build), then the pinned requirements
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python scripts/01_prep.py                 # build TEST/TRAIN splits from the Arena dataset
bash scripts/run_vast.sh llama            # test before -> train LoRA -> test after -> charts
python scripts/05_app.py --judge llama --quant none --share   # live before/after demo UI
```

Llama and Gemma are gated on Hugging Face: accept their licenses and run `hf auth login` first.
Each judge took about an hour end to end on a single 48 GB GPU.

| Script | What it does |
|---|---|
| `01_prep.py` | Filters Arena battles and makes per-judge TEST/TRAIN splits (no question shared across splits) |
| `02_judge.py` | Runs a judge on the TEST set in both orders and prints the summary |
| `03_train.py` | Trains the LoRA (both orders, human vote as target, validation + early stopping) |
| `04_analyze.py` | Charts, and the before/after comparison |
| `05_app.py` | Gradio demo: the same model before vs after LoRA, side by side |
| `06_export_viewer.py` | Exports results for the static results viewer (`viewer/index.html`) |
| `run_vast.sh` | The whole pipeline for one judge |

## Author

Avnish Shukla · MS in Computer Science, University of Southern California (graduating May 2027)
