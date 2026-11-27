"""Download the Arena dataset (once) and print what is inside it."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Keep the Hugging Face download cache inside the project so it is easy to find.
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))

from datasets import load_dataset  # noqa: E402  (import after HF_HOME is set)

ds = load_dataset("lmarena-ai/arena-human-preference-100k", split="train")
print("Rows:", len(ds))
print("Columns:", ds.column_names)
print("Features:", ds.features)

row = ds[0]
for k, v in row.items():
    s = repr(v)
    print(f"\n--- {k} ---\n{s[:600]}")
