#!/bin/bash
# Run the whole pipeline for ONE judge on Vast (full precision, no 4-bit).
#   bash scripts/run_vast.sh gemma
#   bash scripts/run_vast.sh llama
#   bash scripts/run_vast.sh phi
# Steps: test before LoRA -> charts -> LoRA training -> test after LoRA -> before/after chart
set -e
J=$1
if [ -z "$J" ]; then echo "usage: bash scripts/run_vast.sh gemma|llama|phi"; exit 1; fi
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/hf_cache"
BASE=results/${J}_on_${J}_base_none.csv
LORA=results/${J}_on_${J}_lora_none.csv

echo "===== [1/5] $J: TEST before LoRA ====="
python scripts/02_judge.py --judge $J --quant none --batch_size 8
echo "===== [2/5] $J: charts ====="
python scripts/04_analyze.py $BASE
echo "===== [3/5] $J: LoRA training ====="
python scripts/03_train.py --judge $J --quant none --max_len 4096
# a NEW adapter was just trained, so an old "after" file must not be reused
rm -f $LORA
echo "===== [4/5] $J: TEST after LoRA ====="
python scripts/02_judge.py --judge $J --quant none --batch_size 8 --adapter adapters/${J}_lora
echo "===== [5/5] $J: before/after chart ====="
python scripts/04_analyze.py --compare $BASE $LORA
echo "===== $J ALL DONE ====="
