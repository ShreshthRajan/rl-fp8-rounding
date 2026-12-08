#!/bin/bash
# End-to-end check of --fp8-param-rounding in Megatron on one Hopper GPU.
#
# Trains a 4-layer GPT on mock data with FP8 primary weights (--fp8-param-gather, blockwise recipe) at lr 1e-5,
# where each update is much smaller than an E4M3 cell. It runs three times: bf16 parameters (FP8 GEMMs only), FP8
# parameters with round to nearest, and FP8 parameters with the fixed threshold. For each run it prints the loss and
# the mean fraction of FP8 parameter bytes that change per optimizer step.
#
# Run from a Megatron-LM checkout of NVIDIA/Megatron-LM#9845:
#   bash /path/to/rl-fp8-rounding/megatron/e2e_stall.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
export CUDA_DEVICE_MAX_CONNECTIONS=1 NVTE_FP8_BLOCK_SCALING_FP32_SCALES=0
COMMON="--num-layers 4 --hidden-size 512 --ffn-hidden-size 2048 --num-attention-heads 8 --seq-length 512
 --max-position-embeddings 512 --micro-batch-size 8 --global-batch-size 8 --train-iters 300 --lr 1e-5 --min-lr 1e-5
 --lr-decay-style constant --lr-warmup-iters 0 --weight-decay 0 --clip-grad 1.0 --mock-data --tokenizer-type NullTokenizer
 --vocab-size 8192 --bf16 --log-interval 10 --eval-iters 0 --eval-interval 100000 --transformer-impl transformer_engine
 --use-distributed-optimizer --seed 1234 --fp8-format e4m3 --fp8-recipe blockwise"
mkdir -p e2e_logs
for mode in bf16_params nearest fixed_threshold; do
  if [ "$mode" = bf16_params ]; then EXTRA=""; else EXTRA="--fp8-param-gather --fp8-param-rounding $mode"; fi
  torchrun --nproc_per_node 1 --master_port 29531 "$HERE/count_fp8_changes.py" $COMMON $EXTRA > "e2e_logs/$mode.log" 2>&1
  echo "== $mode (exit $?)"
  grep -E "iteration +(50|100|200|300)/" "e2e_logs/$mode.log" | sed -E 's/.*iteration +([0-9]+)\/.*lm loss: ([0-9.E+-]+).*/  step \1  loss \2/'
  grep FP8CHANGED "e2e_logs/$mode.log" | awk '{s += $2; n++} END {if (n) printf "  FP8 bytes changed per step: %.5f (mean over %d steps)\n", s / n, n}'
done
