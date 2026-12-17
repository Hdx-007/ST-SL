#!/usr/bin/env bash
# 等 SC2 pickle 到位后直接执行：
#   ./run_sc2_experiments.sh /path/to/scrimmage4_link_dataset.pickle [MODEL] [OUT_DIR]
# MODEL 默认 CNN2DSmall（沙箱 CPU 实测）；GPU 上可传 CNN2D。
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "用法: $0 /path/to/scrimmage4_link_dataset.pickle [CNN2DSmall|CNN2D] [OUT_DIR]" >&2
  exit 1
fi

SC2_DATA="$1"
MODEL="${2:-CNN2DSmall}"
OUT_DIR="${3:-results/team_run_$(date +%Y%m%d_%H%M%S)}"

if [ ! -f "$SC2_DATA" ]; then
  echo "找不到数据集: $SC2_DATA" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
echo "SC2_DATA=$SC2_DATA"
echo "MODEL=$MODEL"
echo "OUT_DIR=$OUT_DIR"

python run_experiments.py \
  --data sc2 \
  --sc2_data_path "$SC2_DATA" \
  --seeds 42 43 44 \
  --model "$MODEL" \
  --num_rounds 30 \
  --out_dir "$OUT_DIR" 2>&1 | tee "$OUT_DIR/run.log"
