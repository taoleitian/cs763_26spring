#!/bin/bash

# 设置参数
SEED=42
N_KNOWN_PAIRS=1000
OUTPUT_DIR="results_knn_vs_idw_comparison"
COMPARE_K_VALUES="10,20,50"
IDW_POWER=2.0

# 运行KNN和IDW对比实验
python kde.py \
  --seed $SEED \
  --n_known_pairs $N_KNOWN_PAIRS \
  --output_dir $OUTPUT_DIR \
  --compare_knn_idw \
  --compare_k_values $COMPARE_K_VALUES \
  --idw_power $IDW_POWER

echo "KNN vs IDW对比实验完成，结果保存在 $OUTPUT_DIR 目录中" 