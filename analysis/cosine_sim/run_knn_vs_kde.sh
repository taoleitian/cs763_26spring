#!/bin/bash

# 设置实验参数
SEED=42
N_KNOWN_PAIRS=1000
OUTPUT_DIR="results_knn_vs_kde_comparison"
COMPARE_K_VALUES="10,20,50"
KDE_BANDWIDTH=0.1
KDE_KERNEL="gaussian"

# 创建输出目录
mkdir -p $OUTPUT_DIR

# 运行KNN和KDE对比实验
python kde.py \
  --seed $SEED \
  --n_known_pairs $N_KNOWN_PAIRS \
  --output_dir $OUTPUT_DIR \
  --compare_knn_kde \
  --compare_k_values $COMPARE_K_VALUES \
  --kde_bandwidth $KDE_BANDWIDTH \
  --kde_kernel $KDE_KERNEL

echo "KNN vs KDE对比实验完成，结果保存在 $OUTPUT_DIR 目录中" 