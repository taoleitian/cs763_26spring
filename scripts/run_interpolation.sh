#!/bin/bash

# 设置CUDA设备
export CUDA_VISIBLE_DEVICES="0,1,2,3"

# 设置HuggingFace缓存目录
export HF_HOME="/nobackup2/taoleitian/HF"

# 创建输出目录
OUTPUT_DIR="reward_model_interpolated_outliers"
mkdir -p $OUTPUT_DIR

# 运行插值离群点生成和训练脚本
echo "开始运行插值离群点生成和训练..."
python rm_eval/train/interpolation_outliers.py

echo "训练完成！结果保存在 $OUTPUT_DIR 目录" 