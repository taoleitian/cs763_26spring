#!/bin/bash

# 设置路径
INPUT_DIR="/u/l/e/leitiantao/public/npos/dataset_process/ds_path/math"
OUTPUT_DIR="/u/l/e/leitiantao/public/npos/dataset_process/ds_path/math_dataset"

# 运行转换脚本
python convert_jsonl_to_dataset.py --input_dir "$INPUT_DIR" --output_dir "$OUTPUT_DIR"

echo "转换完成！现在您可以使用以下路径作为数据集路径："
echo "$OUTPUT_DIR" 