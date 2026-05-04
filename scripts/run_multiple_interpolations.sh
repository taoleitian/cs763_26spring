#!/bin/bash

# 设置CUDA设备
export CUDA_VISIBLE_DEVICES="0,1,2,3"

# 设置HuggingFace缓存目录
export HF_HOME="/nobackup2/taoleitian/HF"

# 创建结果汇总目录
RESULTS_DIR="interpolation_results_summary"
mkdir -p $RESULTS_DIR

# 定义要尝试的插值系数
ALPHAS=(0.5 0.6 0.7 0.8 0.9 0.95)
NUM_OUTLIERS=5000

# 循环尝试不同的插值系数
for alpha in "${ALPHAS[@]}"; do
    echo "======================================"
    echo "开始训练 alpha=$alpha 的模型..."
    echo "======================================"
    
    # 运行带参数的脚本
    python rm_eval/train/run_interpolation_with_params.py --alpha $alpha --num_outliers $NUM_OUTLIERS --use_original_data
    
    # 复制结果到汇总目录
    OUTPUT_DIR="reward_model_interpolated_alpha_${alpha}_outliers_${NUM_OUTLIERS}"
    cp "${OUTPUT_DIR}/results.txt" "${RESULTS_DIR}/results_alpha_${alpha}.txt"
    
    echo "alpha=$alpha 的模型训练完成"
    echo ""
done

# 汇总所有结果
echo "汇总所有结果..."
echo "插值系数(alpha) | 准确率 | AUROC" > "${RESULTS_DIR}/summary.txt"
echo "--------------- | ------ | -----" >> "${RESULTS_DIR}/summary.txt"

for alpha in "${ALPHAS[@]}"; do
    accuracy=$(grep "奖励模型成对比较准确率" "${RESULTS_DIR}/results_alpha_${alpha}.txt" | awk '{print $2}')
    auroc=$(grep "奖励模型AUROC" "${RESULTS_DIR}/results_alpha_${alpha}.txt" | awk '{print $2}')
    echo "$alpha | $accuracy | $auroc" >> "${RESULTS_DIR}/summary.txt"
done

echo "所有模型训练完成！结果汇总在 ${RESULTS_DIR}/summary.txt" 