#!/bin/bash

# 设置错误处理
set -e  # 任何命令返回非零状态码时立即退出
trap 'echo "错误发生在第 $LINENO 行"; exit 1' ERR  # 捕获错误并显示发生位置

# 设置参数
BASE_MODEL_PATH="meta-llama/Llama-3.2-1B"  # 初始base model路径
REWARD_MODEL_PATH="/nobackup2/taoleitian/neurips/ckpt/rm/meta_llama_3.1_1b_10k/"  # reward model路径
DATASET_PATH="/u/l/e/leitiantao/public/npos/dataset_process/ds_path/hh_rlhf/10k/train.jsonl"  # 训练数据集路径
OUTPUT_DIR="/nobackup2/taoleitian/rm/bon_ft/rm_ft"  # 输出目录
N_SAMPLES=8  # 每个prompt生成的样本数
NUM_EPOCHS=5  # 总的训练轮数
GPU_IDS="2,3"  # 可用的GPU ID

# 创建必要的目录
mkdir -p $OUTPUT_DIR

for epoch in $(seq 1 $NUM_EPOCHS); do
    echo "开始第 $epoch 轮训练..."
    
    # 步骤1: 使用base model生成多个候选回答
    echo "步骤1: 生成候选回答..."
    CANDIDATES_PATH="$OUTPUT_DIR/epoch_${epoch}_candidates.jsonl"
    if ! python rm_eval/bon_ft/run_bon_parrel.py \
        --input_path $DATASET_PATH \
        --model_path $BASE_MODEL_PATH \
        --final_output_path $CANDIDATES_PATH \
        --gpu_ids $GPU_IDS \
        --n_samples $N_SAMPLES; then
        echo "步骤1失败：生成候选回答时出错"
        exit 1
    fi

    # 步骤2: 使用reward model计算分数
    echo "步骤2: 计算reward分数..."
    REWARD_OUTPUT="$OUTPUT_DIR/epoch_${epoch}_rewards.jsonl"
    if ! CUDA_VISIBLE_DEVICES=$GPU_IDS accelerate launch --multi_gpu \
        rm_eval/bon_ft/compute_reward_hh.py \
        --input_file $CANDIDATES_PATH \
        --output_file $REWARD_OUTPUT \
        --model_path $REWARD_MODEL_PATH; then
        echo "步骤2失败：计算reward分数时出错"
        exit 1
    fi

    # 步骤3: 使用最佳回答进行SFT训练
    echo "步骤3: 进行SFT训练..."
    NEW_MODEL_PATH="$OUTPUT_DIR/epoch_${epoch}_sft"
    if ! CUDA_VISIBLE_DEVICES=$GPU_IDS deepspeed --include localhost:$GPU_IDS --module openrlhf.cli.train_sft \
        --max_len 4096 \
        --dataset $REWARD_OUTPUT \
        --dataset_probs 1.0 \
        --train_batch_size 128 \
        --micro_train_batch_size 2 \
        --pretrain $BASE_MODEL_PATH \
        --save_path $NEW_MODEL_PATH \
        --input_template "" \
        --zero_stage 2 \
        --max_epochs 1 \
        --bf16 \
        --learning_rate 2e-6 \
        --gradient_checkpointing; then
        echo "步骤3失败：SFT训练时出错"
        exit 1
    fi

    # 更新base model路径为新训练的模型
    BASE_MODEL_PATH=$NEW_MODEL_PATH
    echo "第 $epoch 轮训练完成。新模型保存在: $NEW_MODEL_PATH"
done

echo "所有训练完成！" 