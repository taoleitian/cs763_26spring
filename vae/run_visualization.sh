#!/bin/bash

# VAE训练与可视化脚本
# 基于参考脚本：/u/l/e/leitiantao/public/npos/rm_eval/hh_rlhf/vae/bash/run_vae_pipeline.sh

# 默认参数
INPUT_FEATURES="/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/train_10k.npy"  # 默认的输入特征文件路径
OUTPUT_DIR="/nobackup2/taoleitian/rm/vae_results/visualization/gemma_0.0"  # 输出目录
START_STEP=1  # 开始执行的步骤（1为训练VAE）

# VAE训练参数
LOAD_MODEL=""  # 如果需要加载已有模型
LATENT_DIM=32  # 潜在空间维度
HIDDEN_DIMS="128"  # 隐藏层维度，可以是多个数字，空格分隔
BATCH_SIZE=128  # 批处理大小
EPOCHS=50  # 训练轮数
LR=1e-4  # 学习率
TEMPERATURE=1.0  # 温度参数
CONTRASTIVE_WEIGHT=0.00 # 对比损失权重
USE_SHARED_VAE=true  # 使用SharedVAE（共享编码器）而不是DualVAE（双编码器）
NUM_SAMPLES=1000 # 如果为0，使用所有样本；否则随机选择指定数量的样本
VIS_NUM_SAMPLES=1000  # 可视化样本数量

# 通用参数
SEED=42  # 随机种子
GPU_ID="0"  # 使用的GPU ID

# 显示帮助信息的函数
show_help() {
    echo "VAE训练与PCA可视化脚本"
    echo ""
    echo "用法: $0 [选项]"
    echo ""
    echo "主要选项:"
    echo "  -i, --input PATH        输入特征文件路径（可选，默认: $INPUT_FEATURES）"
    echo "  -o, --output DIR        输出目录 (默认: $OUTPUT_DIR)"
    echo "      --start-step N      从哪一步开始执行 (1=训练VAE) (默认: $START_STEP)"
    echo ""
    echo "VAE训练选项:"
    echo "      --load-model PATH   加载已有模型的路径（可选）"
    echo "  -n, --num-samples N     要使用的样本数量，0表示使用全部 (默认: $NUM_SAMPLES)"
    echo "  -e, --epochs N          训练轮数 (默认: $EPOCHS)"
    echo "  -r, --lr RATE           学习率 (默认: $LR)"
    echo "  -t, --temperature T     温度参数 (默认: $TEMPERATURE)"
    echo "  -c, --contrastive W     对比损失权重 (默认: $CONTRASTIVE_WEIGHT)"
    echo ""
    echo "可视化选项:"
    echo "      --vis-samples N     要可视化的样本数量 (默认: $VIS_NUM_SAMPLES)"
    echo ""
    echo "通用选项:"
    echo "  -l, --latent-dim N      潜在空间维度 (默认: $LATENT_DIM)"
    echo "  -d, --hidden-dims DIMS  隐藏层维度，用空格分隔 (默认: $HIDDEN_DIMS)"
    echo "  -b, --batch-size N      批处理大小 (默认: $BATCH_SIZE)"
    echo "  -s, --seed SEED         随机种子 (默认: $SEED)"
    echo "  -g, --gpu ID            使用的GPU ID (默认: $GPU_ID)"
    echo "      --dual-vae          使用DualVAE而不是SharedVAE（默认使用SharedVAE）"
    echo "  -h, --help              显示此帮助信息并退出"
    echo ""
    echo "示例:"
    echo "  # 训练VAE并生成PCA可视化"
    echo "  $0 -o ./vae_experiment -l 16 -d \"64 32\""
    echo ""
    echo "  # 使用自定义输入特征"
    echo "  $0 -i /path/to/features.npy -o ./vae_model"
    echo ""
    echo "  # 仅执行可视化（使用已有模型）"
    echo "  $0 --start-step 2 --load-model ./vae_model/best_model.pt"
    echo ""
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        -i|--input)
            INPUT_FEATURES="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --start-step)
            START_STEP="$2"
            shift 2
            ;;
        --load-model)
            LOAD_MODEL="$2"
            shift 2
            ;;
        -n|--num-samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        -b|--batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        -e|--epochs)
            EPOCHS="$2"
            shift 2
            ;;
        -l|--latent-dim)
            LATENT_DIM="$2"
            shift 2
            ;;
        -d|--hidden-dims)
            HIDDEN_DIMS="$2"
            shift 2
            ;;
        -r|--lr)
            LR="$2"
            shift 2
            ;;
        -t|--temperature)
            TEMPERATURE="$2"
            shift 2
            ;;
        -c|--contrastive)
            CONTRASTIVE_WEIGHT="$2"
            shift 2
            ;;
        --vis-samples)
            VIS_NUM_SAMPLES="$2"
            shift 2
            ;;
        -s|--seed)
            SEED="$2"
            shift 2
            ;;
        -g|--gpu)
            GPU_ID="$2"
            shift 2
            ;;
        --dual-vae)
            USE_SHARED_VAE=false
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "错误: 未知选项 $1"
            show_help
            exit 1
            ;;
    esac
done

# 设置GPU
if [ -n "$GPU_ID" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    echo "使用GPU: $GPU_ID"
fi

# 创建主输出目录
mkdir -p "$OUTPUT_DIR"
echo "输出目录: $OUTPUT_DIR"
echo "输入特征文件: $INPUT_FEATURES"

# 构建隐藏层维度参数
HIDDEN_DIMS_PARAM=""
for dim in $HIDDEN_DIMS; do
    HIDDEN_DIMS_PARAM="$HIDDEN_DIMS_PARAM --hidden_dims $dim"
done

# 保存总体配置
echo "保存总体配置..."
CONFIG_FILE="$OUTPUT_DIR/visualization_config.txt"
cat > "$CONFIG_FILE" << EOF
VAE训练与PCA可视化配置
====================================
输入特征文件: $INPUT_FEATURES
输出目录: $OUTPUT_DIR
开始步骤: $START_STEP

**VAE训练参数**
加载模型: ${LOAD_MODEL:-"不加载已有模型"}
样本数量: ${NUM_SAMPLES:-"全部"}
训练轮数: $EPOCHS
学习率: $LR
温度参数: $TEMPERATURE
对比损失权重: $CONTRASTIVE_WEIGHT

**可视化参数**
可视化样本数量: $VIS_NUM_SAMPLES

**通用参数**
潜在空间维度: $LATENT_DIM
隐藏层维度: $HIDDEN_DIMS
批处理大小: $BATCH_SIZE
模型类型: $([ "$USE_SHARED_VAE" = true ] && echo "SharedVAE (共享编码器)" || echo "DualVAE (双编码器)")
随机种子: $SEED
GPU ID: $GPU_ID
EOF

echo "配置已保存到: $CONFIG_FILE"

# 设置模型输出目录
VAE_MODEL_DIR="$OUTPUT_DIR/vae_model"

# 处理样本选择
SELECTED_SAMPLES_FILE="$INPUT_FEATURES"
if [ "$NUM_SAMPLES" -gt 0 ]; then
    echo "选择 $NUM_SAMPLES 个样本..."
    SELECTED_SAMPLES_DIR="$OUTPUT_DIR/selected_samples"
    mkdir -p "$SELECTED_SAMPLES_DIR"
    SELECTED_SAMPLES_FILE="$SELECTED_SAMPLES_DIR/samples_${NUM_SAMPLES}.npy"
    
    python rm_eval/hh_rlhf/vae/select_samples.py \
        --input_file "$INPUT_FEATURES" \
        --output_file "$SELECTED_SAMPLES_FILE" \
        --num_samples "$NUM_SAMPLES" \
        --seeds "$SEED" \
        --layer_idx -1
    
    if [ $? -ne 0 ]; then
        echo "样本选择失败!"
        exit 1
    fi
    
    echo "已选择的样本保存在: $SELECTED_SAMPLES_FILE"
fi

# 步骤1: 训练VAE模型
if [ $START_STEP -le 1 ]; then
    echo "================================================"
    echo "步骤1: 训练VAE模型"
    echo "================================================"
    
    mkdir -p "$VAE_MODEL_DIR"
    
    # 构建VAE训练命令
    TRAIN_CMD="python rm_eval/hh_rlhf/vae/train_vae_dual.py"
    TRAIN_CMD="$TRAIN_CMD --output_dir \"$VAE_MODEL_DIR\""
    TRAIN_CMD="$TRAIN_CMD --train_features_path \"$SELECTED_SAMPLES_FILE\""
    TRAIN_CMD="$TRAIN_CMD --latent_dim $LATENT_DIM"
    TRAIN_CMD="$TRAIN_CMD $HIDDEN_DIMS_PARAM"
    TRAIN_CMD="$TRAIN_CMD --batch_size $BATCH_SIZE"
    TRAIN_CMD="$TRAIN_CMD --epochs $EPOCHS"
    TRAIN_CMD="$TRAIN_CMD --lr $LR"
    TRAIN_CMD="$TRAIN_CMD --temperature $TEMPERATURE"
    TRAIN_CMD="$TRAIN_CMD --contrastive_weight $CONTRASTIVE_WEIGHT"
    TRAIN_CMD="$TRAIN_CMD --seed $SEED"
    
    if [ "$USE_SHARED_VAE" = true ]; then
        TRAIN_CMD="$TRAIN_CMD --use_shared_vae"
    fi
    
    if [ -n "$LOAD_MODEL" ]; then
        TRAIN_CMD="$TRAIN_CMD --model_path \"$LOAD_MODEL\""
    fi
    
    # 输出将要执行的命令
    echo "执行VAE训练命令:"
    echo "$TRAIN_CMD"
    echo ""
    
    # 执行VAE训练
    echo "开始训练VAE模型..."
    eval "$TRAIN_CMD"
    
    if [ $? -ne 0 ]; then
        echo "VAE训练失败!"
        exit 1
    fi
    
    echo "VAE训练完成! 模型保存在: $VAE_MODEL_DIR"
    
    # 设置模型路径用于可视化
    MODEL_PATH="$VAE_MODEL_DIR/best_model.pt"
else
    echo "跳过训练VAE模型步骤"
    
    # 如果跳过训练步骤，使用指定的已有模型
    if [ -n "$LOAD_MODEL" ]; then
        MODEL_PATH="$LOAD_MODEL"
    else
        echo "错误: 跳过训练步骤时必须提供已有模型路径 (--load-model)"
        exit 1
    fi
fi

# 执行可视化
echo "================================================"
echo "步骤2: 生成VAE模型PCA可视化"
echo "================================================"

VISUALIZATION_DIR="$OUTPUT_DIR/visualization"
mkdir -p "$VISUALIZATION_DIR"

# 构建可视化命令
VIS_CMD="python rm_eval/hh_rlhf/vae/visualize_samples.py"
VIS_CMD="$VIS_CMD --model_path \"$MODEL_PATH\""
VIS_CMD="$VIS_CMD --input_features \"$SELECTED_SAMPLES_FILE\""
VIS_CMD="$VIS_CMD --output_dir \"$VISUALIZATION_DIR\""
VIS_CMD="$VIS_CMD --num_samples $VIS_NUM_SAMPLES"
VIS_CMD="$VIS_CMD --batch_size $BATCH_SIZE"
VIS_CMD="$VIS_CMD --latent_dim $LATENT_DIM"
VIS_CMD="$VIS_CMD $HIDDEN_DIMS_PARAM"
VIS_CMD="$VIS_CMD --seed $SEED"

if [ "$USE_SHARED_VAE" = true ]; then
    VIS_CMD="$VIS_CMD --use_shared_vae"
fi

echo "执行可视化命令:"
echo "$VIS_CMD"
echo ""

# 执行可视化
echo "开始生成VAE模型PCA可视化..."
eval "$VIS_CMD"

if [ $? -ne 0 ]; then
    echo "警告: 可视化生成失败。"
    exit 1
else
    echo "PCA可视化已保存到: $VISUALIZATION_DIR/latent_space_pca.png"
fi

echo "================================================"
echo "VAE训练与PCA可视化执行完毕!"
echo "总体配置: $CONFIG_FILE"

if [ $START_STEP -le 1 ]; then
    echo "VAE模型: $VAE_MODEL_DIR/best_model.pt"
fi

echo "PCA可视化结果: $VISUALIZATION_DIR/latent_space_pca.png"
echo "================================================" 