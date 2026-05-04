#!/bin/bash
# 多GPU并行处理脚本

# 默认参数
MODEL="Qwen/Qwen2.5-7B"
INPUT_FILE="/u/l/e/leitiantao/public/npos/dataset_process/ds_path/math_100k/test.jsonl"
OUTPUT_FILE="/nobackup2/taoleitian/rm/embeddings/base/qwen_base/test_2k_vllm.npy"
NUM_GPUS=4
MAX_SAMPLES=""  # 空字符串表示处理所有样本
BATCH_SIZE=9000
MAX_MODEL_LEN=8192

# 解析命令行参数
while [[ $# -gt 0 ]]; do
  case $1 in
    --model)
      MODEL="$2"
      shift 2
      ;;
    --input_file)
      INPUT_FILE="$2"
      shift 2
      ;;
    --output_file)
      OUTPUT_FILE="$2"
      shift 2
      ;;
    --num_gpus)
      NUM_GPUS="$2"
      shift 2
      ;;
    --max_samples)
      MAX_SAMPLES="--max_samples $2"
      shift 2
      ;;
    --batch_size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --max_model_len)
      MAX_MODEL_LEN="$2"
      shift 2
      ;;
    *)
      echo "未知参数: $1"
      exit 1
      ;;
  esac
done

echo "使用参数:"
echo "模型: $MODEL"
echo "输入文件: $INPUT_FILE"
echo "输出文件: $OUTPUT_FILE"
echo "GPU数量: $NUM_GPUS"
echo "批处理大小: $BATCH_SIZE"
echo "模型最大长度: $MAX_MODEL_LEN"
echo "最大样本数: $MAX_SAMPLES"

# 检查GPU是否可用
if [ -z "$(nvidia-smi 2>/dev/null)" ]; then
  echo "错误: 未检测到可用的NVIDIA GPU"
  exit 1
fi

# 获取可用的GPU数量
AVAILABLE_GPUS=$(nvidia-smi --list-gpus | wc -l)
if [ $NUM_GPUS -gt $AVAILABLE_GPUS ]; then
  echo "警告: 请求的GPU数量 ($NUM_GPUS) 超过了可用的GPU数量 ($AVAILABLE_GPUS)"
  echo "将使用所有可用的GPU: $AVAILABLE_GPUS"
  NUM_GPUS=$AVAILABLE_GPUS
fi

# 启动多个进程
echo "启动 $NUM_GPUS 个并行进程..."
for ((i=0; i<$NUM_GPUS; i++)); do
  echo "启动GPU $i 处理分片 $i..."
  CUDA_VISIBLE_DEVICES=$i python embedding_2k_vllm_multi_gpu.py \
    --gpu_id $i \
    --num_gpus $NUM_GPUS \
    --shard_id $i \
    --model "$MODEL" \
    --input_file "$INPUT_FILE" \
    --output_file "$OUTPUT_FILE" \
    --batch_size $BATCH_SIZE \
    --max_model_len $MAX_MODEL_LEN \
    $MAX_SAMPLES &
  
  # 记录进程ID
  PIDS[$i]=$!
  
  # 等待一小段时间，避免同时启动多个进程导致的资源竞争
  sleep 2
done

# 等待所有进程完成
echo "等待所有进程完成..."
for pid in ${PIDS[*]}; do
  wait $pid
  STATUS=$?
  if [ $STATUS -ne 0 ]; then
    echo "错误: 进程 $pid 异常退出，状态码: $STATUS"
    echo "请检查日志获取更多信息"
    exit 1
  fi
done

echo "所有分片处理完成!"

# 合并结果
echo "开始合并分片结果..."
python embedding_2k_vllm_multi_gpu.py --merge_only --num_gpus $NUM_GPUS --output_file "$OUTPUT_FILE"

echo "处理完成!" 