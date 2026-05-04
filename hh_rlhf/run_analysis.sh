#!/bin/bash

# 设置基本路径
EMBEDDING_DIR="/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k"
PROMPT_EMB="${EMBEDDING_DIR}/train_prompt.npy"
PN_EMB="${EMBEDDING_DIR}/train.npy"
OUTPUT_BASE="${EMBEDDING_DIR}/analysis"

# 创建输出目录
mkdir -p "${OUTPUT_BASE}"

# 设置样本大小（设为0则使用全部样本）
SAMPLE_SIZE=0
TSNE_SAMPLES=1000

# 执行余弦相似度分析
echo "==============================================="
echo "开始余弦相似度分析..."
echo "==============================================="
python /u/l/e/leitiantao/public/npos/rm_eval/hh_rlhf/compare_embeddings.py \
  --prompt_embedding_path "${PROMPT_EMB}" \
  --pn_embedding_path "${PN_EMB}" \
  --output_dir "${OUTPUT_BASE}/cosine_similarity" \
  --sample_size "${SAMPLE_SIZE}"

# 执行向量投影分析
echo "==============================================="
echo "开始向量投影分析..."
echo "==============================================="
python /u/l/e/leitiantao/public/npos/rm_eval/hh_rlhf/vector_projection_analysis.py \
  --prompt_embedding_path "${PROMPT_EMB}" \
  --pn_embedding_path "${PN_EMB}" \
  --output_dir "${OUTPUT_BASE}/vector_projection" \
  --sample_size "${SAMPLE_SIZE}" \
  --tsne_samples "${TSNE_SAMPLES}"

echo "==============================================="
echo "分析完成！结果保存在 ${OUTPUT_BASE} 目录"
echo "===============================================" 