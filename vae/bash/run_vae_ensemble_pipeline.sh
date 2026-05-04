#!/bin/bash
export CUDA_VISIBLE_DEVICES=3
# VAE Ensemble Sample Synthesis and Reward Model Training Pipeline
# Author: Leitian Tao
# Date: 2024-03-21
START_STEP=1
cd /u/l/e/leitiantao/public/npos/

# Default parameters
BASE_DIR=""
OUTPUT_DIR="/nobackup2/taoleitian/rm/vae_results/hh_rlhf/llama_instruct_10k_ensemble"
INPUT_FILE="/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/train_1k.npy"
MULTI_RESPONSE_FEATURES_PATH="/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/multi_response/multi_response_embeddings.npy"
MULTI_RESPONSE_REWARDS_PATH="/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/multi_response/multi_response_rewards.npy"
NUM_SAMPLES=1000
VAE_SEEDS=(2 3 4)  # Different seeds for different VAEs
LATENT_DIM=16
HIDDEN_DIMS=(64)
BATCH_SIZE=128
EPOCHS=20
LR=1e-4
TEMPERATURE=1.0
CONTRASTIVE_WEIGHT=0.01
NOISE_STD=0.01
TRAIN_SIZE=1000.0
HIDDEN_DIM=512
DROPOUT=0.0
SEED=44
RUN_COMPARISON=true
GPU_ID=0  # Default GPU ID

# Parse command line arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --gpu)
      GPU_ID="$2"
      shift 2
      ;;
    --base_dir)
      BASE_DIR="$2"
      shift 2
      ;;
    --output_dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --input_file)
      INPUT_FILE="$2"
      shift 2
      ;;
    --multi_response_features_path)
      MULTI_RESPONSE_FEATURES_PATH="$2"
      shift 2
      ;;
    --multi_response_rewards_path)
      MULTI_RESPONSE_REWARDS_PATH="$2"
      shift 2
      ;;
    --num_samples)
      NUM_SAMPLES="$2"
      shift 2
      ;;
    --vae_seeds)
      shift
      VAE_SEEDS=()
      while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
        VAE_SEEDS+=("$1")
        shift
      done
      ;;
    --latent_dim)
      LATENT_DIM="$2"
      shift 2
      ;;
    --hidden_dims)
      shift
      HIDDEN_DIMS=()
      while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
        HIDDEN_DIMS+=("$1")
        shift
      done
      ;;
    --batch_size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --epochs)
      EPOCHS="$2"
      shift 2
      ;;
    --lr)
      LR="$2"
      shift 2
      ;;
    --temperature)
      TEMPERATURE="$2"
      shift 2
      ;;
    --contrastive_weight)
      CONTRASTIVE_WEIGHT="$2"
      shift 2
      ;;
    --noise_std)
      NOISE_STD="$2"
      shift 2
      ;;
    --train_size)
      TRAIN_SIZE="$2"
      shift 2
      ;;
    --hidden_dim)
      HIDDEN_DIM="$2"
      shift 2
      ;;
    --dropout)
      DROPOUT="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --run_comparison)
      RUN_COMPARISON="$2"
      shift 2
      ;;
    --start_step)
      START_STEP="$2"
      shift 2
      ;;
    *)
      echo "Unknown parameter: $1"
      exit 1
      ;;
  esac
done

# Create output directory
OUTPUT_PATH="$BASE_DIR/$OUTPUT_DIR"
mkdir -p "$OUTPUT_PATH"
echo "Output directory: $OUTPUT_PATH"

# Save configuration
echo "Saving configuration..."
cat > "$OUTPUT_PATH/pipeline_config.txt" << EOF
VAE Ensemble Sample Synthesis and Reward Model Training Pipeline Configuration
====================================================================
Base directory: $BASE_DIR
Output directory: $OUTPUT_DIR
Input file: $INPUT_FILE
Multi-response features path: $MULTI_RESPONSE_FEATURES_PATH
Multi-response rewards path: $MULTI_RESPONSE_REWARDS_PATH
Number of samples: $NUM_SAMPLES
VAE seeds: ${VAE_SEEDS[@]}
VAE latent dimension: $LATENT_DIM
VAE hidden dimensions: ${HIDDEN_DIMS[@]}
Batch size: $BATCH_SIZE
Epochs: $EPOCHS
Learning rate: $LR
Temperature: $TEMPERATURE
Contrastive weight: $CONTRASTIVE_WEIGHT
Noise standard deviation: $NOISE_STD
Training sample size (k): $TRAIN_SIZE
Reward model hidden dimension: $HIDDEN_DIM
Dropout rate: $DROPOUT
Random seed: $SEED
Run comparison: $RUN_COMPARISON
EOF

# Set Python path
export PYTHONPATH="$BASE_DIR:$PYTHONPATH"

# Step 1: Sample Selection
SELECTED_SAMPLES_FILE="$OUTPUT_PATH/seeds_samples/${NUM_SAMPLES//1000}k_${VAE_SEEDS[0]}.npy"
mkdir -p "$(dirname "$SELECTED_SAMPLES_FILE")"

if [ $START_STEP -le 1 ]; then
  echo "Step 1: Selecting samples..."

  python rm_eval/hh_rlhf/vae/select_samples.py \
    --input_file "$INPUT_FILE" \
    --output_file "$SELECTED_SAMPLES_FILE" \
    --num_samples "$NUM_SAMPLES" \
    --seeds "${VAE_SEEDS[0]}" \
    --layer_idx -1

  if [ $? -ne 0 ]; then
    echo "Sample selection failed!"
    exit 1
  fi
else
  echo "Skipping Step 1: Sample selection"
  SELECTED_SAMPLES_FILE="$OUTPUT_PATH/seeds_samples/${NUM_SAMPLES//1000}k_${VAE_SEEDS[0]}.npy"
fi

# Step 2: Train Multiple VAEs with Different Seeds
HIDDEN_DIMS_PARAM=""
for dim in "${HIDDEN_DIMS[@]}"; do
  HIDDEN_DIMS_PARAM="$HIDDEN_DIMS_PARAM --hidden_dims $dim"
done

if [ $START_STEP -le 2 ]; then
  echo "Step 2: Training VAE models with different seeds..."
  
  for vae_seed in "${VAE_SEEDS[@]}"; do
    echo "Training VAE with seed: $vae_seed"
    VAE_OUTPUT_DIR="$OUTPUT_PATH/vae_model_seed_${vae_seed}"
    mkdir -p "$VAE_OUTPUT_DIR"

    python rm_eval/hh_rlhf/vae/train_vae_dual.py \
      --output_dir "$VAE_OUTPUT_DIR" \
      --train_features_path "$SELECTED_SAMPLES_FILE" \
      --use_shared_vae \
      --latent_dim "$LATENT_DIM" \
      $HIDDEN_DIMS_PARAM \
      --batch_size "$BATCH_SIZE" \
      --epochs 10 \
      --lr "$LR" \
      --temperature "$TEMPERATURE" \
      --contrastive_weight "$CONTRASTIVE_WEIGHT" \
      --seed "$vae_seed"

    if [ $? -ne 0 ]; then
      echo "VAE training failed for seed $vae_seed!"
      exit 1
    fi
  done
else
  echo "Skipping Step 2: Training VAE models"
fi

# Step 3: Generate Samples from Each VAE
if [ $START_STEP -le 3 ]; then
  echo "Step 3: Generating samples from each VAE..."
  
  GENERATED_PAIRS_DIR="$OUTPUT_PATH/generated_pairs"
  mkdir -p "$GENERATED_PAIRS_DIR"
  
  # Initialize arrays to store generated samples
  POSITIVE_SAMPLES=()
  NEGATIVE_SAMPLES=()
  
  for vae_seed in "${VAE_SEEDS[@]}"; do
    echo "Generating samples from VAE with seed: $vae_seed"
    VAE_OUTPUT_DIR="$OUTPUT_PATH/vae_model_seed_${vae_seed}"
    
    # Generate positive sample
    python rm_eval/hh_rlhf/vae/generate_noisy_pairs.py \
      --model_path "$VAE_OUTPUT_DIR/best_model.pt" \
      --input_features "$SELECTED_SAMPLES_FILE" \
      --output_dir "$GENERATED_PAIRS_DIR" \
      --noise_std "$NOISE_STD" \
      --num_variants 1 \
      --use_shared_vae \
      --evaluate_vae \
      --n_noise 1 \
      --latent_dim "$LATENT_DIM" \
      $HIDDEN_DIMS_PARAM \
      --include_original_samples false \
      --output_prefix "positive_${vae_seed}"
    
    # Generate negative sample
    python rm_eval/hh_rlhf/vae/generate_noisy_pairs.py \
      --model_path "$VAE_OUTPUT_DIR/best_model.pt" \
      --input_features "$SELECTED_SAMPLES_FILE" \
      --output_dir "$GENERATED_PAIRS_DIR" \
      --noise_std "$NOISE_STD" \
      --num_variants 1 \
      --use_shared_vae \
      --evaluate_vae \
      --n_noise 1 \
      --latent_dim "$LATENT_DIM" \
      $HIDDEN_DIMS_PARAM \
      --include_original_samples false \
      --output_prefix "negative_${vae_seed}"
    
    if [ $? -ne 0 ]; then
      echo "Sample generation failed for VAE with seed $vae_seed!"
      exit 1
    fi
    
    # Store the paths of generated samples
    POSITIVE_SAMPLES+=("$GENERATED_PAIRS_DIR/positive_${vae_seed}_generated_noisy_pairs.npy")
    NEGATIVE_SAMPLES+=("$GENERATED_PAIRS_DIR/negative_${vae_seed}_generated_noisy_pairs.npy")
  done
  
  # Combine all generated samples into pairs
  python rm_eval/hh_rlhf/vae/combine_ensemble_samples.py \
    --original_samples "$SELECTED_SAMPLES_FILE" \
    --positive_samples "${POSITIVE_SAMPLES[@]}" \
    --negative_samples "${NEGATIVE_SAMPLES[@]}" \
    --output_file "$GENERATED_PAIRS_DIR/ensemble_generated_pairs.npy"
    
  if [ $? -ne 0 ]; then
    echo "Failed to combine ensemble samples!"
    exit 1
  fi
else
  echo "Skipping Step 3: Generating samples from VAEs"
  GENERATED_PAIRS_DIR="$OUTPUT_PATH/generated_pairs"
fi

# Step 4: Train Bradley-Terry Reward Model
if [ $START_STEP -le 4 ]; then
  echo "Step 4: Training Bradley-Terry reward model..."
  REWARD_MODEL_DIR="$OUTPUT_PATH/reward_model"
  mkdir -p "$REWARD_MODEL_DIR"

  python rm_eval/hh_rlhf/vae/train_bt_vae.py \
    --train_size "$TRAIN_SIZE" \
    --batch_size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --hidden_dim "$HIDDEN_DIM" \
    --dropout "$DROPOUT" \
    --seed "$SEED" \
    --train_data_path "$GENERATED_PAIRS_DIR/ensemble_generated_pairs.npy" \
    --save_path "$REWARD_MODEL_DIR" \
    --vae_reconstructed_path None \
    --multi_response_features_path "$MULTI_RESPONSE_FEATURES_PATH" \
    --multi_response_rewards_path "$MULTI_RESPONSE_REWARDS_PATH"

  if [ $? -ne 0 ]; then
    echo "Reward model training failed!"
    exit 1
  fi
else
  echo "Skipping Step 4: Training Bradley-Terry reward model"
  REWARD_MODEL_DIR="$OUTPUT_PATH/reward_model"
fi

# Save experiment completion time
echo "Experiment completed at: $(date)" > "$OUTPUT_PATH/experiment_completed.txt"

echo "================================================"
echo "VAE ensemble sample synthesis and reward model training pipeline completed!"
echo "Results saved in: $OUTPUT_PATH"
echo "================================================" 