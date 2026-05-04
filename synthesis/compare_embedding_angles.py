import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse

def cosine_similarity(a, b):
    """
    Calculate the cosine similarity between two vectors
    
    Parameters:
        a: Vector a
        b: Vector b
        
    Returns:
        Cosine similarity value
    """
    # Ensure inputs are numpy arrays
    if isinstance(a, torch.Tensor):
        a = a.cpu().detach().numpy()
    if isinstance(b, torch.Tensor):
        b = b.cpu().detach().numpy()
        
    # Calculate cosine similarity
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    # Avoid division by zero
    if norm_a == 0 or norm_b == 0:
        return 0
    
    return dot_product / (norm_a * norm_b)

def angle_from_cosine(cosine_value):
    """
    Calculate angle (in radians) from cosine value
    
    Parameters:
        cosine_value: Cosine value
        
    Returns:
        Angle in radians
    """
    # Ensure cosine value is in [-1, 1] range
    cosine_value = np.clip(cosine_value, -1.0, 1.0)
    return np.arccos(cosine_value)

def compare_angles(prompts, positives, negatives, output_dir="angle_comparison_results"):
    """
    Compare the angles between positive-negative embeddings and positive-prompt embeddings
    
    Parameters:
        prompts: Prompt embeddings, shape [n_samples, dim]
        positives: Positive sample embeddings, shape [n_samples, dim]
        negatives: Negative sample embeddings, shape [n_samples, dim]
        output_dir: Output directory
        
    Returns:
        Dictionary with results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    n_samples = len(prompts)
    assert len(positives) == n_samples and len(negatives) == n_samples, "All inputs must have the same number of samples"
    
    # Calculate cosine similarity between each pair of vectors
    pos_neg_cosines = []
    pos_prompt_cosines = []
    neg_prompt_cosines = []
    
    print("Calculating cosine similarity between vectors...")
    for i in tqdm(range(n_samples)):
        pos = positives[i]
        neg = negatives[i]
        prompt = prompts[i]
        
        pos_neg_cosine = cosine_similarity(pos, neg)
        pos_prompt_cosine = cosine_similarity(pos, prompt)
        neg_prompt_cosine = cosine_similarity(neg, prompt)
        
        pos_neg_cosines.append(pos_neg_cosine)
        pos_prompt_cosines.append(pos_prompt_cosine)
        neg_prompt_cosines.append(neg_prompt_cosine)
    
    # Convert to numpy arrays
    pos_neg_cosines = np.array(pos_neg_cosines)
    pos_prompt_cosines = np.array(pos_prompt_cosines)
    neg_prompt_cosines = np.array(neg_prompt_cosines)
    
    # Calculate angles (in radians) from cosine values
    pos_neg_angles = angle_from_cosine(pos_neg_cosines)
    pos_prompt_angles = angle_from_cosine(pos_prompt_cosines)
    neg_prompt_angles = angle_from_cosine(neg_prompt_cosines)
    
    # Compare pos-neg angles and pos-prompt angles
    larger_count = np.sum(pos_neg_angles > pos_prompt_angles)
    equal_count = np.sum(pos_neg_angles == pos_prompt_angles)
    smaller_count = np.sum(pos_neg_angles < pos_prompt_angles)
    
    print(f"\nOut of {n_samples} samples:")
    print(f"positive-negative angle > positive-prompt angle: {larger_count} ({larger_count/n_samples:.2%})")
    print(f"positive-negative angle = positive-prompt angle: {equal_count} ({equal_count/n_samples:.2%})")
    print(f"positive-negative angle < positive-prompt angle: {smaller_count} ({smaller_count/n_samples:.2%})")
    
    # Calculate angle ratios
    angle_ratios = pos_neg_angles / (pos_prompt_angles + 1e-10)  # Avoid division by zero
    
    # Calculate statistics
    mean_ratio = np.mean(angle_ratios)
    median_ratio = np.median(angle_ratios)
    std_ratio = np.std(angle_ratios)
    
    print(f"\nAngle ratio (pos-neg angle / pos-prompt angle):")
    print(f"Mean ratio: {mean_ratio:.4f}")
    print(f"Median ratio: {median_ratio:.4f}")
    print(f"Standard deviation: {std_ratio:.4f}")
    
    # Calculate cosine similarity statistics
    mean_pos_neg_cosine = np.mean(pos_neg_cosines)
    mean_pos_prompt_cosine = np.mean(pos_prompt_cosines)
    mean_neg_prompt_cosine = np.mean(neg_prompt_cosines)
    
    print(f"\nAverage cosine similarity:")
    print(f"positive-negative: {mean_pos_neg_cosine:.4f}")
    print(f"positive-prompt: {mean_pos_prompt_cosine:.4f}")
    print(f"negative-prompt: {mean_neg_prompt_cosine:.4f}")
    
    # Plot angle distribution histograms
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.hist(pos_neg_angles, bins=30, alpha=0.7, label='pos-neg angles')
    plt.hist(pos_prompt_angles, bins=30, alpha=0.7, label='pos-prompt angles')
    plt.xlabel('Angle (radians)')
    plt.ylabel('Frequency')
    plt.title('Angle Distribution Comparison')
    plt.legend()
    
    plt.subplot(2, 2, 2)
    plt.hist(angle_ratios, bins=30, alpha=0.7)
    plt.axvline(x=1.0, color='r', linestyle='--', label='Ratio = 1.0')
    plt.xlabel('Angle Ratio (pos-neg / pos-prompt)')
    plt.ylabel('Frequency')
    plt.title('Angle Ratio Distribution')
    plt.legend()
    
    plt.subplot(2, 2, 3)
    plt.hist(pos_neg_cosines, bins=30, alpha=0.7, label='pos-neg cosine')
    plt.hist(pos_prompt_cosines, bins=30, alpha=0.7, label='pos-prompt cosine')
    plt.hist(neg_prompt_cosines, bins=30, alpha=0.7, label='neg-prompt cosine')
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Frequency')
    plt.title('Cosine Similarity Distribution')
    plt.legend()
    
    plt.subplot(2, 2, 4)
    plt.scatter(pos_prompt_cosines, pos_neg_cosines, alpha=0.3)
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel('positive-prompt Cosine Similarity')
    plt.ylabel('positive-negative Cosine Similarity')
    plt.title('Cosine Similarity Comparison')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/angle_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save results to text file
    with open(f'{output_dir}/angle_comparison_results.txt', 'w') as f:
        f.write("Embedding Angle Comparison Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total samples: {n_samples}\n\n")
        
        f.write("Angle Comparison:\n")
        f.write(f"positive-negative angle > positive-prompt angle: {larger_count} ({larger_count/n_samples:.2%})\n")
        f.write(f"positive-negative angle = positive-prompt angle: {equal_count} ({equal_count/n_samples:.2%})\n")
        f.write(f"positive-negative angle < positive-prompt angle: {smaller_count} ({smaller_count/n_samples:.2%})\n\n")
        
        f.write("Angle Ratio (pos-neg angle / pos-prompt angle):\n")
        f.write(f"Mean ratio: {mean_ratio:.4f}\n")
        f.write(f"Median ratio: {median_ratio:.4f}\n")
        f.write(f"Standard deviation: {std_ratio:.4f}\n\n")
        
        f.write("Average Cosine Similarity:\n")
        f.write(f"positive-negative: {mean_pos_neg_cosine:.4f}\n")
        f.write(f"positive-prompt: {mean_pos_prompt_cosine:.4f}\n")
        f.write(f"negative-prompt: {mean_neg_prompt_cosine:.4f}\n")
    
    # Return results dictionary
    results = {
        'pos_neg_cosines': pos_neg_cosines,
        'pos_prompt_cosines': pos_prompt_cosines,
        'neg_prompt_cosines': neg_prompt_cosines,
        'pos_neg_angles': pos_neg_angles,
        'pos_prompt_angles': pos_prompt_angles,
        'neg_prompt_angles': neg_prompt_angles,
        'angle_ratios': angle_ratios,
        'stats': {
            'larger_count': larger_count,
            'equal_count': equal_count,
            'smaller_count': smaller_count,
            'larger_percentage': larger_count/n_samples,
            'equal_percentage': equal_count/n_samples,
            'smaller_percentage': smaller_count/n_samples,
            'mean_ratio': mean_ratio,
            'median_ratio': median_ratio,
            'std_ratio': std_ratio,
            'mean_pos_neg_cosine': mean_pos_neg_cosine,
            'mean_pos_prompt_cosine': mean_pos_prompt_cosine,
            'mean_neg_prompt_cosine': mean_neg_prompt_cosine
        }
    }
    
    return results

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Compare angles between embedding vectors')
    parser.add_argument('--output_dir', type=str, default="angle_comparison_results", help='Output directory')
    args = parser.parse_args()
    
    # Load feature files
    print("Loading feature files...")
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train.npy")
    train_prompts = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train_prompt.npy")
    
    # Extract last layer features
    train_positive = train_features[:, 0, -1, :].astype(np.float32)
    train_negative = train_features[:, 1, -1, :].astype(np.float32)
    train_prompts = train_prompts[:, -1, :].astype(np.float32)  # Extract last layer prompt features
    
    print(f"Feature shapes: train_positive:{train_positive.shape}, train_negative:{train_negative.shape}, train_prompts:{train_prompts.shape}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Compare angles
    results = compare_angles(
        train_prompts,
        train_positive,
        train_negative,
        output_dir=args.output_dir
    )
    
    print(f"\nAll results have been saved to {args.output_dir}")

if __name__ == "__main__":
    main() 