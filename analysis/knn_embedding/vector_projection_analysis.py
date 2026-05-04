import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse

def vector_projection(vector, direction):
    """Calculate the projection of a vector onto a specified direction"""
    direction_normalized = direction / np.linalg.norm(direction)
    projection = np.dot(vector, direction_normalized) * direction_normalized
    return projection

def projection_scalar(vector, direction):
    """Calculate the scalar projection length of a vector onto a specified direction"""
    direction_normalized = direction / np.linalg.norm(direction)
    return np.dot(vector, direction_normalized)

def main():
    parser = argparse.ArgumentParser(description='Analyze prompt embedding positions using vector projection')
    parser.add_argument('--prompt_embedding_path', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train_prompt.npy',
                        help='Path to prompt embedding file')
    parser.add_argument('--pn_embedding_path', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train.npy',
                        help='Path to positive-negative embedding file')
    parser.add_argument('--output_dir', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/projection_analysis',
                        help='Directory to save output results')
    parser.add_argument('--sample_size', type=int, default=None, 
                        help='Number of samples to analyze, default is all')
    parser.add_argument('--tsne_samples', type=int, default=1000,
                        help='Number of samples for t-SNE visualization')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load embeddings
    print("Loading embeddings...")
    prompt_embs = np.load(args.prompt_embedding_path)
    pn_embs = np.load(args.pn_embedding_path)
    
    # Verify dimensions
    print(f"Prompt embedding shape: {prompt_embs.shape}")
    print(f"Positive-negative embedding shape: {pn_embs.shape}")
    
    # If sample size is specified, use only part of the samples
    if args.sample_size is not None and args.sample_size < prompt_embs.shape[0]:
        prompt_embs = prompt_embs[:args.sample_size]
        pn_embs = pn_embs[:args.sample_size]
        print(f"Using {args.sample_size} samples for analysis")
    else:
        print(f"Using all {prompt_embs.shape[0]} samples for analysis")
    
    # Analyze vector projections
    print("Analyzing vector projections...")
    
    # Store projection results
    proj_ratios = []  # Projection ratios
    prompt_projections = []  # Prompt projection lengths
    pos_projections = []  # Positive example projection lengths
    neg_projections = []  # Negative example projection lengths
    
    for i in tqdm(range(len(prompt_embs))):
        prompt_vec = prompt_embs[i, 0]  # Take first layer features
        pos_vec = pn_embs[i, 0, 0]      # Take positive example first layer features
        neg_vec = pn_embs[i, 1, 0]      # Take negative example first layer features
        
        # Calculate direction vector from positive to negative
        pos_neg_dir = neg_vec - pos_vec
        
        # Calculate prompt projection length
        prompt_proj = projection_scalar(prompt_vec - pos_vec, pos_neg_dir)
        pos_neg_dist = np.linalg.norm(pos_neg_dir)
        
        # Calculate projection ratio (0=coincides with positive, 1=coincides with negative)
        ratio = prompt_proj / pos_neg_dist if pos_neg_dist > 0 else 0.5
        
        proj_ratios.append(ratio)
        
        # Record projection lengths
        prompt_projections.append(projection_scalar(prompt_vec, pos_neg_dir))
        pos_projections.append(projection_scalar(pos_vec, pos_neg_dir))
        neg_projections.append(projection_scalar(neg_vec, pos_neg_dir))
    
    proj_ratios = np.array(proj_ratios)
    prompt_projections = np.array(prompt_projections)
    pos_projections = np.array(pos_projections)
    neg_projections = np.array(neg_projections)
    
    # Statistical analysis
    print("\nProjection Analysis Results:")
    print(f"Mean projection ratio: {np.mean(proj_ratios):.4f}")
    print(f"Standard deviation of projection ratio: {np.std(proj_ratios):.4f}")
    print(f"Median projection ratio: {np.median(proj_ratios):.4f}")
    
    # Calculate samples on each side
    num_positive_side = np.sum(proj_ratios < 0)
    num_between = np.sum((proj_ratios >= 0) & (proj_ratios <= 1))
    num_negative_side = np.sum(proj_ratios > 1)
    
    print(f"Samples outside positive side: {num_positive_side} ({num_positive_side/len(prompt_embs)*100:.2f}%)")
    print(f"Samples between positive and negative: {num_between} ({num_between/len(prompt_embs)*100:.2f}%)")
    print(f"Samples outside negative side: {num_negative_side} ({num_negative_side/len(prompt_embs)*100:.2f}%)")
    
    # Calculate samples closer to each side
    num_closer_to_pos = np.sum(proj_ratios < 0.5)
    num_closer_to_neg = np.sum(proj_ratios > 0.5)
    num_equidistant = np.sum(proj_ratios == 0.5)
    
    print(f"Samples closer to positive: {num_closer_to_pos} ({num_closer_to_pos/len(prompt_embs)*100:.2f}%)")
    print(f"Samples closer to negative: {num_closer_to_neg} ({num_closer_to_neg/len(prompt_embs)*100:.2f}%)")
    print(f"Equidistant samples: {num_equidistant} ({num_equidistant/len(prompt_embs)*100:.2f}%)")
    
    # Save results to text file
    with open(os.path.join(args.output_dir, 'projection_stats.txt'), 'w') as f:
        f.write("Projection Analysis Results:\n")
        f.write(f"Mean projection ratio: {np.mean(proj_ratios):.4f}\n")
        f.write(f"Standard deviation of projection ratio: {np.std(proj_ratios):.4f}\n")
        f.write(f"Median projection ratio: {np.median(proj_ratios):.4f}\n\n")
        
        f.write(f"Samples outside positive side: {num_positive_side} ({num_positive_side/len(prompt_embs)*100:.2f}%)\n")
        f.write(f"Samples between positive and negative: {num_between} ({num_between/len(prompt_embs)*100:.2f}%)\n")
        f.write(f"Samples outside negative side: {num_negative_side} ({num_negative_side/len(prompt_embs)*100:.2f}%)\n\n")
        
        f.write(f"Samples closer to positive: {num_closer_to_pos} ({num_closer_to_pos/len(prompt_embs)*100:.2f}%)\n")
        f.write(f"Samples closer to negative: {num_closer_to_neg} ({num_closer_to_neg/len(prompt_embs)*100:.2f}%)\n")
        f.write(f"Equidistant samples: {num_equidistant} ({num_equidistant/len(prompt_embs)*100:.2f}%)\n")
    
    # Plot projection ratio distribution histogram with improvements
    plt.figure(figsize=(15, 10))
    
    # Create main histogram
    plt.subplot(2, 1, 1)
    plt.hist(proj_ratios, bins=100, alpha=0.7, range=(-2, 2))  # Focus on central range
    plt.axvline(x=0, color='g', linestyle='--', label='Positive Side Boundary')
    plt.axvline(x=0.5, color='r', linestyle='--', label='Midpoint')
    plt.axvline(x=1, color='b', linestyle='--', label='Negative Side Boundary')
    plt.xlabel('Projection Ratio (0=coincides with positive, 1=coincides with negative)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Prompt Projection Ratios (Central Range)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Create zoomed histogram
    plt.subplot(2, 1, 2)
    counts, bins, _ = plt.hist(proj_ratios, bins=100, alpha=0.7, range=(-0.5, 1.5))
    plt.axvline(x=0, color='g', linestyle='--', label='Positive Side Boundary')
    plt.axvline(x=0.5, color='r', linestyle='--', label='Midpoint')
    plt.axvline(x=1, color='b', linestyle='--', label='Negative Side Boundary')
    plt.xlabel('Projection Ratio (0=coincides with positive, 1=coincides with negative)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Prompt Projection Ratios (Zoomed View)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Add statistical annotations
    stats_text = f'Mean: {np.mean(proj_ratios):.4f}\n'
    stats_text += f'Median: {np.median(proj_ratios):.4f}\n'
    stats_text += f'Std Dev: {np.std(proj_ratios):.4f}'
    plt.annotate(stats_text, xy=(0.95, 0.95), xycoords='axes fraction',
                bbox=dict(facecolor='white', alpha=0.8),
                ha='right', va='top')
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'projection_ratio_distribution.png'), dpi=300, bbox_inches='tight')
    
    # Add a new visualization: Box plot
    plt.figure(figsize=(10, 6))
    plt.boxplot(proj_ratios, vert=False, whis=1.5)
    plt.axvline(x=0, color='g', linestyle='--', label='Positive Side Boundary')
    plt.axvline(x=0.5, color='r', linestyle='--', label='Midpoint')
    plt.axvline(x=1, color='b', linestyle='--', label='Negative Side Boundary')
    plt.xlabel('Projection Ratio')
    plt.title('Box Plot of Projection Ratios')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.savefig(os.path.join(args.output_dir, 'projection_ratio_boxplot.png'), dpi=300, bbox_inches='tight')
    
    # Plot cumulative distribution function (CDF) of projection ratios
    plt.figure(figsize=(12, 8))
    sorted_ratios = np.sort(proj_ratios)
    cumulative = np.arange(1, len(sorted_ratios) + 1) / len(sorted_ratios)
    plt.plot(sorted_ratios, cumulative)
    plt.axvline(x=0, color='g', linestyle='--', label='Positive Side Boundary')
    plt.axvline(x=0.5, color='r', linestyle='--', label='Midpoint')
    plt.axvline(x=1, color='b', linestyle='--', label='Negative Side Boundary')
    plt.xlabel('Projection Ratio (0=coincides with positive, 1=coincides with negative)')
    plt.ylabel('Cumulative Probability')
    plt.title('Cumulative Distribution of Prompt Projection Ratios')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(args.output_dir, 'projection_ratio_cdf.png'), dpi=300)
    
    # Plot pie chart for general position distribution
    plt.figure(figsize=(10, 8))
    plt.pie(
        [num_positive_side, num_between, num_negative_side],
        labels=['Outside Positive', 'Between Positive and Negative', 'Outside Negative'],
        autopct='%1.1f%%',
        shadow=True,
        startangle=140
    )
    plt.axis('equal')
    plt.title('Distribution of Prompt Positions Relative to Positive and Negative Examples')
    plt.savefig(os.path.join(args.output_dir, 'position_distribution_general.png'), dpi=300)
    
    # Plot pie chart for distance relationship
    plt.figure(figsize=(10, 8))
    plt.pie(
        [num_closer_to_pos, num_closer_to_neg, num_equidistant],
        labels=['Closer to Positive', 'Closer to Negative', 'Equidistant'],
        autopct='%1.1f%%',
        shadow=True,
        startangle=140
    )
    plt.axis('equal')
    plt.title('Distance Relationship between Prompts and Positive/Negative Examples')
    plt.savefig(os.path.join(args.output_dir, 'position_distribution_distance.png'), dpi=300)
    
    # Try t-SNE visualization for a subset of samples
    if args.tsne_samples > 0 and args.tsne_samples <= len(prompt_embs):
        try:
            from sklearn.manifold import TSNE
            print(f"\nVisualizing first {args.tsne_samples} samples using t-SNE...")
            
            sample_indices = np.random.choice(len(prompt_embs), args.tsne_samples, replace=False)
            
            # Extract samples
            sample_prompts = prompt_embs[sample_indices, 0]
            sample_positives = pn_embs[sample_indices, 0, 0]
            sample_negatives = pn_embs[sample_indices, 1, 0]
            
            # Combine all vectors
            combined_vecs = np.vstack([sample_prompts, sample_positives, sample_negatives])
            
            # Apply t-SNE dimensionality reduction
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            embedded_vecs = tsne.fit_transform(combined_vecs)
            
            # Separate results
            embedded_prompts = embedded_vecs[:args.tsne_samples]
            embedded_positives = embedded_vecs[args.tsne_samples:2*args.tsne_samples]
            embedded_negatives = embedded_vecs[2*args.tsne_samples:]
            
            # Plot t-SNE visualization
            plt.figure(figsize=(10, 8))
            plt.scatter(embedded_prompts[:, 0], embedded_prompts[:, 1], alpha=0.7, label='Prompts', color='green')
            plt.scatter(embedded_positives[:, 0], embedded_positives[:, 1], alpha=0.7, label='Positive', color='blue')
            plt.scatter(embedded_negatives[:, 0], embedded_negatives[:, 1], alpha=0.7, label='Negative', color='red')
            
            # Connect points to form triangles
            for i in range(args.tsne_samples):
                plt.plot([embedded_prompts[i, 0], embedded_positives[i, 0]], 
                         [embedded_prompts[i, 1], embedded_positives[i, 1]], 
                         'b-', alpha=0.1)
                plt.plot([embedded_prompts[i, 0], embedded_negatives[i, 0]], 
                         [embedded_prompts[i, 1], embedded_negatives[i, 1]], 
                         'r-', alpha=0.1)
                plt.plot([embedded_positives[i, 0], embedded_negatives[i, 0]], 
                         [embedded_positives[i, 1], embedded_negatives[i, 1]], 
                         'k-', alpha=0.1)
            
            plt.title('t-SNE Visualization: Relationship between Prompts, Positive and Negative Examples')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.3)
            plt.savefig(os.path.join(args.output_dir, 'tsne_visualization.png'), dpi=300)
            
        except Exception as e:
            print(f"Error in t-SNE visualization: {e}")
    
    print(f"\nAnalysis results saved to {args.output_dir} directory")

if __name__ == "__main__":
    main() 