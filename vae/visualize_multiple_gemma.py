import os
import numpy as np
import matplotlib.pyplot as plt
import argparse
plt.rcParams['font.size'] = 16
def visualize_multiple_gemma_from_files(gemma_dirs, gemma_values, output_dir="./vis_results"):
    """
    Visualize multiple gemma values side by side using pre-generated latent space data
    
    Parameters:
        gemma_dirs: List of directories containing the latent space data
        gemma_values: List of gemma values corresponding to each directory
        output_dir: Output directory for results
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, len(gemma_dirs), figsize=(6*len(gemma_dirs), 6))
    if len(gemma_dirs) == 1:
        axes = [axes]
    
    for idx, (dir_path, gemma) in enumerate(zip(gemma_dirs, gemma_values)):
        # Load the pre-generated 2D latent space data
        pos_latent_2d = np.load(os.path.join(dir_path, 'positive_latent_2d.npy'))
        neg_latent_2d = np.load(os.path.join(dir_path, 'negative_latent_2d.npy'))
        
        # Plot on the corresponding subplot
        ax = axes[idx]
        ax.scatter(pos_latent_2d[:, 0], pos_latent_2d[:, 1], alpha=0.8, label='Positive', c='#e29c7a', s=80)
        ax.scatter(neg_latent_2d[:, 0], neg_latent_2d[:, 1], alpha=0.8, label='Negative', c='#7676a4', s=80)
        ax.set_title(f'$\gamma$ = {gemma}')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'multiple_gemma_comparison.pdf'), dpi=700)
    plt.close()
    
    print(f"\nVisualization results saved to: {os.path.join(output_dir, 'multiple_gemma_comparison.png')}")

def main():
    parser = argparse.ArgumentParser(description='Visualize multiple gemma values side by side using pre-generated data')
    parser.add_argument('--gemma_dirs', type=str, nargs='+', required=True, 
                       help='Directories containing the latent space data')
    parser.add_argument('--gemma_values', type=float, nargs='+', required=True,
                       help='Gemma values corresponding to each directory')
    parser.add_argument('--output_dir', type=str, default='./vis_results', 
                       help='Output directory for visualization results')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Visualize latent space
    print("\nStarting latent space visualization...")
    visualize_multiple_gemma_from_files(
        args.gemma_dirs,
        args.gemma_values,
        output_dir=args.output_dir
    )
    
    print(f"\nVisualization process completed.")

if __name__ == "__main__":
    main() 