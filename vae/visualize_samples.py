import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import argparse
import random
from tqdm import tqdm

# Import model class definitions from generate_noisy_pairs.py
from generate_noisy_pairs import VAE, SharedVAE, DualVAE, EmbeddingDataset

def set_seed(seed):
    """Set random seed to ensure reproducibility of results"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)

def visualize_latent_pca(model, positive_features, negative_features, 
                        num_samples=1000, batch_size=128, use_shared_vae=False,
                        output_dir="./vis_results"):
    """
    Visualize samples in latent space after dimensionality reduction using PCA
    
    Parameters:
        model: Trained VAE model (DualVAE or SharedVAE)
        positive_features: Original positive sample features
        negative_features: Original negative sample features
        num_samples: Number of samples to visualize
        batch_size: Batch size for processing
        use_shared_vae: Whether to use SharedVAE model
        output_dir: Output directory for results
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    device = next(model.parameters()).device
    model.eval()
    
    # Randomly select specified number of samples
    total_samples = len(positive_features)
    if num_samples > total_samples:
        num_samples = total_samples
        print(f"Warning: Specified number of samples exceeds total samples, using all {num_samples} samples.")
    
    indices = np.random.choice(total_samples, num_samples, replace=False)
    pos_selected = positive_features[indices]
    neg_selected = negative_features[indices]
    
    # Create dataset and dataloader
    dataset = EmbeddingDataset(pos_selected, neg_selected)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    # Collect latent representations of samples
    all_pos_latent = []
    all_neg_latent = []
    
    with torch.no_grad():
        for pos_batch, neg_batch in tqdm(dataloader, desc="Collecting latent representations"):
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            if use_shared_vae:
                # Get latent representations from SharedVAE
                mu_pos, log_var_pos = model.encode_pos(pos_batch)
                mu_neg, log_var_neg = model.encode_neg(neg_batch)
                z_pos = model.reparameterize(mu_pos, log_var_pos)
                z_neg = model.reparameterize(mu_neg, log_var_neg)
            else:
                # Get latent representations from DualVAE
                mu_pos, log_var_pos = model.positive_vae.encode(pos_batch)
                mu_neg, log_var_neg = model.negative_vae.encode(neg_batch)
                z_pos = model.positive_vae.reparameterize(mu_pos, log_var_pos)
                z_neg = model.negative_vae.reparameterize(mu_neg, log_var_neg)
            
            all_pos_latent.append(z_pos.cpu().numpy())
            all_neg_latent.append(z_neg.cpu().numpy())
    
    # Combine results from all batches
    all_pos_latent = np.concatenate(all_pos_latent, axis=0)
    all_neg_latent = np.concatenate(all_neg_latent, axis=0)
    
    print(f"Positive samples latent shape: {all_pos_latent.shape}")
    print(f"Negative samples latent shape: {all_neg_latent.shape}")
    
    # Visualize latent space
    plt.figure(figsize=(10, 8))
    if all_pos_latent.shape[1] > 2:
        print("\nUsing PCA to reduce latent space to 2D for visualization...")
        
        # Apply PCA dimensionality reduction
        pca = PCA(n_components=2)
        pos_latent_2d = pca.fit_transform(all_pos_latent)
        neg_latent_2d = pca.transform(all_neg_latent)
        
        # Output PCA explained variance ratio
        explained_variance_ratio = pca.explained_variance_ratio_
        print(f"PCA first two principal components explained variance: {explained_variance_ratio[0]:.4f}, {explained_variance_ratio[1]:.4f}")
        print(f"Cumulative explained variance: {sum(explained_variance_ratio):.4f}")
    else:
        pos_latent_2d = all_pos_latent
        neg_latent_2d = all_neg_latent
    
    # Plot positive and negative samples in latent space
    plt.scatter(pos_latent_2d[:, 0], pos_latent_2d[:, 1], alpha=0.8, label='Positive samples', c='#e29c7a', s=80)
    plt.scatter(neg_latent_2d[:, 0], neg_latent_2d[:, 1], alpha=0.8, label='Negative samples', c='#7676a4', s=80)
    plt.title('Distribution of Positive and Negative Samples in VAE Latent Space (PCA)')
    
    # 隐去横轴和纵轴的坐标标签
    plt.xticks([])
    plt.yticks([])
    
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'latent_space_pca.png'), dpi=300)
    plt.close()
    
    print(f"\nVisualization results saved to: {os.path.join(output_dir, 'latent_space_pca.png')}")
    
    # Save latent representations to NPY files
    np.save(os.path.join(output_dir, 'positive_latent.npy'), all_pos_latent)
    np.save(os.path.join(output_dir, 'negative_latent.npy'), all_neg_latent)
    np.save(os.path.join(output_dir, 'positive_latent_2d.npy'), pos_latent_2d)
    np.save(os.path.join(output_dir, 'negative_latent_2d.npy'), neg_latent_2d)
    print(f"Latent representations saved to NPY files in: {output_dir}")
    
    return {
        'pos_latent': all_pos_latent,
        'neg_latent': all_neg_latent,
        'pos_latent_2d': pos_latent_2d,
        'neg_latent_2d': neg_latent_2d
    }

def main():
    parser = argparse.ArgumentParser(description='Visualize samples in latent space using PCA')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained VAE model')
    parser.add_argument('--input_features', type=str, required=True, help='Path to input features file')
    parser.add_argument('--output_dir', type=str, default='./vis_results', help='Output directory for visualization results')
    parser.add_argument('--num_samples', type=int, default=1000, help='Number of samples to visualize')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--latent_dim', type=int, default=32, help='Latent dimension of VAE')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[128], help='Hidden layer dimensions')
    parser.add_argument('--use_shared_vae', action='store_true', help='Use SharedVAE model instead of DualVAE')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load features file
    print("Loading features file...")
    features = np.load(args.input_features)
    positive_features = features[:, 0, -1, :].astype(np.float32)
    negative_features = features[:, 1, -1, :].astype(np.float32)
    
    print(f"Input positive samples shape: {positive_features.shape}")
    print(f"Input negative samples shape: {negative_features.shape}")
    
    # Load model
    print("\nLoading VAE model...")
    input_dim = positive_features.shape[1]
    
    if args.use_shared_vae:
        print("Using SharedVAE model")
        model = SharedVAE(input_dim, args.latent_dim, args.hidden_dims)
    else:
        print("Using DualVAE model")
        model = DualVAE(input_dim, args.latent_dim, args.hidden_dims)
    
    model.load_state_dict(torch.load(args.model_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Visualize latent space
    print("\nStarting latent space visualization...")
    visualize_latent_pca(
        model,
        positive_features,
        negative_features,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        use_shared_vae=args.use_shared_vae,
        output_dir=args.output_dir
    )
    
    print(f"\nVisualization process completed.")

if __name__ == "__main__":
    main() 