import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import argparse
import random
from train_vae_dual import SharedVAE

def generate_samples_from_distribution(model, num_samples, batch_size=128, device='cuda'):
    """Generate samples from the learned VAE distributions in latent space"""
    model.eval()
    samples_pos = []
    samples_neg = []
    
    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            curr_batch_size = min(batch_size, num_samples - i)
            
            # Sample from standard normal distribution in latent space
            z_pos = torch.randn(curr_batch_size, model.fc_mu_pos.out_features).to(device)
            z_neg = torch.randn(curr_batch_size, model.fc_mu_neg.out_features).to(device)
            
            # Decode samples
            pos_sample = model.decode(z_pos)
            neg_sample = model.decode(z_neg)
            
            samples_pos.append(pos_sample.cpu().numpy())
            samples_neg.append(neg_sample.cpu().numpy())
    
    return np.concatenate(samples_pos), np.concatenate(samples_neg)

def main():
    parser = argparse.ArgumentParser(description='Generate pairs by sampling from learned distributions')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained VAE model')
    parser.add_argument('--train_data', type=str, required=True, help='Path to original training data')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for generated pairs')
    parser.add_argument('--num_samples', type=int, default=10000, help='Number of samples to generate')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for generation')
    parser.add_argument('--latent_dim', type=int, default=32, help='Latent dimension of VAE')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[128], help='Hidden layer dimensions')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load original training data
    print("Loading training data...")
    train_data = np.load(args.train_data)
    input_dim = train_data.shape[-1]
    
    # Get original data
    original_pos = train_data[:, 0, -1, :]
    original_neg = train_data[:, 1, -1, :]
    
    # Initialize model
    print("Initializing model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SharedVAE(input_dim, args.latent_dim, args.hidden_dims).to(device)
    model.load_state_dict(torch.load(args.model_path))
    
    # Generate samples
    print("Generating samples from learned distributions...")
    generated_pos, generated_neg = generate_samples_from_distribution(
        model,
        args.num_samples,
        args.batch_size,
        device
    )
    
    print(f"Generated {len(generated_pos)} positive and {len(generated_neg)} negative samples")
    
    # Save original and generated data separately
    output_original = os.path.join(args.output_dir, "original_data.npz")
    np.savez(output_original, 
             original_positive=original_pos,
             original_negative=original_neg)
    
    output_generated = os.path.join(args.output_dir, "generated_data.npz")
    np.savez(output_generated,
             generated_positive=generated_pos,
             generated_negative=generated_neg)
    
    print(f"\nResults saved to:")
    print(f"Original data: {output_original}")
    print(f"Generated data: {output_generated}")
    print(f"\nData shapes:")
    print(f"Original positive: {original_pos.shape}")
    print(f"Original negative: {original_neg.shape}")
    print(f"Generated positive: {generated_pos.shape}")
    print(f"Generated negative: {generated_neg.shape}")

if __name__ == "__main__":
    main() 