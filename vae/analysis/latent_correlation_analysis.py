import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity

class SharedVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[256, 128], temperature=0.5):
        super(SharedVAE, self).__init__()
        
        # Shared encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Positive and negative latent spaces
        self.fc_mu_pos = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var_pos = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_mu_neg = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var_neg = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Shared decoder
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
        
        self.temperature = temperature
        
    def encode_pos(self, x):
        x = self.encoder(x)
        mu = self.fc_mu_pos(x)
        log_var = self.fc_var_pos(x)
        return mu, log_var
    
    def encode_neg(self, x):
        x = self.encoder(x)
        mu = self.fc_mu_neg(x)
        log_var = self.fc_var_neg(x)
        return mu, log_var
    
    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x_pos, x_neg):
        # Positive sample encoding
        mu_pos, log_var_pos = self.encode_pos(x_pos)
        z_pos = self.reparameterize(mu_pos, log_var_pos)
        recon_pos = self.decode(z_pos)
        
        # Negative sample encoding
        mu_neg, log_var_neg = self.encode_neg(x_neg)
        z_neg = self.reparameterize(mu_neg, log_var_neg)
        recon_neg = self.decode(z_neg)
        
        return (recon_pos, mu_pos, log_var_pos), (recon_neg, mu_neg, log_var_neg)
    
    def get_latent(self, x_pos, x_neg):
        mu_pos, _ = self.encode_pos(x_pos)
        mu_neg, _ = self.encode_neg(x_neg)
        return mu_pos, mu_neg

class EmbeddingDataset(Dataset):
    def __init__(self, positive_features, negative_features):
        self.positive_features = torch.FloatTensor(positive_features)
        self.negative_features = torch.FloatTensor(negative_features)
        
    def __len__(self):
        return len(self.positive_features)
    
    def __getitem__(self, idx):
        return self.positive_features[idx], self.negative_features[idx]

def vae_loss(recon_x, x, mu, log_var, kl_weight=1.0):
    # Reconstruction loss using cosine similarity
    x_norm = torch.nn.functional.normalize(x, p=2, dim=1)
    recon_norm = torch.nn.functional.normalize(recon_x, p=2, dim=1)
    cosine_sim = torch.sum(x_norm * recon_norm, dim=1)
    recon_loss = torch.mean(1 - cosine_sim)
    
    # KL divergence
    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    
    return recon_loss + kl_weight * kl_loss

def wasserstein_distance(mu1, log_var1, mu2, log_var2):
    """
    计算两个高斯分布之间的Wasserstein距离（2-Wasserstein）
    """
    sigma1 = torch.exp(0.5 * log_var1)  # 标准差
    sigma2 = torch.exp(0.5 * log_var2)
    
    # 计算Wasserstein距离的平方
    term1 = torch.sum((mu1 - mu2)**2, dim=1)  # 均值差的平方和
    term2 = torch.sum((sigma1 - sigma2)**2, dim=1)  # 标准差差的平方和
    w2 = term1 + term2  # W_2^2
    
    return torch.sqrt(w2 + 1e-6)  # 防止数值不稳定

def contrastive_loss(z_pos, z_neg, temperature=0.5):
    """
    计算基于Wasserstein距离的对比损失，使正样本和负样本在潜在空间中的分布差异更大
    """
    # 计算正样本和负样本的均值和方差
    mu_pos = torch.mean(z_pos, dim=0)
    log_var_pos = torch.log(torch.var(z_pos, dim=0, unbiased=False) + 1e-6)
    
    mu_neg = torch.mean(z_neg, dim=0)
    log_var_neg = torch.log(torch.var(z_neg, dim=0, unbiased=False) + 1e-6)
    
    # 扩展维度以匹配wasserstein_distance函数的输入要求
    mu_pos = mu_pos.unsqueeze(0)  # [1, latent_dim]
    log_var_pos = log_var_pos.unsqueeze(0)  # [1, latent_dim]
    mu_neg = mu_neg.unsqueeze(0)  # [1, latent_dim]
    log_var_neg = log_var_neg.unsqueeze(0)  # [1, latent_dim]
    
    # 计算Wasserstein距离
    wasserstein_dist = wasserstein_distance(mu_pos, log_var_pos, mu_neg, log_var_neg)
    
    # 使用温度参数缩放Wasserstein距离
    scaled_dist = wasserstein_dist / temperature
    
    # 最大化Wasserstein距离（通过最小化负距离）
    loss = -scaled_dist
    
    return loss

def train_vae(positive_features, negative_features, latent_dim=32, hidden_dims=[256, 128], 
              batch_size=128, epochs=50, lr=1e-4, kl_weight=1.0, temperature=0.5, contrastive_weight=0.1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create dataset and dataloader
    dataset = EmbeddingDataset(positive_features, negative_features)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    input_dim = positive_features.shape[-1]
    model = SharedVAE(input_dim, latent_dim, hidden_dims, temperature)
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Training loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_recon_loss = 0
        total_contrastive_loss = 0
        
        for pos_batch, neg_batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            (recon_pos, mu_pos, log_var_pos), (recon_neg, mu_neg, log_var_neg) = model(pos_batch, neg_batch)
            
            # Calculate reconstruction losses
            recon_loss_pos = vae_loss(recon_pos, pos_batch, mu_pos, log_var_pos, kl_weight)
            recon_loss_neg = vae_loss(recon_neg, neg_batch, mu_neg, log_var_neg, kl_weight)
            recon_loss = recon_loss_pos + recon_loss_neg
            
            # Calculate contrastive loss
            z_pos = model.reparameterize(mu_pos, log_var_pos)
            z_neg = model.reparameterize(mu_neg, log_var_neg)
            cont_loss = contrastive_loss(z_pos, z_neg, temperature)
            
            # Total loss
            loss = recon_loss + contrastive_weight * cont_loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_contrastive_loss += cont_loss.item()
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Total Loss: {total_loss/len(dataloader):.4f}")
        print(f"Reconstruction Loss: {total_recon_loss/len(dataloader):.4f}")
        print(f"Contrastive Loss: {total_contrastive_loss/len(dataloader):.4f}")
    
    return model

def analyze_latent_correlation(model, features, rewards):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    # Initialize lists to store correlations
    all_correlations = []
    
    # Process each sample
    for i in range(features.shape[0]):
        # Get all responses for this sample
        sample_features = features[i]  # (16, 1, 4096)
        sample_rewards = rewards[i]    # (16,)
        
        # Encode all responses to latent space
        with torch.no_grad():
            # Reshape features for encoding
            sample_features = sample_features.reshape(-1, 4096)  # (16, 4096)
            features_tensor = torch.FloatTensor(sample_features).to(device)
            
            # Encode features to latent space
            mu_pos, _ = model.encode_pos(features_tensor)
            mu_neg, _ = model.encode_neg(features_tensor)
            
            # Calculate cosine similarity between positive and negative encodings
            mu_pos_norm = torch.nn.functional.normalize(mu_pos, p=2, dim=1)
            mu_neg_norm = torch.nn.functional.normalize(mu_neg, p=2, dim=1)
            cosine_sim = torch.sum(mu_pos_norm * mu_neg_norm, dim=1)
            
            # Convert to numpy
            cosine_sim = cosine_sim.cpu().numpy()
            sample_rewards = sample_rewards.numpy()
        
        # Calculate reward gaps (difference from max reward)
        max_reward = np.max(sample_rewards)
        reward_gaps = max_reward - sample_rewards
        
        # Store results
        for j in range(len(cosine_sim)):
            all_correlations.append((cosine_sim[j], reward_gaps[j]))
    
    # Convert to numpy array for easier analysis
    correlations = np.array(all_correlations)
    
    # Calculate overall correlation
    overall_correlation, p_value = pearsonr(correlations[:, 0], correlations[:, 1])
    
    print(f"Overall correlation between latent space similarity and reward gap: {overall_correlation:.4f}")
    print(f"P-value: {p_value:.4f}")
    
    # Plot scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(correlations[:, 0], correlations[:, 1], alpha=0.5)
    plt.xlabel('Cosine Similarity in Latent Space')
    plt.ylabel('Reward Gap (Max - Current)')
    plt.title('Relationship between Latent Space Similarity and Reward Gap')
    
    # Add trend line
    z = np.polyfit(correlations[:, 0], correlations[:, 1], 1)
    p = np.poly1d(z)
    plt.plot(correlations[:, 0], p(correlations[:, 0]), "r--", alpha=0.5)
    
    plt.savefig('latent_correlation_scatter.png')
    plt.close()
    
    # Plot histogram of similarities
    plt.figure(figsize=(10, 6))
    plt.hist(correlations[:, 0], bins=50, alpha=0.7)
    plt.xlabel('Cosine Similarity in Latent Space')
    plt.ylabel('Count')
    plt.title('Distribution of Latent Space Similarities')
    plt.savefig('latent_similarity_distribution.png')
    plt.close()

def main():
    # Load training data
    train_data = np.load("/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/train_10k.npy")
    print(f"Training data shape: {train_data.shape}")
    
    # Extract positive and negative features for training
    positive_features = train_data[:, 0, 0, :]  # (10000, 4096)
    negative_features = train_data[:, 1, 0, :]  # (10000, 4096)
    
    # Train VAE
    print("Training VAE...")
    model = train_vae(positive_features, negative_features, 
                     temperature=0.5, contrastive_weight=0.1)
    
    # Load multi-response data for testing
    print("\nLoading multi-response data for testing...")
    test_features = np.load("/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/multi_response/multi_response_embeddings.npy")
    test_rewards = np.load("/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/multi_response/multi_response_rewards.npy")
    print(f"Test features shape: {test_features.shape}")
    print(f"Test rewards shape: {test_rewards.shape}")
    
    # Analyze correlations in latent space
    print("\nAnalyzing correlations in latent space...")
    analyze_latent_correlation(model, test_features, test_rewards)

if __name__ == "__main__":
    main() 