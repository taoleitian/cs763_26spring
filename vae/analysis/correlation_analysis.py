import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity

# Load the data
features = np.load("/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/multi_response/multi_response_embeddings.npy")
rewards = np.load("/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/multi_response/multi_response_rewards.npy")

# Print array shapes for debugging
print(f"Features shape: {features.shape}")
print(f"Rewards shape: {rewards.shape}")

# Initialize lists to store correlations for each sample
all_correlations = []
all_p_values = []

# Process each sample separately
for i in range(features.shape[0]):
    # Get features and rewards for current sample
    sample_features = features[i].reshape(16, 4096)  # (16, 4096)
    sample_rewards = rewards[i]  # (16,)
    
    # Find the best feature in this sample
    best_idx = np.argmax(sample_rewards)
    best_feature = sample_features[best_idx]
    best_reward = sample_rewards[best_idx]
    
    # Calculate cosine similarities with the best feature
    best_feature_2d = best_feature.reshape(1, -1)
    cosine_sims = cosine_similarity(best_feature_2d, sample_features)[0]
    
    # Calculate score gaps
    score_gaps = best_reward - sample_rewards
    
    # Calculate correlation for this sample
    correlation, p_value = pearsonr(cosine_sims, score_gaps)
    all_correlations.append(correlation)
    all_p_values.append(p_value)

# Calculate average correlation and p-value
avg_correlation = np.mean(all_correlations)
avg_p_value = np.mean(all_p_values)

print(f"Average correlation across samples: {avg_correlation:.4f}")
print(f"Average p-value across samples: {avg_p_value:.4f}")

# Plot histogram of correlations
import matplotlib.pyplot as plt
plt.hist(all_correlations, bins=50, alpha=0.7)
plt.xlabel('Correlation between Cosine Similarity and Score Gap')
plt.ylabel('Number of Samples')
plt.title('Distribution of Correlations across Samples')
plt.savefig('correlation_distribution.png')
plt.close() 