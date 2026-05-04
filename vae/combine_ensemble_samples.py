import argparse
import numpy as np
import os

def combine_samples(original_samples, positive_samples, negative_samples, output_file):
    """
    Combine original samples and VAE-generated samples into pairs.
    
    Args:
        original_samples (str): Path to original sample file
        positive_samples (list): List of paths to positive sample files
        negative_samples (list): List of paths to negative sample files
        output_file (str): Path to save the combined pairs
    """
    # Load original samples
    original_data = np.load(original_samples)
    print(f"Loaded {len(original_data)} original samples")
    
    # Load all generated samples
    all_positive_samples = []
    all_negative_samples = []
    
    for pos_file, neg_file in zip(positive_samples, negative_samples):
        pos_samples = np.load(pos_file)
        neg_samples = np.load(neg_file)
        
        all_positive_samples.append(pos_samples)
        all_negative_samples.append(neg_samples)
    
    # Stack all generated samples
    all_positive_samples = np.vstack(all_positive_samples)
    all_negative_samples = np.vstack(all_negative_samples)
    
    # Combine original samples with generated samples
    combined_positive = np.vstack([original_data, all_positive_samples])
    combined_negative = np.vstack([original_data, all_negative_samples])
    
    # Create pairs
    pairs = np.stack([combined_positive, combined_negative], axis=1)
    
    # Save the combined pairs
    np.save(output_file, pairs)
    print(f"Combined {len(original_data)} original samples and {len(positive_samples)} VAE samples into {pairs.shape[0]} pairs")
    print(f"Saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Combine original samples and VAE-generated samples into pairs')
    parser.add_argument('--original_samples', required=True,
                      help='Path to original sample file')
    parser.add_argument('--positive_samples', nargs='+', required=True,
                      help='List of paths to positive sample files')
    parser.add_argument('--negative_samples', nargs='+', required=True,
                      help='List of paths to negative sample files')
    parser.add_argument('--output_file', required=True,
                      help='Path to save the combined pairs')
    
    args = parser.parse_args()
    
    # Verify that we have the same number of positive and negative samples
    if len(args.positive_samples) != len(args.negative_samples):
        raise ValueError("Number of positive and negative sample files must be equal")
    
    # Verify that all files exist
    if not os.path.exists(args.original_samples):
        raise FileNotFoundError(f"Original samples file not found: {args.original_samples}")
    
    for file in args.positive_samples + args.negative_samples:
        if not os.path.exists(file):
            raise FileNotFoundError(f"File not found: {file}")
    
    combine_samples(args.original_samples, args.positive_samples, args.negative_samples, args.output_file)

if __name__ == '__main__':
    main() 