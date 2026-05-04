import subprocess
import json
import numpy as np
import argparse
import os
os.environ['CUDA_VISIBLE_DEVICES'] = "3"
import sys
import matplotlib.pyplot as plt
from collections import defaultdict

def parse_json_output(output_str):
    """Parses the JSON block from the script's stdout."""
    try:
        start_marker = "---JSON_RESULTS_START---"
        end_marker = "---JSON_RESULTS_END---"
        start_index = output_str.find(start_marker)
        end_index = output_str.find(end_marker)

        if start_index != -1 and end_index != -1:
            json_str = output_str[start_index + len(start_marker):end_index].strip()
            return json.loads(json_str)
        else:
            print("Warning: JSON delimiters not found in output. Attempting fallback.")
            # Fallback: try parsing the last line if it looks like JSON
            lines = output_str.strip().splitlines()
            if lines:
                last_line = lines[-1].strip()
                if last_line.startswith('{') and last_line.endswith('}'):
                    try:
                        return json.loads(last_line)
                    except json.JSONDecodeError:
                        pass # Ignore if last line isn't valid JSON
            print("Error: Could not find or parse JSON output.")
            return None
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        print("Raw output snippet (last 500 chars):")
        print(output_str[-500:])
        return None
    except Exception as e:
        print(f"An unexpected error occurred during parsing: {e}")
        print("Raw output snippet (last 500 chars):")
        print(output_str[-500:])
        return None


def run_training_script(base_command, seed, train_size_k, script_dir):
    """Runs the training script for a specific seed and train size."""
    command = base_command + ['--seed', str(seed), '--train_size', str(train_size_k)]
    print(f"Executing: {' '.join(command)}")
    try:
        process = subprocess.run(command, capture_output=True, text=True, check=True, cwd=script_dir)
        # Optional: Print stdout/stderr for debugging
        # print("Script Output (stdout):")
        # print(process.stdout)
        # if process.stderr:
        #      print("\nScript Output (stderr):")
        #      print(process.stderr)
        return parse_json_output(process.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error running script for seed {seed}, train_size {train_size_k}:")
        print(f"Command: {' '.join(e.cmd)}")
        print(f"Return code: {e.returncode}")
        print("stdout:")
        print(e.stdout[-1000:]) # Print last 1000 chars of stdout
        print("stderr:")
        print(e.stderr)
        return None
    except Exception as e:
         print(f"An unexpected error occurred while running seed {seed}, train_size {train_size_k}: {e}")
         return None


def fit_C_linear_regression(x_values, y_values):
    """
    Performs linear regression y = C * x (forcing through origin).
    Returns the fitted C.
    """
    x = np.array(x_values).reshape(-1, 1) # Make it a column vector
    y = np.array(y_values)

    # Use least squares to solve x * C = y
    # lstsq returns: solution, residuals, rank, singular values
    C, residuals, rank, s = np.linalg.lstsq(x, y, rcond=None)

    if rank == 1:
        return C[0] # C is returned as a single-element array
    else:
        print("Warning: Linear regression failed (rank < 1).")
        return None


def main():
    parser = argparse.ArgumentParser(description='Fit generalization bound constant C by running training script with varying N.')
    parser.add_argument('--train_sizes', required=True, type=str,
                        help='Comma-separated list of training sizes (in k) to test (e.g., "1,5,10,20,50").')
    parser.add_argument('--num_runs_per_size', type=int, default=3,
                        help='Number of runs (with different seeds) per training size for averaging.')
    parser.add_argument('--start_seed', type=int, default=1,
                        help='Starting seed value, incremented for each run within a size.')
    parser.add_argument('--train_script', type=str, default='/u/l/e/leitiantao/public/npos/rm_eval/hh_rlhf/train_bt_C_value.py',
                        help='Path to the training script.')
    # Add pass-through arguments for the training script
    parser.add_argument('--batch_size', type=int, help='Specify batch_size for training.')
    parser.add_argument('--epochs', type=int, help='Specify epochs for training.')
    parser.add_argument('--lr', type=float, help='Specify learning rate for training.')
    parser.add_argument('--hidden_dim', type=int, help='Specify hidden_dim for training.')
    parser.add_argument('--dropout', type=float, help='Specify dropout for training.')
    parser.add_argument('--delta', type=float, default=0.05,
                        help='Confidence parameter delta for C calculation.')
    parser.add_argument('--output_plot', type=str, default='generalization_bound_fit_varying_N.png',
                        help='Filename for the output plot.')
    parser.add_argument('--output_results', type=str, default='fitting_C_results.json',
                        help='Filename for saving the collected data and fitted C.')


    args = parser.parse_args()

    if not os.path.exists(args.train_script):
        print(f"Error: Training script not found at {args.train_script}")
        sys.exit(1)

    script_dir = os.path.dirname(os.path.abspath(args.train_script))
    train_sizes_k = [float(s.strip()) for s in args.train_sizes.split(',') if s.strip()]
    if not train_sizes_k:
        print("Error: No valid training sizes provided in --train_sizes.")
        sys.exit(1)

    print(f"Attempting to fit C using training sizes (k): {train_sizes_k}")
    print(f"Runs per size: {args.num_runs_per_size}, Starting seed: {args.start_seed}\n")

    # Base command for the training script
    base_command = ['python', args.train_script]
    if args.batch_size is not None: base_command.extend(['--batch_size', str(args.batch_size)])
    if args.epochs is not None: base_command.extend(['--epochs', str(args.epochs)])
    if args.lr is not None: base_command.extend(['--lr', str(args.lr)])
    if args.hidden_dim is not None: base_command.extend(['--hidden_dim', str(args.hidden_dim)])
    if args.dropout is not None: base_command.extend(['--dropout', str(args.dropout)])

    aggregated_results = []
    d_features_consistent = None # To store the feature dimension (should be same across runs)

    for i, train_size_k in enumerate(train_sizes_k):
        print(f"\n--- Processing Train Size: {train_size_k}k ({i+1}/{len(train_sizes_k)}) ---")
        run_losses = []
        run_N_values = []
        run_d_values = []

        for run_idx in range(args.num_runs_per_size):
            current_seed = args.start_seed + run_idx
            print(f"-- Run {run_idx+1}/{args.num_runs_per_size} (Seed: {current_seed}) --")
            results = run_training_script(base_command, current_seed, train_size_k, script_dir)

            if results:
                loss = results.get('best_val_loss')
                N = results.get('N_train_pairs')
                d = results.get('d_features')

                if loss is not None and N is not None and d is not None and N > 0:
                    run_losses.append(loss)
                    run_N_values.append(N)
                    run_d_values.append(d)
                    print(f"  Success: Loss={loss:.4f}, N={N}, d={d}")
                    # Check for consistency in d_features
                    if d_features_consistent is None:
                        d_features_consistent = d
                    elif d_features_consistent != d:
                        print(f"Warning: Feature dimension mismatch! Expected {d_features_consistent}, got {d}. Using the first value found.")
                else:
                    print(f"  Warning: Missing or invalid data (loss, N, or d) in results for seed {current_seed}, size {train_size_k}k. Results: {results}")
            else:
                print(f"  Failed: No valid results for seed {current_seed}, size {train_size_k}k.")

        # Aggregate results for this train_size
        if run_losses:
            avg_loss = np.mean(run_losses)
            # N and d should ideally be the same for all runs of the same size
            # We take the first reported value, assuming consistency after the check for d
            N_train_pairs = run_N_values[0]
            d_features = run_d_values[0] # Assumes d_features_consistent holds the value

            print(f"--- Results for {train_size_k}k: Avg Loss = {avg_loss:.4f} (from {len(run_losses)} runs), N = {N_train_pairs}, d = {d_features} ---")

            # Calculate terms for fitting
            error = avg_loss
            complexity_term = np.sqrt((d_features + np.log(1.0 / args.delta)) / N_train_pairs) if N_train_pairs > 0 else 0

            aggregated_results.append({
                'train_size_k': train_size_k,
                'N_train_pairs': N_train_pairs,
                'd_features': d_features,
                'avg_loss': avg_loss,
                'error': error,
                'complexity_term': complexity_term
            })
        else:
            print(f"--- No successful runs for train size {train_size_k}k. Skipping this size for fitting. ---")


    # --- Fitting C ---
    print("\n--- Fitting Constant C ---")
    fit_data = [r for r in aggregated_results if r['complexity_term'] > 0] # Ensure complexity term is valid

    if len(fit_data) < 2:
        print(f"Error: Need at least 2 valid data points to fit C, but found {len(fit_data)}. Cannot perform linear regression.")
        fitted_C = None
    else:
        x_values = [r['complexity_term'] for r in fit_data]
        y_values = [r['error'] for r in fit_data]
        print(f"Fitting using {len(fit_data)} points:")
        for r in fit_data:
             print(f"  Size {r['train_size_k']}k: x={r['complexity_term']:.4f}, y={r['error']:.4f}")

        fitted_C = fit_C_linear_regression(x_values, y_values)

        if fitted_C is not None:
            print(f"\nFitted Constant C: {fitted_C:.4f}")
        else:
            print("\nFailed to fit C.")

    # --- Plotting ---
    if fit_data:
        plt.figure(figsize=(10, 6))
        x_plot = np.array([r['complexity_term'] for r in fit_data])
        y_plot = np.array([r['error'] for r in fit_data])
        labels = [f"{r['train_size_k']}k (N={r['N_train_pairs']})" for r in fit_data]

        plt.scatter(x_plot, y_plot, label='Avg Error per Train Size')
        for i, label in enumerate(labels):
             plt.annotate(label, (x_plot[i], y_plot[i]), textcoords="offset points", xytext=(0,5), ha='center', fontsize=8)


        if fitted_C is not None:
            # Plot the fitted line y = C * x
            x_line = np.array([0, np.max(x_plot)]) # Line from origin to max x
            y_line = fitted_C * x_line
            plt.plot(x_line, y_line, color='red', linestyle='--', label=f'Fit: Error = {fitted_C:.4f} * x')

        plt.xlabel(f'Complexity Term: sqrt((d + ln(1/delta)) / N)  (d={d_features_consistent}, delta={args.delta})')
        plt.ylabel('Generalization Error (Avg Loss)')
        plt.title('Generalization Error vs. Complexity Term Fit')
        plt.legend()
        plt.grid(True)
        plt.xlim(left=0) # Ensure x-axis starts at 0
        plt.ylim(bottom=0) # Ensure y-axis starts at 0

        try:
            plt.savefig(args.output_plot)
            print(f"\nSaved plot to {args.output_plot}")
        except Exception as e:
            print(f"\nError saving plot: {e}")
        # plt.show() # Optional: display plot interactively

    # --- Save Results ---
    results_to_save = {
        'script_args': vars(args),
        'aggregated_data_points': aggregated_results,
        'fitted_C': fitted_C,
        'feature_dimension_used': d_features_consistent
    }
    try:
        with open(args.output_results, 'w') as f:
            json.dump(results_to_save, f, indent=4)
        print(f"Saved detailed results to {args.output_results}")
    except Exception as e:
        print(f"Error saving results JSON: {e}")

if __name__ == "__main__":
    main() 