import subprocess
import json
import numpy as np
import argparse
import os
import sys

def parse_json_output(output_str):
    """Parses the JSON block from the script's stdout."""
    try:
        # Find the JSON block marked by delimiters
        start_marker = "---JSON_RESULTS_START---"
        end_marker = "---JSON_RESULTS_END---"
        start_index = output_str.find(start_marker)
        end_index = output_str.find(end_marker)

        if start_index != -1 and end_index != -1:
            json_str = output_str[start_index + len(start_marker):end_index].strip()
            # Handle potential escape sequences if needed, though json.loads should handle standard ones
            return json.loads(json_str)
        else:
            print("Warning: JSON delimiters not found in output.")
            # Attempt to find any JSON object as a fallback (less reliable)
            for line in reversed(output_str.splitlines()):
                 if line.strip().startswith('{') and line.strip().endswith('}'):
                     try:
                         return json.loads(line.strip())
                     except json.JSONDecodeError:
                         continue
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


def calculate_C(accuracy, N, d, delta=0.05):
    """Calculates the constant C based on the generalization bound formula."""
    if accuracy is None or N is None or d is None or N <= 0 or accuracy < 0 or accuracy > 1:
        print(f"Warning: Invalid input for C calculation (accuracy={accuracy}, N={N}, d={d}). Skipping.")
        return None
    error = 1.0 - accuracy
    denominator = np.sqrt((d + np.log(1.0 / delta)) / N)
    if denominator == 0:
         print(f"Warning: Denominator is zero in C calculation (N={N}, d={d}, delta={delta}). Skipping.")
         return None
    return error / denominator

def main():
    parser = argparse.ArgumentParser(description='Run train_bt_C_value.py multiple times and calculate average C.')
    parser.add_argument('--num_runs', type=int, default=5, help='Number of times to run the training script.')
    parser.add_argument('--start_seed', type=int, default=1, help='Starting seed value, incremented for each run.')
    parser.add_argument('--train_script', type=str, default='/u/l/e/leitiantao/public/npos/rm_eval/hh_rlhf/train_bt_C_value.py', help='Path to the training script.')
    parser.add_argument('--train_size', type=float, help='Specify train_size (in k) for all runs.')
    parser.add_argument('--batch_size', type=int, help='Specify batch_size for all runs.')
    parser.add_argument('--epochs', type=int, help='Specify epochs for all runs.')
    parser.add_argument('--lr', type=float, help='Specify learning rate for all runs.')
    parser.add_argument('--hidden_dim', type=int, help='Specify hidden_dim for all runs.')
    parser.add_argument('--dropout', type=float, help='Specify dropout for all runs.')
    parser.add_argument('--delta', type=float, default=0.05, help='Confidence parameter delta for C calculation.')


    args = parser.parse_args()

    if not os.path.exists(args.train_script):
        print(f"Error: Training script not found at {args.train_script}")
        sys.exit(1)

    results_list = []
    C_values = []

    print(f"Running {args.num_runs} experiments with seeds starting from {args.start_seed}...")

    base_command = ['python', args.train_script]

    # Add optional arguments if provided
    if args.train_size is not None:
        base_command.extend(['--train_size', str(args.train_size)])
    if args.batch_size is not None:
        base_command.extend(['--batch_size', str(args.batch_size)])
    if args.epochs is not None:
        base_command.extend(['--epochs', str(args.epochs)])
    if args.lr is not None:
        base_command.extend(['--lr', str(args.lr)])
    if args.hidden_dim is not None:
        base_command.extend(['--hidden_dim', str(args.hidden_dim)])
    if args.dropout is not None:
        base_command.extend(['--dropout', str(args.dropout)])

    for i in range(args.num_runs):
        current_seed = args.start_seed + i
        print(f"\n--- Run {i+1}/{args.num_runs} (Seed: {current_seed}) ---")

        command = base_command + ['--seed', str(current_seed)]
        print(f"Executing: {' '.join(command)}")

        try:
            # Setting cwd might be important if the script relies on relative paths
            # Use the directory containing the script as cwd
            script_dir = os.path.dirname(os.path.abspath(args.train_script))
            process = subprocess.run(command, capture_output=True, text=True, check=True, cwd=script_dir) # Use script dir as cwd
            # process = subprocess.run(command, capture_output=True, text=True, check=True)
            print("Script Output (stdout):")
            print(process.stdout)
            if process.stderr:
                 print("\nScript Output (stderr):")
                 print(process.stderr)

            run_results = parse_json_output(process.stdout)

            if run_results:
                results_list.append(run_results)
                # Calculate C using the results from this run
                C_run = calculate_C(run_results.get('pair_accuracy'),
                                    run_results.get('N_train_pairs'),
                                    run_results.get('d_features'),
                                    delta=args.delta)
                if C_run is not None:
                     print(f"Run {i+1} Calculated C: {C_run:.4f}")
                     C_values.append(C_run)
                else:
                    print(f"Run {i+1} could not calculate C.")
            else:
                 print(f"Run {i+1} failed to produce valid JSON results. Skipping C calculation for this run.")


        except subprocess.CalledProcessError as e:
            print(f"Error running script for seed {current_seed}:")
            print(f"Command: {' '.join(e.cmd)}")
            print(f"Return code: {e.returncode}")
            print("stdout:")
            print(e.stdout)
            print("stderr:")
            print(e.stderr)
            print("Skipping this run.")
        except Exception as e:
             print(f"An unexpected error occurred while running seed {current_seed}: {e}")
             print("Skipping this run.")


    print("\n--- Experiment Summary ---")
    print(f"Total runs attempted: {args.num_runs}")
    print(f"Total runs successful (with C calculation): {len(C_values)}")

    if C_values:
        C_values_np = np.array(C_values)
        avg_C = np.mean(C_values_np)
        std_C = np.std(C_values_np)
        median_C = np.median(C_values_np)

        print(f"\nCalculated C values: {[f'{c:.4f}' for c in C_values]}")
        print(f"Average C: {avg_C:.4f}")
        print(f"Standard Deviation of C: {std_C:.4f}")
        print(f"Median C: {median_C:.4f}")

        # You could add plotting or linear regression here if needed
        # Example: Plotting E_pair vs sqrt((d+log(1/delta))/N)
        # errors = [1.0 - r['pair_accuracy'] for r in results_list if r.get('pair_accuracy') is not None]
        # terms = [np.sqrt((r['d_features'] + np.log(1/args.delta)) / r['N_train_pairs']) for r in results_list if r.get('N_train_pairs') and r.get('d_features')]
        # if len(errors) == len(terms) and len(errors) > 1:
        #     import matplotlib.pyplot as plt
        #     plt.figure()
        #     plt.scatter(terms, errors, label='Experiment Runs')
        #     # Add line y = avg_C * x
        #     max_term = max(terms) if terms else 0
        #     plt.plot([0, max_term], [0, avg_C * max_term], color='red', linestyle='--', label=f'Fit (C={avg_C:.4f})')
        #     plt.xlabel('sqrt((d + log(1/delta)) / N)')
        #     plt.ylabel('Generalization Error (1 - Accuracy)')
        #     plt.title('Generalization Error vs. Bound Term')
        #     plt.legend()
        #     plt.grid(True)
        #     plt.savefig('generalization_bound_fit.png')
        #     print("\nSaved generalization bound plot to generalization_bound_fit.png")

    else:
        print("\nNo valid C values were calculated.")

if __name__ == "__main__":
    main() 