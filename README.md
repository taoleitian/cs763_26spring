# NPOS — Negative/Positive Synthesis for Embedding-Based Reward Modeling

This repository packages the core code for our research project on **embedding-based
reward modeling** with **synthetic positive/negative pair generation**. The pipeline:

1. Extracts last-token embeddings from a frozen LLM backbone for prompt / chosen /
   rejected responses.
2. Trains lightweight **Bradley–Terry (BT)**, **MLP**, **pointwise**, and **ensemble**
   reward models on those embeddings.
3. Augments the training set with **synthetic pairs** generated via:
   - linear interpolation between prompt / positive / negative embeddings,
   - K-nearest-neighbour transfer vectors and inverse-distance-weighting (IDW),
   - VAE-based noise resampling in latent space,
   - Gaussian noise augmentation in feature space.
4. Evaluates trained reward models with **Best-of-N** ranking on math reasoning
   (Qwen2.5-Math) and **HH-RLHF** preference benchmarks.
5. Empirically fits a **generalization bound** of the form
   `E_gen ≤ C(ε / Δr + sqrt(ε ln(1/δ) / Δr²))` to study how synthesis affects
   generalization as a function of the number of training pairs `N`.

The full theoretical write-up lives in `docs/theory_and_synthesis.md`.

---

## Repository Layout

```
npos_core/
├── README.md                 ← you are here
├── requirements.txt          ← pinned-ish Python dependencies
├── docs/                     ← theory / method write-ups
│
├── data/                     ← dataset preprocessing
├── embeddings/               ← extract embeddings + KNN / cosine eval
├── reward_modeling/          ← BT / MLP / pointwise / ensemble RM training
├── synthesis/                ← synthetic-pair generation via interpolation
├── vae/                      ← VAE / Gaussian-noise augmentation pipeline
├── best_of_n/                ← Best-of-N evaluation harness
├── hh_rlhf/                  ← HH-RLHF specific training & C-value fitting
├── analysis/                 ← post-hoc analyses (KNN, ID, outlier, cosine)
├── plots/                    ← figures used in the paper
├── qwen2_5_math_eval/        ← Qwen-Math evaluation harness (frozen scripts)
└── scripts/                  ← top-level shell / python orchestrators
```

### `docs/`
| File | Description |
|---|---|
| `theory_and_synthesis.md` | Full derivation: BT generalization bound, conditions on the interpolation coefficient λ, quality-gap analysis, projection geometry of prompt / positive / negative embeddings. |
| `README_noise_augmentation.md` | How `vae/train_bt_noise.py` augments BT training with Gaussian noise. |
| `README_KNN_vs_IDW.md` | Comparison of K-Nearest-Neighbour averaging vs Inverse-Distance-Weighting for transfer-vector synthesis. |
| `README_KNN_vs_KDE.md` | Comparison of KNN against Kernel Density Estimation. |

### `data/`
Scripts that turn raw JSONL outputs from `vllm` (math / HH-RLHF) into paired
preference datasets ready for embedding extraction.

| Script | Purpose |
|---|---|
| `convert_jsonl_to_dataset.py` | JSONL → HuggingFace `datasets` Arrow format. |
| `pair_ds.py` | Build positive/negative pairs from multi-response generations. |
| `process_math.py` / `process_hh_rlhf.py` | Domain-specific cleaning / answer extraction. |
| `process_jsonl.py` / `process_jsonl_root.py` | Generic line-level filters. |
| `process_reward.py` / `calculate_reward_stats.py` | Compute and summarise per-sample rewards. |
| `analyze_bon_rewards.py` | Sanity-check Best-of-N reward distributions. |
| `calculate_best_of_n.py` / `convert_to_rm_eval.py` | Convert generations into RM-eval format. |
| `process_answers.py` | Build sequential-truncation answer ladders for HH-RLHF. |
| `run_conversion.sh` | One-shot driver for the conversion pipeline. |

### `embeddings/`
Extract last-token (or pooled) hidden states for prompts, chosen, and rejected
responses, then evaluate them in feature space.

```
embeddings/
├── extract_embeddings_2k.py            ← Accelerate / multi-GPU extractor (small batches, AceMath)
├── extract_embeddings_2k_vllm.py       ← vLLM-based parallel extractor (high throughput)
├── extract_embeddings_few_shot.py      ← few-shot prompt format
├── extract_embeddings_hh_rlhf.py       ← HH-RLHF specific extractor
├── extract_embeddings_math_code.py     ← Math+Code mixed prompts
├── extract_hidden_states.py            ← simple HF Transformers extractor
├── batch_extract_hidden_states.py      ← batched variant of the above
├── prepare_math_code_data.py           ← assemble the Math+Code corpus
├── save_math_problem_code.py           ← cache problem+code pairs
├── test_embedding.py                   ← smoke test for embedding shapes
├── analyze_math_code_embeddings.py     ← cluster / project Math vs Code embeddings
├── pca.py                              ← PCA projection helper
├── compute_distances.py                ← pairwise distance matrix
│
├── eval/                               ← evaluators that consume cached .npy embeddings
│   ├── evaluate_cosine.py              ← cosine-similarity ranking
│   ├── evaluate_knn.py                 ← KNN classifier
│   ├── evaluate_ranking.py             ← Best-of-N ranking accuracy
│   ├── evaluate_gmm_accuracy.py        ← Gaussian-mixture posterior accuracy
│   ├── transfer_cosine.py              ← transfer-vector cosine analysis
│   └── test_only_evaluation.py         ← evaluate without retraining
│
├── synthetic/                          ← synthesis on top of cached embeddings
│   ├── synthetic_mlp_evaluation.py
│   ├── synthetic_mlp_hh_rlhf.py
│   ├── synthetic_negative_evaluation.py
│   └── transfer_vector_mlp.py
│
├── run_all.sh, run_math_code_embedding.sh, run_transfer_vector_mlp.sh
```

### `reward_modeling/`
Lightweight (typically MLP) reward models trained on top of cached embeddings.

| Script | Loss / variant |
|---|---|
| `train_bt_reward_model.py` | Canonical Bradley–Terry MLP (binary preference loss). |
| `train_bt_reward_model_cosine.py` | BT with cosine-distance regulariser. |
| `train_bt_reward_model_with_outliers.py` | BT that explicitly includes outlier pairs. |
| `train_bt_reward_model_with_knn_filter.py` | BT with KNN-based pair filtering. |
| `train_binary_reward_model.py` | Binary classifier (vs BT pairwise loss). |
| `train_pointwise_reward_model.py` | Pointwise regression on gold rewards. |
| `train_mlp.py` / `train_mlp_classifier.py` | Plain MLP and classifier baselines. |
| `train_ensemble_bt_reward_model.py` | M-head BT ensemble for variance estimation. |
| `train_ensemble_bt_reward_model_same_data.py` | Ensemble trained on identical splits (for variance-only comparison). |
| `train_vector_reward_model.py` | Dot-product reward model (`r(x) = wᵀx`). |
| `synthetic_mlp_sft.py` | MLP RM with synthetic-pair SFT-style warm-up. |

Helpers: `ensemble_mlp_save_known.py`, `calculate_rewards_variance.py`,
`calibrate_by_cosine.py`, `interpolation_outliers.py`,
`synthetic_mlp_percent_eval.py`, `visualize_interpolation_results.py`,
`run_interpolation_with_params.py`, `merge_lora.py`, `combine_mlp_rm.py`,
`check_model.py`.

### `synthesis/`
Synthetic-pair generation using **linear interpolation** between
`(e_prompt, e+, e-)`. The math behind these scripts is in
`docs/theory_and_synthesis.md` §1–§5.

| Script | Idea |
|---|---|
| `interpolation_mlp_hh_rlhf.py` | `(e+, e-)` interpolation on HH-RLHF embeddings. |
| `prompt_interpolation_mlp_hh_rlhf{,_v2}.py` | Interpolation that mixes the prompt embedding too. |
| `synthetic_mlp_hh_rlhf.py` | End-to-end synthetic-pair training pipeline. |
| `nearest_neighbor_mlp_hh_rlhf.py` | NN-based transfer-vector synthesis. |
| `combined_interpolation_synthetic_mlp_hh_rlhf.py` | Combines several synthesis modes. |
| `compare_embedding_angles.py` | Diagnostics for the prompt / pos / neg geometry. |
| `positive_negative_interpolation_mlp.py` | Plain `(e+, e-)` interpolation MLP. |
| `positive_negative_interpolation_bt_mlp.py` | Same but with BT loss. |

### `vae/`
VAE / Gaussian-noise augmentation pipeline (paper §6).

```
vae/
├── train_vae.py / train_vae_dual.py    ← VAE on embedding manifold
├── train_bt_vae.py                     ← BT RM trained on VAE-resampled features
├── train_bt_noise.py                   ← BT RM trained with Gaussian feature noise
├── train_p.py                          ← p-parameter fitting
├── generate_noisy_pairs{,_temp}.py     ← synthetic noisy positive/negative pairs
├── generate_noisy_sim.py               ← noise applied to similarity scores
├── generate_sampled_pairs.py           ← sample new pairs from VAE latents
├── select_samples.py                   ← curate generated pairs
├── combine_ensemble_samples.py         ← merge samples from N VAEs
├── verify_n_power.py                   ← empirical N-power-law fit
├── analyze_manifold_dimension.py       ← intrinsic-dim of the embedding manifold
├── visualize_samples.py / visualize_multiple_gemma.py
├── run_visualization.sh
├── analysis/   ← correlation studies on VAE latents
└── bash/       ← per-model launchers (Gemma 2B, Llama 3B, Mistral, Qwen 7B …)
```

### `best_of_n/`
Best-of-N inference harness and reward-evaluation utilities.

| Script | Purpose |
|---|---|
| `best_of_n_vllm.py` / `run_bon_parrel_vllm.py` | vLLM-driven BoN sampling. |
| `best_of_n_bon_ft.py` / `run_bon_parrel_bon_ft.py` | BoN over fine-tuned policies. |
| `compute_reward_hh_bon_ft.py` | HH-RLHF reward scoring of BoN candidates. |
| `train_bon.sh` | BoN-finetune driver script. |
| `eval_pairwise.py`, `evaluate_cosine.py`, `evaluate_euclidean.py`, `evaluate_knn.py` | Pairwise / metric-based ranking evaluators. |
| `compute_reward.py`, `compute_reward_eval.py`, `compute_reward_hh.py` | Reward-model scoring CLIs. |
| `cal_correlation.py`, `cal_reward.py`, `pairwise.py` | Reward / preference correlation helpers. |
| `plot_reward_distribution.py` | Reward histograms. |
| `test_reward_model.py`, `test_best_of_n.py`, `test_single_prompt.py` | Smoke tests. |
| `test_rm_hf{,_last}.py`, `test_rm_openrlhf.py`, `reward_test.py` | Quick reward-model spot-checks (HuggingFace and OpenRLHF). |

### `hh_rlhf/`
HH-RLHF specific training and the **C-value generalization-bound fit** (paper §2).

| Script | Description |
|---|---|
| `train_bt_hh.py`, `train_bt_hh_cos.py`, `train_bt_hh_noise.py` | HH-RLHF BT models, plain / cosine / noisy. |
| `train_bt_more_last.py`, `train_bt_reward_model.py` | Last-token variants on HH-RLHF. |
| `train_classifier_hh.py` | HH-RLHF binary classifier baseline. |
| `train_bt_C_value.py` | Train BT models for many `N` values and record `(ε, Δr)`. |
| `embedding_hh{,_last,_prompt}.py`, `embedding_multi.py` | HH-RLHF embedding extractors. |
| `evaluate_cosine.py` | Cosine ranking evaluator. |
| `fit_C_varying_N.py` | Fit `C` in the bound as a function of training-pair count. |
| `run_and_fit_C.py` | Driver: run training + fit. |
| `run_analysis.sh` | Full analysis pipeline. |
| `reward_eval.py`, `pair_ds_rm_eval.py`, `qwen_process.py` | Misc HH-RLHF utilities. |

### `analysis/`
Post-hoc analyses used to produce the paper's diagnostic figures.

```
analysis/
├── id/                      ← intrinsic-dimension via PCA (calculate_id.py)
├── outlier/                 ← OOD / outlier detection (ood.py, KNN distances, viz)
├── cosine_sim/              ← KNN vs IDW vs KDE transfer-vector studies
│   ├── analyze_transfer_vectors.py
│   ├── kde.py, var_mlp.py, train_bt_reward_model.py
│   └── run_knn_vs_idw.sh, run_knn_vs_kde.sh
├── knn_embedding/           ← embedding-similarity & projection analyses
│   ├── analyze_adjacent_similarity.py
│   ├── analyze_correlation.py
│   ├── analyze_embedding_similarity.py
│   ├── analyze_nn_negative_similarity.py
│   ├── basis_fitting_analysis.py
│   ├── compare_embeddings.py
│   ├── vector_dot_product_analysis.py
│   └── vector_projection_analysis.py
└── correlation/             ← reward-correlation diagnostics
    ├── compute_correlation.py
    ├── compare_numpy_arrays.py
    └── reward_calculator.py
```

### `plots/`
Figure-generation scripts: `ablations.py`, `visualize_multiple_gemma.py`, and
`plot_perturbation_methods.py` (Fully fine-tune vs Direct perturbation vs
VAE-based augmentation across N).

### `qwen2_5_math_eval/`
A frozen copy of the Qwen2.5-Math evaluation harness (entry point:
`math_eval.py`, plus a `rm_maj_eval.py` that adds reward-model-aware majority
voting). Datasets and outputs are deliberately **not** included; see
`README.md` and `sh/eval.sh` for the original interface.

### `scripts/`
Top-level orchestration scripts:

| Script | Description |
|---|---|
| `run_interpolation.sh` / `run_multiple_interpolations.sh` | Sweep λ values for synthesis. |
| `run_multi_gpu.sh` | Multi-GPU launcher (Accelerate / vLLM). |
| `run_ensemble_evaluation.py` | Run `synthetic_mlp_percent_eval.py` over 5 seeds and average Best-of-1 accuracy across {original, synthetic, combined}. |
| `extract_samples.py`, `process_rewards.py`, `process_scores.py` | Result-aggregation helpers. |
| `calculate_average.py`, `calculate_average_reward.py` | Summary statistics from result files. |

---

## Suggested Workflow

1. **Preprocess data** — convert raw outputs into paired JSONL/Arrow datasets:
   ```bash
   bash data/run_conversion.sh
   ```
2. **Extract embeddings** — cache last-token features once per backbone:
   ```bash
   accelerate launch --multi_gpu --num_processes 2 \
       embeddings/extract_embeddings_2k.py
   # or, high-throughput:
   python embeddings/extract_embeddings_2k_vllm.py --gpu_ids 0,1,2,3
   ```
3. **(Optional) Synthesize new pairs** — interpolation, KNN-IDW, or VAE noise:
   ```bash
   python synthesis/positive_negative_interpolation_mlp.py
   python vae/train_vae.py && python vae/generate_noisy_pairs.py
   ```
4. **Train a reward model** on the (augmented) feature set:
   ```bash
   python reward_modeling/train_bt_reward_model.py
   python reward_modeling/train_ensemble_bt_reward_model.py
   ```
5. **Evaluate Best-of-N** ranking accuracy on math / HH-RLHF:
   ```bash
   python best_of_n/best_of_n_vllm.py
   python best_of_n/eval_pairwise.py
   ```
6. **Fit the generalization bound** on HH-RLHF:
   ```bash
   bash hh_rlhf/run_analysis.sh
   ```

---

## Notes & Caveats

- **Hard-coded paths.** Most scripts contain absolute paths to a particular cluster
  (`/nobackup2/taoleitian/...`, `/u/l/e/leitiantao/...`) and `CUDA_VISIBLE_DEVICES`
  values at the top of the file. Search for these and replace with your own
  before running.
- **Comments in Chinese.** A non-trivial number of inline comments and
  log strings are in Chinese; identifiers and CLI flags are in English.
- **Data and result artifacts are intentionally excluded.** No `.npy`, `.jsonl`,
  large image, or precomputed-result files are shipped here. The original
  project tree contains those alongside this code.
- **Legacy duplicates pruned.** `train_bt_reward_model copy.py`,
  `train_bt_reward_model copy 2.py`, and `train_vae_dual copy.py` were dropped
  in favour of the canonical files of the same name.

## Reference

The Bradley–Terry generalization bound used throughout this work follows
Sun, Shen and Ton, *"Rethinking Bradley–Terry Models in Preference-Based Reward
Modeling: Foundations, Theory, and Alternatives"*, ICLR 2025.
