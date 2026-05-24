# Brain Predictivity of Sentence Embeddings

Evaluating and comparing the brain predictivity of two Qwen3-4B variants using voxel-wise encoding models on fMRI data (Pereira et al., 2018).

**Models compared:**
- [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) — decoder-only LLM, last-token pooling
- [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) — embedding-tuned variant, last-token pooling

**Participants:** M02, M04, M07, M15, P01 (5 participants, 168 passages each: 96 from Experiment 2 + 72 from Experiment 3)

---

## Repository Structure

```
src/                            # All Python modules
jobs/                           # SLURM job scripts
results/
    figures/                    # All output figures (.png)
    tables/                     # Summary CSVs and JSONs
    vem/                        # Per-participant, per-layer r.npy + predictions.npy
    vem_residual/               # Residual VEM results
    vem_vp/                     # Variance partitioning R²_unique results
```

**Data paths (outside repo):**
- `/scratch-shared/scur0417/brainPreprocessed/` — preprocessed fMRI `.npz` files
- `/home/scur0417/brainPredicitivitySentenceEmbeddings/data/embeddings/` — layer embeddings `.npy`

---

## Pipeline

### 1. Preprocessing — `src/preprocessing.py`

Converts raw `.mat` files into `.npz` archives (one per participant).

```bash
python -m src.preprocessing
```

Output per participant: `combined_brain` (168, n_voxels), `combined_text` (168,).

---

### 2. Extract Embeddings

Extract hidden states at every layer (36 layers, hidden size 2560) for all 168 passages using last-token pooling. One `.npy` file per layer with shape `(168, 2560)`.

```bash
python -m src.extractEmbeddingsLLM     # Qwen3-4B
python -m src.extracEmbeddingsEMB      # Qwen3-Embedding-4B
```

---

### 3. Voxel Encoding Model (VEM) — `src/vem.py`

For each participant × model × layer: 5-fold cross-validated KernelRidgeCV predicting fMRI responses from layer embeddings. Reports voxelwise Pearson r.

```bash
sbatch jobs/run_vem.sh
```

Outputs: `results/vem/<participant>/<model>/layer_XX_r.npy`, `results/tables/vem_summary.json`


---

### 4. VEM Plots — `src/vem_plots.py`

Layer-wise curves, group average, peak scores, best-layer-per-voxel summary, layer preference distribution.

```bash
sbatch jobs/run_vem_plots.sh
sbatch jobs/plot_group_with_individuals.sh
sbatch jobs/plot_layer_preference.sh
sbatch jobs/plot_peak_comparison.sh
```

---

### 5. Residual VEM — `src/run_residual_vem.py`

Regresses lexical baseline (x_lex = layer-0 mean-pool) out of contextual features (x_ctx) within each CV fold using Ridge, then runs VEM on the residuals. Tests whether contextual representations predict brain responses above and beyond lexical content.

Targeted layers: 7, 8, 10, 18, 31, 36.

```bash
sbatch jobs/run_residual_vem.sh
```

Outputs: `results/vem_residual/`, `results/vem_residual/summary_residual.json`

```bash
sbatch jobs/plot_residual_results.sh
```

---

### 6. Variance Partitioning — `src/run_variance_partitioning.py`

Uses GroupRidgeCV (himalaya) with separate regularisation per feature group to compute:
- R²_lex: baseline model using only x_lex
- R²_joint: joint model using x_lex + x_ctx
- **R²_unique = R²_joint − R²_lex**: unique variance explained by contextual features

Both baseline and joint models use GroupRidgeCV for symmetric estimation.

```bash
sbatch jobs/run_variance_partitioning.sh
```

Outputs: `results/vem_vp/`, `results/vem_vp/summary_vp.json`


```bash
sbatch jobs/plot_vp_results.sh
```

---

### 7. Permutation Testing — `src/vem_permutation.py`

Shuffles brain responses (1000 permutations) at each participant's peak layer to generate a null distribution. FDR correction (BH, q=0.05) across voxels.

```bash
python -m src.vem_permutation --participant all --model all --n_perm 1000
```

Outputs: `results/permutation/<participant>/<model>/`
