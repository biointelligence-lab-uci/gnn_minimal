# GNN Minimal Module

Self-contained module for processing peptide sequences into graphs, training GNNs, and running inference. It does not depend on the parent repository.

## Directory Structure

```text
gnn_minimal/
├── core/                  # PyTorch GNN architecture and training logic
├── pipeline/              # Data generation (ESMFold, ESM2, QSAR, Features)
├── configs/               # Default hyperparameters
├── process_data.py        # Library: CSV -> PDBs & feature CSVs (called automatically)
├── train.py               # Entry-point: labeled CSV -> model directory
├── inference.py           # Entry-point: model directory + CSV -> predictions
└── README.md
```

## Workflow

Only `train.py` and `inference.py` are CLI entry-points. Both look for a sibling `generated/` folder next to the input CSV and run processing automatically when artifacts are missing.

### 1. Train

Training requires a labeled CSV with columns `id`, `label`, `sequence`:

```csv
id,label,sequence
seq1,1,ACDEFGHIKLMNPQRSTVWY
seq2,0,VWYPQRST
```

```bash
python train.py path/to/dataset.csv
python train.py path/to/dataset.csv --presets Graph-only Geo QSAR Combined
python train.py path/to/generated/   # reuse already-processed artifacts
```

### Node features vs post-pooling presets

Two independent switches control inputs. `--presets` (`Graph-only`, `Geo`, `QSAR`, `Combined`) chooses tabular features concatenated **after** graph pooling. `node_feature_groups` in `configs/gnn_final_train.json` chooses per-residue features **before** message passing:

| Key | What it adds |
|-----|----------------|
| `onehot` | 20-d amino-acid one-hot on each node |
| `pdb_continuous` | pLDDT, hydrophobicity, charge, molecular weight, volume, relative position |
| `vae_table` | Fixed VAE amino-acid descriptor lookup, concatenated into `data.x` |
| `esm2_residue` | Per-residue ESM2 tensor (`data.esm2_node`, typically 1280-d), projected to `esm2_hidden_dim` (default 64) and concatenated onto the node vector |

VAE and ESM2 are toggles, not the same channel. Both can stay on. With `esm2_residue` enabled, training writes tensors under `generated/esm2_per_residue/`. Use `--force-process` to regenerate artifacts after changing groups.

**Default** (`configs/gnn_final_train.json`): one-hot plus the VAE table, no PDB continuous features, no ESM2. The default preset is `Graph-only` with architecture `gat`. `python train.py path/to/dataset.csv` uses that config.

```json
"node_feature_groups": {
  "onehot": true,
  "pdb_continuous": false,
  "vae_table": true,
  "esm2_residue": false
},
"architectures": ["gat"],
"feature_sets_default": ["Graph-only"]
```

**ESM2 instead of the VAE table** (one-hot + ESM2; PDB continuous and VAE off). Same layout via config or CLI:

```bash
# Config
python train.py path/to/dataset.csv --config configs/gnn_esm2_nodes.json --force-process

# CLI (one-hot is always on; listed blocks are enabled on top)
python train.py path/to/dataset.csv --node-features esm2_residue --force-process
```

`--node-features` overrides `node_feature_groups` from the config. Tokens: `pdb_continuous` / `pdb`, `vae_table` / `vae`, `esm2_residue` / `esm2` (comma-separated for several). Omit it to keep the config defaults.

### Which QSAR descriptors the post-pooling block uses

The `QSAR` and `Combined` presets decide *whether* sequence descriptors are concatenated after pooling; a **descriptor set file** decides *which*. Sets live in `descriptors/qsar_sets/`, and `qsar_descriptor_set` in the config picks one:

| Set | Size | Notes |
|-----|------|-------|
| `qsar38_v2` | 38 | **Default.** Current selection on `expanded_filtered_train.csv` |
| `qsar12_legacy` | 12 | Original QSAR-12, matching the Lee-style SVM |

```bash
python train.py path/to/dataset.csv --presets QSAR                               # config default (qsar38_v2)
python train.py path/to/dataset.csv --presets QSAR --qsar-descriptors qsar12_legacy
python train.py path/to/dataset.csv --presets QSAR --qsar-descriptors path/to/my_set.json

python -m pipeline.descriptor_sets qsar38_v2                                     # inspect a set
python -m pipeline.descriptor_sets qsar38_v2 --csv seqs.csv --out descriptors.csv
```

Descriptors are recomputed automatically when a generated folder is missing any column the chosen set names, reusing structures and ESM2 tensors. The set is logged to `generated/qsar_descriptor_set.json`, `runs/run_*/qsar_descriptor_set.json`, and `model_summary.json`, so `inference.py` recomputes the same columns for a checkpoint.

See **[docs/qsar_descriptor_sets.md](docs/qsar_descriptor_sets.md)** for the full descriptor list, the naming rules, and per-descriptor caveats.

**Outputs** (`runs/run_<timestamp>/<arch>_<preset>/`, override with `--output_dir`):

| File | Purpose |
|------|---------|
| `gnn_model.pt` | Model weights |
| `model_summary.json` | Architecture metadata, QSAR descriptor set + val metrics (replaces old `*_gnn_meta.json` / run summary) |
| `gnn_platt_scaling` | Probability calibration |
| `tabular_scaler.joblib` | Tabular feature scaler (Geo / QSAR / Combined only) |

The run folder itself also holds `qsar_descriptor_set.json`, recording the descriptor set every model under it trained on.

### 2. Inference

Inference accepts labeled or unlabeled CSVs (`id,sequence`; `label` optional):

```csv
id,sequence
seq1,ACDEFGHIKLMNPQRSTVWY
seq2,VWYPQRST
```

```bash
python inference.py \
  --model_path runs/run_.../gat_QSAR \
  --input path/to/new_dataset.csv
```

`--model_path` may be the model directory or `gnn_model.pt` inside it. If the input CSV has no adjacent `generated/` artifacts, processing runs first (no labels required). Predictions go to `predictions.csv` (`id`, `predicted_class`, `prob_AMP`; `true_label` only when the input CSV had labels).

### Pretrained AMP/CPP checkpoint

`amp_cpp/checkpoint/` holds a trained AMP vs. CPP classifier (GAT, `Graph-only` with per-residue ESM2), so AMP/CPP calls need no retraining:

```bash
python inference.py --model_path amp_cpp/checkpoint --input path/to/peptides.csv
```

`label 1 = AMP` and `label 0 = CPP`, so `prob_AMP` near 1 is AMP and near 0 is CPP. Training-run metrics from `model_summary.json`: accuracy 0.925, F1 0.926, MCC 0.850, AUC-ROC 0.978. Trained on 2,127 peptides (APD3 AMPs, CPPsite CPPs); the dataset CSV is not included, since those databases set their own redistribution terms.

`python amp_cpp/sanity_check.py` verifies the checkpoint loads into this repo's model code and that Platt calibration behaves, without running ESMFold or ESM2.

### Generated artifacts

Written to `<csv_parent>/generated/`:

- `structures/` — ESMFold PDBs
- `esm2_per_residue/` — optional `(length, 1280)` tensors
- `esm2_embeddings.csv` — optional pooled ESM2
- `qsar_descriptors.csv` — the descriptor set's columns (older folders use `qsar12_descriptors.csv`, still read)
- `qsar_descriptor_set.json` — which descriptor set those columns came from
- `geometric_features.csv` — includes `label` only when the source CSV was labeled


## Acknowledgements & Related Work

This implementation builds upon the ESMFold structure and ESM-2 graph representation methodology introduced in **esm-AxP-GDL**:

> Cordoves-Delgado, G., & García-Jacas, C. R. (2024). Predicting Antimicrobial Peptides Using ESMFold-Predicted Structures and ESM-2-Based Amino Acid Features with Graph Deep Learning. *Journal of Chemical Information and Modeling*, *64*(10), 4310–4321. https://doi.org/10.1021/acs.jcim.3c02061
