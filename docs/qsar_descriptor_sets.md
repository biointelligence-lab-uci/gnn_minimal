# QSAR descriptor sets

The GNN has two independent feature switches. `node_feature_groups` chooses
per-residue inputs **before** message passing; the Geo / QSAR / Combined presets
choose tabular features concatenated **after** graph pooling. This document
covers the QSAR half of the second switch: *which* sequence descriptors go into
that post-pooling block, and how to change them.

Before `qsar38_v2`, the twelve QSAR columns were hard-coded in three places
(`pipeline/qsar.py`, `train.py`, `process_data.py`). They are now read from a
**descriptor set file**, so a new feature-selection result is a data change, not
a code change.

## Using a descriptor set

Sets live in `descriptors/qsar_sets/`. Pick one by name or path:

```bash
# Config (configs/gnn_final_train.json: "qsar_descriptor_set")
python train.py path/to/dataset.csv --presets QSAR

# CLI override — name under descriptors/qsar_sets/, or any path
python train.py path/to/dataset.csv --presets QSAR --qsar-descriptors qsar12_legacy
python train.py path/to/dataset.csv --presets QSAR --qsar-descriptors /abs/path/my_set.json
```

The set only matters for presets that switch QSAR on (`QSAR`, `Combined`).
`Graph-only` and `Geo` ignore it.

Inspect a set, or compute it for sequences, without training:

```bash
python -m pipeline.descriptor_sets qsar38_v2
python -m pipeline.descriptor_sets qsar38_v2 --csv dataset.csv --out descriptors.csv
```

### Switching sets on an already-processed folder

`generated/qsar_descriptors.csv` is checked column-by-column against the
requested set. If any column is missing, descriptors are recomputed
automatically — no `--force-process` needed, and structures / ESM2 tensors are
reused. Folders processed before this change still hold
`qsar12_descriptors.csv`; that name is still read, and any new write goes to
`qsar_descriptors.csv`.

### Where the record lands

| File | Written by | Contents |
|------|-----------|----------|
| `generated/qsar_descriptor_set.json` | `process_data.py` | the set the artifacts in that folder were computed from |
| `runs/run_*/qsar_descriptor_set.json` | `train.py` | the set the run trained on, plus input paths and row count |
| `runs/run_*/<arch>_<preset>/model_summary.json` | `train.py` | `qsar_descriptor_set` manifest + `tabular_feature_cols`, so `inference.py` reproduces the exact columns |

`inference.py` reads the manifest from `model_summary.json` and recomputes the
same descriptors for new input, so a checkpoint carries its descriptor set with
it.

## Writing a set file

```json
{
  "name": "qsar38_v2",
  "schema": 1,
  "description": "...",
  "selected_on": "dataset/training dataset/expanded_filtered_train.csv",
  "params": {
    "nlag": 30,
    "qso_weight": 0.05,
    "paac_lamda": 7,
    "paac_weight": 0.05,
    "legacy_dpc_rounding": true
  },
  "descriptors": ["AI", "_ChargeD1100", "QSO29_GRAR740104", "netCharge"]
}
```

`params` is not decoration. A ProPy key such as `QSO29` is only meaningful under
the `nlag` and `weight` it was generated with, so the set records the
hyperparameters the selection ran under and the pipeline computes against those.
`legacy_dpc_rounding` keeps dipeptide composition at the two decimals
`descriptors/descripGen_12_py3.py` wrote, so columns stay byte-comparable with
the SVM lineage.

### Recognised descriptor names

Names follow `descripGen_12_py3.py`: a ProPy dictionary key, suffixed with
`_<PROPERTY>` when the call takes an AAIndex property or distance matrix.

| Form | Family | ProPy call |
|------|--------|-----------|
| `netCharge` | trivial physicochemical | — (charge table, D/E = −1, H/K/R = +1) |
| `A` | amino-acid composition | `GetAAComp()` |
| `AI` | dipeptide composition | `GetDPComp()` |
| `_ChargeD1100` | CTD | `GetCTD()` |
| `pcMK` | pairwise composition | — (`N_M / (N_M + N_K)`, 0 when `N_M = 0`) |
| `PAAC22`, `APAAC22` | pseudo amino-acid composition | `GetPAAC(lamda, weight)` / `GetAPAAC(...)` |
| `MoreauBrotoAutop21_CHAM810101` | autocorrelation | `GetMoreauBrotoAutop(AAP=AAIndex1(prop), AAPName="p")` |
| `MoranAutop21_...`, `GearyAutop21_...` | autocorrelation | `GetMoranAutop` / `GetGearyAutop` |
| `tau4_GRAR740104` | sequence-order coupling | `GetSOCNp(maxlag=nlag, distancematrix=...)`, divided by `L − lag` |
| `QSO29_GRAR740104` | quasi-sequence-order | `GetQSOp(maxlag=nlag, weight=qso_weight, distancematrix=...)` |

Property suffixes resolve as:

- `SchneiderWrede` / `Grantham` — ProPy's two bundled distance matrices.
- anything else — AAIndex, from `descriptors/aaindex/`: `GetAAIndex23` for
  `tau*` / `QSO*` (a 400-entry distance matrix, e.g. `GRAR740104`),
  `GetAAIndex1` for autocorrelation (a 20-entry property, e.g. `CHAM810101`).

An unrecognised name, a missing AAIndex property, or a ProPy key the call did
not return is an error. Nothing is zero-filled to cover a failure — the same
rule the twelve-descriptor path already followed for `tau*` / `QSO*`.

## Available sets

### `qsar38_v2` — 38 descriptors (default)

From a feature-selection pass over
`dataset/training dataset/expanded_filtered_train.csv`.

**dipeptide composition (14)** — fraction of each ordered residue pair, ×100,
rounded to two decimals.

```
AI  AL  CC  CT  FL  GK  KI  KP  KS  LK  LP  RC  TC  YC
```

Cysteine-containing pairs dominate (`CC`, `CT`, `RC`, `TC`, `YC`): six of the
fourteen involve C, consistent with disulfide-stabilised AMP families.
Lysine pairs (`GK`, `KI`, `KP`, `KS`, `LK`) carry the cationic signal.

**CTD (8)** — composition / transition / distribution over ProPy's
physicochemical groupings. `C1` / `C3` are group fractions; `D<g><p>` is the
sequence position, as a percentage of length, at which fraction `p` of group `g`
has been seen.

```
_ChargeD1100              position where 100% of low-charge residues have occurred
_ChargeD3025              position where  25% of high-charge residues have occurred
_HydrophobicityD2050      position where  50% of neutral residues have occurred
_HydrophobicityD3100      position where 100% of hydrophobic residues have occurred
_SecondaryStrD3001        position of the first coil-group residue
_SolventAccessibilityC1   fraction of buried residues
_SolventAccessibilityC3   fraction of exposed residues
_SolventAccessibilityD2075 position where 75% of intermediate-exposure residues have occurred
```

**quasi-sequence-order (5)** — `GetQSOp`, `nlag = 30`, `weight = 0.05`. Each
value is divided by `1 + weight · Σ_{d=1..30} τ_d`. Indices 1–20 are the
amino-acid compositions under that normalisation, in ProPy's `AALetter` order
(`ARNDCEQGHILKMFPSTWYV`, *not* alphabetical); 21–50 are the weighted
sequence-order coupling terms at lags 1–30.

```
QSO3_GRAR740104      index 3  -> composition term, residue N (Asn)
QSO11_GRAR740104     index 11 -> composition term, residue L (Leu)
QSO25_SchneiderWrede index 25 -> lag-5 coupling, Schneider-Wrede matrix
QSO27_GRAR740104     index 27 -> lag-7 coupling
QSO29_GRAR740104     index 29 -> lag-9 coupling
```

⚠️ **`QSO3_GRAR740104` and `QSO11_GRAR740104` are near-constant on this
dataset.** GRAR740104 distances are large (τ₂ averages ~1.4 × 10⁴ here), so the
divisor is ~10³–10⁴ and the composition terms land around 10⁻⁶ — then ProPy
rounds every QSO value to six decimals. Over the 2,699 usable training
sequences that leaves 11 distinct values for `QSO3` (75.4% exactly zero, σ ≈
1.0 × 10⁻⁶) and 30 for `QSO11` (33.4% zero, σ ≈ 3.6 × 10⁻⁶). The coupling terms
at indices 25/27/29 are unaffected (≈2,620 distinct values each). The two
composition terms survived selection on exactly these quantised values, so they
are reproduced faithfully — but they carry close to no information as computed.
If you want the underlying compositions, `N` and `L` from `GetAAComp()` (plain
single-letter names, see the table above) are the unquantised equivalents.

`QSO29_GRAR740104` also appears in the legacy twelve — one of the four
descriptors the two sets share, alongside `netCharge`, `pcMK` and the `tau` pair.

**pairwise composition (4)** — `N_X / (N_X + N_Y)`, the balance between two
residues rather than either's absolute count; 0 when `N_X = 0`.

```
pcMK   Met vs Lys        pcQD   Gln vs Asp
pcRC   Arg vs Cys        pcRW   Arg vs Trp
```

**MoreauBroto autocorrelation (2)** — normalised Moreau-Broto autocorrelation of
an AAIndex1 property at a fixed lag.

```
MoreauBrotoAutop21_CHAM810101   lag 21, steric parameter (graph shape index)
MoreauBrotoAutop29_DAYM780201   lag 29, relative mutability
```

⚠️ **Read these two with care on short peptides.** ProPy returns 0 when the lag
exceeds `L − 1`, so lag 21 is identically 0 for any peptide of 21 residues or
fewer, and lag 29 for 29 or fewer. Training sequences run 10–60 residues, so
over the 2,699 usable rows `MoreauBrotoAutop21_CHAM810101` is zero for 60.6% and
`MoreauBrotoAutop29_DAYM780201` for 80.1%. Both therefore behave partly as
length indicators — nonzero only above a length threshold — rather than as pure
physicochemistry. They survived selection on this set and are kept, but should
not be read as comparable to the dense descriptors.

**pseudo amino-acid composition (2)** — `GetPAAC(lamda = 7, weight = 0.05)`.
With `lamda = 7` the call returns 27 values: 1–20 composition, 21–27 the
sequence-order correlation tiers.

```
PAAC22   tier 2 correlation factor
PAAC24   tier 4 correlation factor
```

`lamda = 7` also sets the minimum usable sequence length to 8 residues; the
training, validation and test splits have a 10-residue floor, so none are lost.

**sequence-order coupling (2)** — `GetSOCNp`, divided by `L − lag` exactly as
`descripGen_12_py3.py` does, so the value is a per-pair average rather than a
length-scaled sum.

```
tau2_GRAR740104   lag-2 coupling / (L − 2)
tau4_GRAR740104   lag-4 coupling / (L − 4)
```

**trivial physicochemical (1)**

```
netCharge   sum over residues: D, E = −1; H, K, R = +1; rest 0
```

#### Measured coverage

Computed over the 2,699 usable sequences in
`dataset/training dataset/expanded_filtered_train.csv` (one of the 2,700 rows,
`AP02197`, has non-standard residues and is dropped upstream by
`prepare_input`). Reproduce with
`python -m pipeline.descriptor_sets qsar38_v2 --csv '<train csv>' --out /tmp/d.csv`.

| Family | Descriptors | Zero fraction | Distinct values |
|--------|-------------|---------------|-----------------|
| dipeptide composition | 14 | 80.7%–98.6% | 21–75 |
| CTD | 8 | 0.0%–34.6% | 201–416 |
| quasi-sequence-order, coupling terms (25/27/29) | 3 | 0.0%–0.4% | ~2,620 |
| quasi-sequence-order, composition terms (3/11) | 2 | 33.4%–75.4% | 11–30 ⚠️ |
| pairwise composition | 4 | 42.9%–67.2% | 25–29 |
| MoreauBroto autocorrelation | 2 | 60.6%–80.1% ⚠️ | 425–708 |
| pseudo amino-acid composition | 2 | 0.0%–0.1% | ~2,180 |
| sequence-order coupling | 2 | 0.0%–0.1% | ~2,680 |
| trivial physicochemical | 1 | 16.9% | 28 |

Nine of the 38 are dense (the `tau` pair, `PAAC22`/`PAAC24`, the three QSO
coupling terms, and the two `_SolventAccessibility` CTD terms); the dipeptide
block is sparse by construction, since most ordered pairs are absent from any
given 10–60-mer. `ExtraFeatureRobustScaler` is fit on the training split with
`balance_blocks=True`, which keeps the sparse blocks from dominating the
post-pooling vector by scale alone.

### `qsar12_legacy` — 12 descriptors

The original block, matching the Lee-style SVM: `netCharge`, the dipeptides
`FC` / `LW` / `DP` / `NK` / `AE`, `pcMK`, `_SolventAccessibilityD1025`,
`tau2_GRAR740104`, `tau4_GRAR740104`, `QSO50_GRAR740104`, `QSO29_GRAR740104`.
Kept so checkpoints trained before `qsar38_v2` stay reproducible; train against
it with `--qsar-descriptors qsar12_legacy`.
