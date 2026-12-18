#!/usr/bin/env python3
"""
QSAR descriptor generation for the post-message-passing tabular block.

Which descriptors get computed is no longer hard-coded here: it comes from a
descriptor set file under ``descriptors/qsar_sets/`` (see
:mod:`pipeline.descriptor_sets`). This module keeps the I/O helpers and the
legacy QSAR-12 column list so older generated folders and checkpoints still load.

Sequence-order descriptors (tau*/QSO*) are computed via ``GetSOCNp`` / ``GetQSOp``
with the requested AAIndex matrix — they are never nulled or zero-filled on failure.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd

from pipeline.descriptor_sets import (
    CHARGE_DICT,
    DescriptorSet,
    DescriptorSetError,
    compute_descriptor_table,
    load_descriptor_set,
)

#: Artifact written by the data pipeline for any descriptor set.
QSAR_CSV_NAME = "qsar_descriptors.csv"
#: Pre-descriptor-set artifact name, still read when resuming older folders.
LEGACY_QSAR_CSV_NAME = "qsar12_descriptors.csv"
QSAR_CSV_NAMES = (QSAR_CSV_NAME, LEGACY_QSAR_CSV_NAME)

#: The original twelve columns, kept for back-compat with existing artifacts.
QSAR_COLUMNS = [
    "netCharge",
    "FC",
    "LW",
    "DP",
    "NK",
    "AE",
    "pcMK",
    "_SolventAccessibilityD1025",
    "tau2_GRAR740104",
    "tau4_GRAR740104",
    "QSO50_GRAR740104",
    "QSO29_GRAR740104",
]

__all__ = [
    "CHARGE_DICT",
    "LEGACY_QSAR_CSV_NAME",
    "QSAR_COLUMNS",
    "QSAR_CSV_NAME",
    "QSAR_CSV_NAMES",
    "DescriptorSet",
    "DescriptorSetError",
    "compute_descriptor_table",
    "compute_qsar12",
    "load_descriptor_set",
    "load_input",
    "resolve_qsar_csv",
]


def resolve_qsar_csv(gen_dir: Path | str, *, for_write: bool = False) -> Path:
    """Descriptor CSV inside a generated/ folder, preferring the current name."""
    gen_dir = Path(gen_dir)
    if for_write:
        return gen_dir / QSAR_CSV_NAME
    for name in QSAR_CSV_NAMES:
        candidate = gen_dir / name
        if candidate.is_file():
            return candidate
    return gen_dir / QSAR_CSV_NAME


def compute_qsar12(sequences: List[str], peptide_ids: List[str]) -> pd.DataFrame:
    """Back-compat shim: compute the legacy twelve-descriptor block."""
    return compute_descriptor_table(
        sequences, peptide_ids, load_descriptor_set("qsar12_legacy")
    )


def load_input(path: Path) -> Tuple[List[str], List[str]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
        seq_col = "sequence" if "sequence" in df.columns else df.columns[1]
        id_col = None
        for c in ("peptide_id", "name", "id", "ID"):
            if c in df.columns:
                id_col = c
                break
        if id_col is None:
            id_col = df.columns[0]
        sequences = df[seq_col].astype(str).str.strip().tolist()
        peptide_ids = df[id_col].astype(str).tolist()
        return sequences, peptide_ids

    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]
    ids = []
    seqs = []
    for i, line in enumerate(lines):
        if "\t" in line:
            part = line.split("\t", 1)
            ids.append(part[0].strip())
            seqs.append(part[1].strip())
        elif " " in line:
            part = line.split(None, 1)
            if len(part) == 2 and part[1] and all(c.isalpha() for c in part[1].upper() if c.isalpha()):
                ids.append(part[0].strip())
                seqs.append(part[1].strip())
            else:
                ids.append(f"seq_{i + 1}")
                seqs.append(line)
        else:
            ids.append(f"seq_{i + 1}")
            seqs.append(line)
    return seqs, ids
