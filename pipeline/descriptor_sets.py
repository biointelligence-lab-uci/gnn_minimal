#!/usr/bin/env python3
"""
Configurable QSAR descriptor sets for the post-message-passing tabular block.

A *descriptor set* is a JSON file naming the sequence descriptors the GNN should
concatenate after graph pooling. Each entry is a ProPy descriptor key, optionally
suffixed with the AAIndex property or distance matrix it is computed against::

    netCharge                        trivial physicochemical
    AI                               dipeptide composition (GetDPComp)
    _ChargeD1100                     CTD (GetCTD)
    pcMK                             pairwise composition, N_M / (N_M + N_K)
    PAAC22                           pseudo amino-acid composition (GetPAAC)
    MoreauBrotoAutop21_CHAM810101    Moreau-Broto autocorrelation on an AAIndex1 property
    tau4_GRAR740104                  sequence-order coupling (GetSOCNp), length-normalised
    QSO29_GRAR740104                 quasi-sequence-order (GetQSOp) on an AAIndex2/3 matrix
    QSO25_SchneiderWrede             quasi-sequence-order on ProPy's built-in SW matrix

Naming follows ``descriptors/descripGen_12_py3.py`` from the SVM lineage, so
column names stay comparable across the SVM and the GNN.

The set file also fixes the hyperparameters the selection was run with
(``nlag``, ``qso_weight``, ``paac_lamda``, ``paac_weight``), because a ProPy key
such as ``QSO29`` only means the same thing under the same ``nlag``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DESCRIPTOR_SET_DIR = REPO_ROOT / "descriptors" / "qsar_sets"
DEFAULT_DESCRIPTOR_SET = DESCRIPTOR_SET_DIR / "qsar38_v2.json"
LEGACY_DESCRIPTOR_SET = DESCRIPTOR_SET_DIR / "qsar12_legacy.json"

AA20 = "ACDEFGHIKLMNPQRSTVWY"

CHARGE_DICT = {
    "A": 0, "C": 0, "D": -1, "E": -1, "F": 0, "G": 0, "H": 1, "I": 0,
    "K": 1, "L": 0, "M": 0, "N": 0, "P": 0, "Q": 0, "R": 1, "S": 0,
    "T": 0, "V": 0, "W": 0, "Y": 0,
}

#: ProPy ships two distance matrices; AAIndex2/3 matrices are loaded by name.
BUILTIN_DISTANCE_MATRICES = {
    "SchneiderWrede": "_Distance1",
    "Grantham": "_Distance2",
}

FAMILY_LABELS = {
    "dipeptide": "dipeptide composition",
    "ctd": "CTD (composition/transition/distribution)",
    "qso": "quasi-sequence-order",
    "pairwise": "pairwise composition",
    "moreau_broto": "MoreauBroto autocorrelation",
    "paac": "pseudo amino-acid composition",
    "socn": "sequence-order coupling",
    "trivial": "trivial physicochemical",
    "aa": "amino-acid composition",
}

# Order families are reported in, for logs and summaries.
FAMILY_ORDER = [
    "aa",
    "dipeptide",
    "ctd",
    "qso",
    "pairwise",
    "moreau_broto",
    "paac",
    "socn",
    "trivial",
]


class DescriptorSetError(ValueError):
    """Raised when a descriptor set file or descriptor name cannot be used."""


@dataclass(frozen=True)
class DescriptorSpec:
    """One descriptor: how to compute it and where its value comes from."""

    name: str
    family: str
    propy_key: str | None = None
    property_name: str | None = None
    lag: int | None = None
    residues: tuple[str, ...] = ()

    @property
    def family_label(self) -> str:
        return FAMILY_LABELS.get(self.family, self.family)


@dataclass(frozen=True)
class DescriptorSet:
    """A named, ordered list of descriptors plus the parameters it assumes."""

    name: str
    columns: tuple[str, ...]
    specs: tuple[DescriptorSpec, ...]
    nlag: int = 30
    qso_weight: float = 0.05
    paac_lamda: int = 7
    paac_weight: float = 0.05
    legacy_dpc_rounding: bool = True
    description: str = ""
    selected_on: str = ""
    source_path: Path | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.columns)

    @property
    def source(self) -> str:
        if self.source_path is None:
            return "<builtin>"
        try:
            return str(self.source_path.relative_to(REPO_ROOT))
        except ValueError:
            return str(self.source_path)

    def families(self) -> dict[str, list[str]]:
        """Descriptor names grouped by family, in report order."""
        grouped: dict[str, list[str]] = {}
        for spec in self.specs:
            grouped.setdefault(spec.family, []).append(spec.name)
        return {
            family: grouped[family]
            for family in FAMILY_ORDER
            if family in grouped
        }

    def min_sequence_length(self) -> int:
        """Shortest sequence ProPy can evaluate this set on."""
        needs = [1]
        if any(spec.family in ("paac",) for spec in self.specs):
            needs.append(self.paac_lamda + 1)
        if any(spec.family in ("qso", "socn") for spec in self.specs):
            needs.append(2)
        return max(needs)

    def to_manifest(self) -> dict[str, Any]:
        """JSON-serialisable record of exactly what was computed."""
        return {
            "name": self.name,
            "source": self.source,
            "description": self.description,
            "selected_on": self.selected_on,
            "n_descriptors": len(self.columns),
            "params": {
                "nlag": self.nlag,
                "qso_weight": self.qso_weight,
                "paac_lamda": self.paac_lamda,
                "paac_weight": self.paac_weight,
                "legacy_dpc_rounding": self.legacy_dpc_rounding,
            },
            "families": {
                FAMILY_LABELS.get(family, family): names
                for family, names in self.families().items()
            },
            "descriptors": list(self.columns),
        }


# --------------------------------------------------------------------------- #
# Parsing descriptor names
# --------------------------------------------------------------------------- #

_RE_PAIRWISE = re.compile(rf"^pc([{AA20}])([{AA20}])$")
_RE_SOCN = re.compile(r"^tau(\d+)_(\w+)$")
_RE_QSO = re.compile(r"^QSO(\d+)_(\w+)$")
_RE_PAAC = re.compile(r"^(A?PAAC)(\d+)$")
_RE_AUTOCORR = re.compile(r"^(MoreauBroto|Moran|Geary)Autop(\d+)_(\w+)$")
_RE_CTD = re.compile(r"^_[A-Za-z]+[A-Z]\d*$")
_RE_DIPEPTIDE = re.compile(rf"^[{AA20}]{{2}}$")
_RE_AA = re.compile(rf"^[{AA20}]$")


def parse_descriptor(name: str) -> DescriptorSpec:
    """Map a descriptor column name onto the ProPy call that produces it."""
    name = name.strip()
    if not name:
        raise DescriptorSetError("Descriptor names cannot be empty")

    if name == "netCharge":
        return DescriptorSpec(name=name, family="trivial")

    match = _RE_PAIRWISE.match(name)
    if match:
        return DescriptorSpec(
            name=name, family="pairwise", residues=(match.group(1), match.group(2))
        )

    match = _RE_SOCN.match(name)
    if match:
        return DescriptorSpec(
            name=name,
            family="socn",
            propy_key=f"tau{match.group(1)}",
            property_name=match.group(2),
            lag=int(match.group(1)),
        )

    match = _RE_QSO.match(name)
    if match:
        return DescriptorSpec(
            name=name,
            family="qso",
            propy_key=f"QSO{match.group(1)}",
            property_name=match.group(2),
            lag=int(match.group(1)),
        )

    match = _RE_PAAC.match(name)
    if match:
        return DescriptorSpec(
            name=name,
            family="paac",
            propy_key=name,
            lag=int(match.group(2)),
        )

    match = _RE_AUTOCORR.match(name)
    if match:
        kind, index, prop = match.groups()
        family = {
            "MoreauBroto": "moreau_broto",
            "Moran": "moran",
            "Geary": "geary",
        }[kind]
        return DescriptorSpec(
            name=name,
            family=family,
            propy_key=f"{kind}Autop{index}",
            property_name=prop,
            lag=int(index),
        )

    if _RE_CTD.match(name):
        return DescriptorSpec(name=name, family="ctd", propy_key=name)

    if _RE_DIPEPTIDE.match(name):
        return DescriptorSpec(name=name, family="dipeptide", propy_key=name)

    if _RE_AA.match(name):
        return DescriptorSpec(name=name, family="aa", propy_key=name)

    raise DescriptorSetError(
        f"Unrecognised descriptor name {name!r}. Supported forms: netCharge, "
        "single/double amino-acid letters (composition), _CTDkey, pcXY, PAACn, "
        "APAACn, {MoreauBroto,Moran,Geary}Autopn_PROPERTY, taun_PROPERTY, "
        "QSOn_PROPERTY."
    )


def _as_float(value: Any, *, param: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise DescriptorSetError(f"Parameter {param!r} must be numeric, got {value!r}") from error


def _as_int(value: Any, *, param: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise DescriptorSetError(f"Parameter {param!r} must be an integer, got {value!r}") from error


def descriptor_set_from_mapping(
    payload: Mapping[str, Any],
    *,
    source_path: Path | None = None,
    name: str | None = None,
) -> DescriptorSet:
    if not isinstance(payload, Mapping):
        raise DescriptorSetError("Descriptor set file must contain a JSON object")

    raw_columns = payload.get("descriptors")
    if not isinstance(raw_columns, Sequence) or isinstance(raw_columns, (str, bytes)):
        raise DescriptorSetError(
            "Descriptor set file must have a 'descriptors' list of column names"
        )
    columns = [str(column).strip() for column in raw_columns if str(column).strip()]
    if not columns:
        raise DescriptorSetError("Descriptor set 'descriptors' list is empty")

    duplicates = sorted({c for c in columns if columns.count(c) > 1})
    if duplicates:
        raise DescriptorSetError(f"Descriptor set lists duplicates: {duplicates}")

    reserved = sorted(set(columns) & {"peptide_id", "sequence", "label"})
    if reserved:
        raise DescriptorSetError(
            f"Descriptor names collide with reserved table columns: {reserved}"
        )

    specs = tuple(parse_descriptor(column) for column in columns)

    params = payload.get("params") or {}
    if not isinstance(params, Mapping):
        raise DescriptorSetError("Descriptor set 'params' must be a JSON object")

    resolved_name = str(
        name
        or payload.get("name")
        or (source_path.stem if source_path is not None else "descriptor_set")
    )

    return DescriptorSet(
        name=resolved_name,
        columns=tuple(columns),
        specs=specs,
        nlag=_as_int(params.get("nlag", 30), param="nlag"),
        qso_weight=_as_float(params.get("qso_weight", 0.05), param="qso_weight"),
        paac_lamda=_as_int(params.get("paac_lamda", 7), param="paac_lamda"),
        paac_weight=_as_float(params.get("paac_weight", 0.05), param="paac_weight"),
        legacy_dpc_rounding=bool(params.get("legacy_dpc_rounding", True)),
        description=str(payload.get("description", "")),
        selected_on=str(payload.get("selected_on", "")),
        source_path=source_path,
        raw=dict(payload),
    )


def resolve_descriptor_set_path(reference: str | Path) -> Path:
    """Accept a path, a path relative to the repo, or a bare set name."""
    reference = str(reference).strip()
    if not reference:
        raise DescriptorSetError("Empty descriptor set reference")

    candidates = [
        Path(reference),
        REPO_ROOT / reference,
        DESCRIPTOR_SET_DIR / reference,
        DESCRIPTOR_SET_DIR / f"{reference}.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    available = sorted(path.stem for path in DESCRIPTOR_SET_DIR.glob("*.json"))
    raise DescriptorSetError(
        f"Descriptor set not found: {reference!r}. "
        f"Looked in {DESCRIPTOR_SET_DIR}; available sets: {available}"
    )


def load_descriptor_set(reference: str | Path | None = None) -> DescriptorSet:
    """Load a descriptor set by path or name; ``None`` loads the default set."""
    path = (
        DEFAULT_DESCRIPTOR_SET
        if reference is None
        else resolve_descriptor_set_path(reference)
    )
    if not path.is_file():
        raise DescriptorSetError(f"Descriptor set file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise DescriptorSetError(f"Descriptor set {path} is not valid JSON: {error}") from error
    return descriptor_set_from_mapping(payload, source_path=path)


def descriptor_set_from_columns(
    columns: Iterable[str], *, name: str = "ad_hoc", **params: Any
) -> DescriptorSet:
    """Build a set straight from column names, for tests and one-off runs."""
    return descriptor_set_from_mapping(
        {"name": name, "descriptors": list(columns), "params": params}
    )


# --------------------------------------------------------------------------- #
# Computation
# --------------------------------------------------------------------------- #


def _aaindex_dir() -> Path:
    for candidate in (
        REPO_ROOT / "descriptors" / "aaindex",
        REPO_ROOT.parent / "descriptors" / "aaindex",
    ):
        if candidate.is_dir():
            return candidate
    raise DescriptorSetError(
        f"AAIndex directory not found; looked under {REPO_ROOT / 'descriptors' / 'aaindex'}"
    )


class _PropertyCache:
    """Loads AAIndex properties / distance matrices once per process."""

    def __init__(self) -> None:
        self._matrices: dict[str, dict] = {}
        self._properties: dict[str, dict] = {}
        self._aaindex_path = str(_aaindex_dir())

    def distance_matrix(self, property_name: str) -> dict:
        if property_name in self._matrices:
            return self._matrices[property_name]

        if property_name in BUILTIN_DISTANCE_MATRICES:
            from propy import QuasiSequenceOrder

            attribute = BUILTIN_DISTANCE_MATRICES[property_name]
            matrix = getattr(QuasiSequenceOrder, attribute)
        else:
            from propy import AAIndex

            try:
                matrix = AAIndex.GetAAIndex23(property_name, path=self._aaindex_path)
            except Exception as error:  # noqa: BLE001 - propy raises bare exceptions
                raise DescriptorSetError(
                    f"Could not load AAIndex2/3 distance matrix {property_name!r} "
                    f"from {self._aaindex_path}"
                ) from error
            if not matrix:
                raise DescriptorSetError(
                    f"AAIndex2/3 matrix {property_name!r} loaded empty from {self._aaindex_path}"
                )
        self._matrices[property_name] = matrix
        return matrix

    def aa_property(self, property_name: str) -> dict:
        if property_name in self._properties:
            return self._properties[property_name]
        from propy import AAIndex

        try:
            values = AAIndex.GetAAIndex1(property_name, path=self._aaindex_path)
        except Exception as error:  # noqa: BLE001
            raise DescriptorSetError(
                f"Could not load AAIndex1 property {property_name!r} from {self._aaindex_path}"
            ) from error
        if not values:
            raise DescriptorSetError(
                f"AAIndex1 property {property_name!r} loaded empty from {self._aaindex_path}"
            )
        self._properties[property_name] = values
        return values


def _require_propy():
    try:
        from propy import ProCheck  # noqa: F401
        from propy.PyPro import GetProDes  # noqa: F401
    except Exception as error:  # noqa: BLE001
        raise DescriptorSetError(
            "Could not import ProPy. Install propy3 before computing QSAR descriptors."
        ) from error


def _lookup(table: Mapping[str, Any], key: str, *, call: str, sequence: str) -> float:
    if key not in table:
        raise DescriptorSetError(
            f"ProPy {call} did not return {key!r} for sequence {sequence!r} "
            f"(length {len(sequence)}); available keys include "
            f"{sorted(table)[:6]}..."
        )
    return float(table[key])


def compute_descriptor_row(
    sequence: str,
    peptide_id: str,
    descriptor_set: DescriptorSet,
    cache: _PropertyCache,
) -> dict[str, Any]:
    """Compute one descriptor set for one sequence. Never silently zero-fills."""
    from propy import ProCheck
    from propy.PyPro import GetProDes

    sequence = str(sequence).strip().upper()
    if ProCheck.ProteinCheck(sequence) == 0:
        raise DescriptorSetError(f"ProPy rejected sequence {peptide_id!r}: {sequence!r}")

    minimum = descriptor_set.min_sequence_length()
    if len(sequence) < minimum:
        raise DescriptorSetError(
            f"Sequence {peptide_id!r} has length {len(sequence)}, but descriptor set "
            f"{descriptor_set.name!r} needs at least {minimum} residues "
            f"(paac_lamda={descriptor_set.paac_lamda})."
        )

    descriptor = GetProDes(sequence)
    length = len(sequence)
    families = {spec.family for spec in descriptor_set.specs}

    # Compute each ProPy block at most once per sequence.
    dpc = descriptor.GetDPComp() if {"dipeptide"} & families else {}
    aac = descriptor.GetAAComp() if {"aa"} & families else {}
    ctd = descriptor.GetCTD() if {"ctd"} & families else {}
    paac: dict = {}
    if "paac" in families:
        paac = descriptor.GetPAAC(
            lamda=descriptor_set.paac_lamda, weight=descriptor_set.paac_weight
        )
    if any(spec.propy_key and spec.propy_key.startswith("APAAC") for spec in descriptor_set.specs):
        paac = {
            **paac,
            **descriptor.GetAPAAC(
                lamda=descriptor_set.paac_lamda, weight=descriptor_set.paac_weight
            ),
        }

    qso_tables: dict[str, dict] = {}
    socn_tables: dict[str, dict] = {}
    autocorr_tables: dict[tuple[str, str], dict] = {}
    for spec in descriptor_set.specs:
        prop = spec.property_name
        if spec.family == "qso" and prop not in qso_tables:
            qso_tables[prop] = descriptor.GetQSOp(
                maxlag=descriptor_set.nlag,
                weight=descriptor_set.qso_weight,
                distancematrix=cache.distance_matrix(prop),
            )
        elif spec.family == "socn" and prop not in socn_tables:
            socn_tables[prop] = descriptor.GetSOCNp(
                maxlag=descriptor_set.nlag,
                distancematrix=cache.distance_matrix(prop),
            )
        elif spec.family in ("moreau_broto", "moran", "geary"):
            key = (spec.family, prop)
            if key not in autocorr_tables:
                getter = {
                    "moreau_broto": descriptor.GetMoreauBrotoAutop,
                    "moran": descriptor.GetMoranAutop,
                    "geary": descriptor.GetGearyAutop,
                }[spec.family]
                autocorr_tables[key] = getter(
                    AAP=cache.aa_property(prop), AAPName="p"
                )

    row: dict[str, Any] = {"peptide_id": str(peptide_id), "sequence": sequence}
    for spec in descriptor_set.specs:
        if spec.family == "trivial":
            value = float(sum(CHARGE_DICT.get(residue, 0) for residue in sequence))

        elif spec.family == "pairwise":
            first, second = spec.residues
            n_first = sequence.count(first)
            n_second = sequence.count(second)
            value = 0.0 if n_first == 0 else n_first / (n_first + n_second)

        elif spec.family == "dipeptide":
            raw = _lookup(dpc, spec.propy_key, call="GetDPComp", sequence=sequence)
            # descripGen_12 wrote dipeptide composition at two decimals; keeping
            # that rounding makes columns byte-comparable with the SVM lineage.
            value = round(raw, 2) if descriptor_set.legacy_dpc_rounding else raw

        elif spec.family == "aa":
            value = _lookup(aac, spec.propy_key, call="GetAAComp", sequence=sequence)

        elif spec.family == "ctd":
            value = _lookup(ctd, spec.propy_key, call="GetCTD", sequence=sequence)

        elif spec.family == "paac":
            value = _lookup(paac, spec.propy_key, call="GetPAAC", sequence=sequence)

        elif spec.family == "qso":
            value = _lookup(
                qso_tables[spec.property_name], spec.propy_key, call="GetQSOp", sequence=sequence
            )

        elif spec.family == "socn":
            raw = _lookup(
                socn_tables[spec.property_name],
                spec.propy_key,
                call="GetSOCNp",
                sequence=sequence,
            )
            # Length-normalised exactly as descripGen_12 does.
            value = 0.0 if spec.lag > (length - 1) else raw / float(length - spec.lag)

        elif spec.family in ("moreau_broto", "moran", "geary"):
            value = _lookup(
                autocorr_tables[(spec.family, spec.property_name)],
                spec.propy_key,
                call=f"Get{spec.family}Autop",
                sequence=sequence,
            )

        else:  # pragma: no cover - parse_descriptor gates this
            raise DescriptorSetError(f"No computation registered for family {spec.family!r}")

        row[spec.name] = float(value)

    return row


def compute_descriptor_table(
    sequences: Sequence[str],
    peptide_ids: Sequence[str],
    descriptor_set: DescriptorSet,
    *,
    progress_every: int = 100,
) -> pd.DataFrame:
    """Compute ``descriptor_set`` for every sequence, in input order."""
    if len(sequences) != len(peptide_ids):
        raise DescriptorSetError(
            f"Got {len(sequences)} sequences for {len(peptide_ids)} ids"
        )
    if not sequences:
        return pd.DataFrame(columns=["peptide_id", "sequence", *descriptor_set.columns])

    _require_propy()
    cache = _PropertyCache()
    rows = []
    total = len(sequences)
    for index, (sequence, peptide_id) in enumerate(zip(sequences, peptide_ids)):
        if progress_every and (index + 1) % progress_every == 0:
            print(f"   Processed {index + 1}/{total}...")
        rows.append(compute_descriptor_row(sequence, peptide_id, descriptor_set, cache))
    return pd.DataFrame(rows, columns=["peptide_id", "sequence", *descriptor_set.columns])


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def format_descriptor_set(descriptor_set: DescriptorSet) -> str:
    """Human-readable breakdown, written to stdout and to the run log."""
    lines = [
        f"QSAR descriptor set: {descriptor_set.name} ({len(descriptor_set)} descriptors)",
        f"  source: {descriptor_set.source}",
    ]
    if descriptor_set.description:
        lines.append(f"  description: {descriptor_set.description}")
    if descriptor_set.selected_on:
        lines.append(f"  selected on: {descriptor_set.selected_on}")
    lines.append(
        f"  params: nlag={descriptor_set.nlag} qso_weight={descriptor_set.qso_weight} "
        f"paac_lamda={descriptor_set.paac_lamda} paac_weight={descriptor_set.paac_weight} "
        f"legacy_dpc_rounding={descriptor_set.legacy_dpc_rounding}"
    )
    for family, names in descriptor_set.families().items():
        label = FAMILY_LABELS.get(family, family)
        lines.append(f"  {label} ({len(names)}): {', '.join(names)}")
    return "\n".join(lines)


def write_descriptor_set_log(path: Path | str, descriptor_set: DescriptorSet, **extra: Any) -> Path:
    """Write the manifest of what was computed next to the artifacts it describes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = descriptor_set.to_manifest()
    payload.update(extra)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect a QSAR descriptor set, or compute it for sequences."
    )
    parser.add_argument(
        "descriptor_set",
        nargs="?",
        default=None,
        help="Descriptor set name or path (default: the repo default set)",
    )
    parser.add_argument("--sequence", action="append", default=None, help="Sequence to compute")
    parser.add_argument("--csv", default=None, help="CSV with id,sequence to compute")
    parser.add_argument("--out", default=None, help="Write computed descriptors here")
    args = parser.parse_args()

    descriptor_set = load_descriptor_set(args.descriptor_set)
    print(format_descriptor_set(descriptor_set))

    sequences: list[str] = list(args.sequence or [])
    ids = [f"seq_{i + 1}" for i in range(len(sequences))]
    if args.csv:
        frame = pd.read_csv(args.csv)
        sequences = frame["sequence"].astype(str).tolist()
        ids = frame["id"].astype(str).tolist()
    if not sequences:
        return

    # The data pipeline drops non-standard residues before this step
    # (``prepare_input`` / ``select_folded_records``); mirror that here so the
    # CLI can be pointed straight at a raw dataset CSV.
    keep = [
        index
        for index, sequence in enumerate(sequences)
        if set(str(sequence).strip().upper()) <= set(AA20)
    ]
    skipped = len(sequences) - len(keep)
    if skipped:
        print(f"  skipping {skipped} sequence(s) with non-standard residues")
    sequences = [sequences[index] for index in keep]
    ids = [ids[index] for index in keep]

    table = compute_descriptor_table(sequences, ids, descriptor_set)
    if args.out:
        table.to_csv(args.out, index=False)
        print(f"Wrote {args.out}")
    else:
        print(table.to_string(index=False))


if __name__ == "__main__":
    _cli()
