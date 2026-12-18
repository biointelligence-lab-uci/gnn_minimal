#!/usr/bin/env python3
"""
Checks for the QSAR descriptor-set machinery.

Runs standalone (``python tests/test_descriptor_sets.py``) and under pytest.
The ProPy-backed checks are skipped when propy3 is not importable, so the
parsing checks still run in a bare environment.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.extra_feature_scaler import partition_feature_blocks
from pipeline.descriptor_sets import (
    DescriptorSetError,
    descriptor_set_from_columns,
    load_descriptor_set,
    parse_descriptor,
)

# A 30-mer, long enough for every lag the default sets ask for.
SEQUENCE = "GLFDIVKKIAGHIVSSIKKWWKLAGHIVSS"


def test_parse_descriptor_families() -> None:
    cases = {
        "netCharge": ("trivial", None, None),
        "AI": ("dipeptide", "AI", None),
        "L": ("aa", "L", None),
        "_ChargeD1100": ("ctd", "_ChargeD1100", None),
        "pcMK": ("pairwise", None, None),
        "PAAC22": ("paac", "PAAC22", None),
        "tau4_GRAR740104": ("socn", "tau4", "GRAR740104"),
        "QSO25_SchneiderWrede": ("qso", "QSO25", "SchneiderWrede"),
        "MoreauBrotoAutop21_CHAM810101": (
            "moreau_broto",
            "MoreauBrotoAutop21",
            "CHAM810101",
        ),
    }
    for name, (family, propy_key, prop) in cases.items():
        spec = parse_descriptor(name)
        assert spec.family == family, (name, spec.family, family)
        if propy_key is not None:
            assert spec.propy_key == propy_key, (name, spec.propy_key)
        if prop is not None:
            assert spec.property_name == prop, (name, spec.property_name)

    assert parse_descriptor("pcMK").residues == ("M", "K")
    assert parse_descriptor("tau4_GRAR740104").lag == 4


def test_parse_descriptor_rejects_unknown() -> None:
    for bad in ["", "not a descriptor", "QSOxx_GRAR740104", "ZZ", "pcMZ"]:
        try:
            parse_descriptor(bad)
        except DescriptorSetError:
            continue
        raise AssertionError(f"expected {bad!r} to be rejected")


def test_set_files_load_and_have_expected_size() -> None:
    default = load_descriptor_set("qsar38_v2")
    assert len(default) == 38, len(default)
    assert len(set(default.columns)) == 38
    counts = {family: len(names) for family, names in default.families().items()}
    assert counts == {
        "dipeptide": 14,
        "ctd": 8,
        "qso": 5,
        "pairwise": 4,
        "moreau_broto": 2,
        "paac": 2,
        "socn": 2,
        "trivial": 1,
    }, counts
    # The set file is the pipeline default.
    assert load_descriptor_set().name == default.name

    legacy = load_descriptor_set("qsar12_legacy")
    assert len(legacy) == 12, len(legacy)
    # The legacy columns must keep matching the back-compat list in pipeline.qsar.
    from pipeline.qsar import QSAR_COLUMNS

    assert list(legacy.columns) == QSAR_COLUMNS


def test_duplicate_and_reserved_columns_rejected() -> None:
    for columns in (["netCharge", "netCharge"], ["netCharge", "sequence"]):
        try:
            descriptor_set_from_columns(columns)
        except DescriptorSetError:
            continue
        raise AssertionError(f"expected {columns!r} to be rejected")


def test_descriptor_columns_are_not_misfiled_as_esm2() -> None:
    """Every descriptor must land in the QSAR block, not the ESM2 block."""
    columns = list(load_descriptor_set("qsar38_v2").columns)
    geo, qsar, esm = partition_feature_blocks(columns)
    assert geo == [] and esm == [], (geo, esm)
    assert qsar == columns

    mixed = columns + ["length", "total_sasa", "esm2_dim_0", "esm2_dim_1"]
    geo, qsar, esm = partition_feature_blocks(mixed)
    assert geo == ["total_sasa", "length"] or set(geo) == {"length", "total_sasa"}
    assert esm == ["esm2_dim_0", "esm2_dim_1"]
    assert qsar == columns


def _propy_available() -> bool:
    try:
        import propy  # noqa: F401
        from propy.PyPro import GetProDes  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def test_compute_every_descriptor() -> None:
    if not _propy_available():
        print("  (skipped: propy3 not importable)")
        return
    from pipeline.descriptor_sets import compute_descriptor_table

    descriptor_set = load_descriptor_set("qsar38_v2")
    table = compute_descriptor_table([SEQUENCE], ["probe"], descriptor_set, progress_every=0)
    assert len(table) == 1
    assert list(table.columns) == ["peptide_id", "sequence", *descriptor_set.columns]
    assert not table[list(descriptor_set.columns)].isna().any().any()

    row = table.iloc[0]
    # netCharge: K x5, R x0, H x2, D x1, E x0 -> 5 + 2 - 1 = 6
    expected_charge = (
        SEQUENCE.count("K") + SEQUENCE.count("R") + SEQUENCE.count("H")
        - SEQUENCE.count("D") - SEQUENCE.count("E")
    )
    assert expected_charge == 6
    assert row["netCharge"] == float(expected_charge), row["netCharge"]
    # pcMK: no M, so the convention is 0 rather than a division by zero.
    assert row["pcMK"] == 0.0
    # tau is normalised by (L - lag), so it stays a per-pair average.
    assert row["tau2_GRAR740104"] > 0


def test_missing_property_is_an_error_not_a_zero() -> None:
    if not _propy_available():
        print("  (skipped: propy3 not importable)")
        return
    from pipeline.descriptor_sets import compute_descriptor_table

    bogus = descriptor_set_from_columns(["tau2_NOTAREALINDEX"], name="bogus")
    try:
        compute_descriptor_table([SEQUENCE], ["probe"], bogus, progress_every=0)
    except DescriptorSetError:
        return
    raise AssertionError("an unknown AAIndex property should raise, not zero-fill")


def test_short_sequence_is_rejected_for_paac() -> None:
    if not _propy_available():
        print("  (skipped: propy3 not importable)")
        return
    from pipeline.descriptor_sets import compute_descriptor_table

    descriptor_set = load_descriptor_set("qsar38_v2")
    assert descriptor_set.min_sequence_length() == descriptor_set.paac_lamda + 1
    try:
        compute_descriptor_table(["GLFDIV"], ["short"], descriptor_set, progress_every=0)
    except DescriptorSetError:
        return
    raise AssertionError("a sequence shorter than paac_lamda + 1 should raise")


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
        except Exception as error:  # noqa: BLE001
            failures += 1
            print(f"FAIL {test.__name__}: {type(error).__name__}: {error}")
        else:
            print(f"ok   {test.__name__}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
