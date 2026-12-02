"""Tests on synthetic folders only; no cohort data is touched."""

from pathlib import Path

import numpy as np
import pandas as pd

from taupet.inventory import build_scan_table, dk_csv_variant
from taupet.positivity import a4_groups, matched_threshold, mixture_threshold, reference_threshold
from taupet.reporting import ID_LEAK_PATTERN, mask_ids
from taupet.splits import assign_split
from taupet.tables import compare_with_csvs, link_to_scans, match_ids
from taupet.targets import COMPOSITES, add_composites, build_targets


def test_mask_ids_covers_both_spellings():
    text = "label_INFCER/ROI_sub_9999_ses_2000_01_01.csv sub-B123_ses-2001-01-01"
    masked = mask_ids(text)
    assert masked == "label_INFCER/ROI_{sub}_{ses}.csv {sub}_{ses}"
    assert not ID_LEAK_PATTERN.search(masked)


def _make_scan(root: Path, sid: str, day: str, complete: bool = True) -> Path:
    scan = root / f"sub-{sid}" / "pet-AV1451" / f"ses-{day}"
    (scan / "label_INFCER").mkdir(parents=True)
    stem = f"sub-{sid}_ses-{day}_pet-AV1451"
    (scan / f"{stem}.nii").touch()
    (scan / f"{stem}.nii.gz").touch()
    if complete:
        (scan / f"{stem}_flirtT1reg_INFCER_SUVR.nii.gz").touch()
        (scan / f"w{stem}_flirtT1reg_INFCER_SUVR.nii.gz").touch()
        (scan / "label_INFCER" / f"ROI_aparc_DK40_SUVR_{stem}_flirtT1reg_IN.csv").touch()
    return scan


def test_build_scan_table(tmp_path):
    _make_scan(tmp_path, "LEARNB01", "2001-01-01")
    _make_scan(tmp_path, "LEARNB01", "2002-08-11", complete=False)
    table = build_scan_table("A4", root=tmp_path, read_header=False)
    assert list(table["usable"]) == [True, False]
    assert list(table["n_raw_files"]) == [2, 2]
    assert table["raw_path"].str.endswith(".nii.gz").all()
    assert table.loc[0, "dk_csv_variant"] == "IN"
    assert dk_csv_variant(Path("ROI_aparc_DK40_SUVR_sub_B01_ses_2001_01_01.csv")) == "unknown"
    assert table.loc[0, "subject"] == "LEARNB01"


def test_match_ids_exact_and_suffix():
    mapping = match_ids(["B01", "B02", "B03"], ["B01", "LEARNB02", "X"])
    assert mapping == {"B01": "B01", "B02": "LEARNB02"}


def test_link_to_scans():
    scans = pd.DataFrame({
        "subject": ["LEARNB02", "LEARNB02"],
        "session_date": pd.to_datetime(["2001-01-01", "2002-08-11"]),
        "scan_dir": ["s1", "s2"],
    })
    tau = pd.DataFrame({
        "ID": ["B02", "B02", "B09"],
        "EXAMDATE_tau": pd.to_datetime(["2001-01-01", "2003-01-01", "2001-01-01"]),
    })
    linked = link_to_scans(tau, scans)
    assert list(linked["link_method"]) == ["exact date", "date not found", "no scan folder"]
    assert linked.loc[0, "scan_dir"] == "s1"


def test_compare_with_csvs_skips_empty_regions(tmp_path):
    csv = tmp_path / "dk.csv"
    csv.write_text("names,lentorhinal,rentorhinal,lcorpuscallosum\nx,1.1,1.3,1.0\n")
    linked = pd.DataFrame({
        "scan_dir": ["s1"],
        "tau.SUVR.DK.lentorhinal": [1.1],
        "tau.SUVR.DK.rentorhinal": [1.5],
        "tau.SUVR.DK.lcorpuscallosum": [None],  # empty in the table, as in ADNI
    })
    result = compare_with_csvs(linked, pd.DataFrame({"scan_dir": ["s1"], "dk_csv": [str(csv)]}))
    assert result.loc[0, "n_regions"] == 2
    assert abs(result.loc[0, "max_diff"] - 0.2) < 1e-9


def test_composites_match_pipeline_definitions_with_braak3_fixed():
    sizes = {name: len(set(regions)) for name, regions in COMPOSITES.items()}
    assert sizes == {"braak1": 2, "braak3": 6, "braak4": 16, "braak5": 34, "braak6": 10,
                     "braak34": 22, "braak56": 44, "temporal_meta": 8}
    assert {"lfusiform", "rfusiform"} <= set(COMPOSITES["braak3"])
    frame = pd.DataFrame({r: [1.0] for r in set().union(*COMPOSITES.values())}).assign(lfusiform=4.0)
    assert add_composites(frame).loc[0, "braak3"] == 1.5  # (4 + 5 x 1) / 6


def test_build_targets_flags(tmp_path, monkeypatch):
    import nibabel as nib
    import numpy as np

    import taupet.config
    import taupet.tables

    monkeypatch.setenv("TAUPET_DERIVED_DIR", str(tmp_path))
    monkeypatch.setitem(taupet.config.COHORT_ROOTS, "ADNI", tmp_path / "ADNI")
    monkeypatch.setattr(taupet.tables, "ADNI_TABLE", tmp_path / "table.xlsx")
    regions = sorted(set().union(*COMPOSITES.values()))
    rows = []
    for k, (gap, table_offset) in enumerate([(0.1, 0.0), (1.5, 0.0), (0.2, 0.5)]):  # ok, T1 gap, mismatch
        scan = _make_scan(tmp_path / "ADNI", f"00{k}", "2018-01-01")
        for path in scan.glob("*.nii.gz"):
            nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), path)
        csv = next(scan.glob("label_INFCER/*.csv"))
        csv.write_text("names," + ",".join(regions) + "\nx," + ",".join(["1.0"] * len(regions)) + "\n")
        rows.append({"ID": f"00{k}", "EXAMDATE_tau": "2018-01-01", "time.betw.tau.vs.anat.in.yrs": gap, "tau.SUVR.Schaefer200.global": 1.1,
                     **{f"tau.SUVR.DK.{r}": 1.0 + table_offset for r in regions}})
    pd.DataFrame(rows).to_excel(tmp_path / "table.xlsx", index=False)

    targets = build_targets("ADNI")
    assert list(targets["t1_gap_over_1y"]) == [False, True, False]
    assert list(targets["csv_mismatch"]) == [False, False, True]
    assert list(targets["include"]) == [True, False, False]
    assert targets.loc[0, "braak3"] == 1.0


def test_assign_split_is_stratified_and_reproducible():
    strata = pd.Series(["a"] * 100 + ["b"] * 50, index=[f"P{i}" for i in range(150)])
    split = assign_split(strata)
    assert split.index.is_unique and set(split.index) == set(strata.index)
    assert split.value_counts().to_dict() == {"train": 105, "test": 30, "validation": 15}
    assert (split[strata == "b"].value_counts() == pd.Series({"train": 35, "test": 10, "validation": 5})).all()
    assert split.equals(assign_split(strata))


def test_csv_tables_keep_ids_dates_and_flags(tmp_path, monkeypatch):
    from taupet.config import cached_table

    monkeypatch.setenv("TAUPET_DERIVED_DIR", str(tmp_path))
    table = pd.DataFrame({"ID": ["0021"], "scan_date": pd.to_datetime(["2018-01-01"]), "include": [True]})
    loaded = cached_table("t.csv", lambda: table)
    assert loaded.loc[0, "ID"] == "0021"
    assert loaded["scan_date"].dtype.kind == "M" and loaded["include"].dtype == bool


def test_a4_groups():
    rows = [("A", 1.1), ("A", 1.2), ("B", 1.1), ("B", 1.4), ("C", 1.5), ("C", 1.6), ("D", 1.0)]
    targets = pd.DataFrame(rows, columns=["ID", "schaefer_global"]).assign(
        scan_date=lambda t: pd.to_datetime("2018-01-01") + pd.to_timedelta(t.groupby("ID").cumcount() * 365, "D"),
        include=True)
    assert a4_groups(targets, 1.3, "schaefer_global").to_dict() == {"A": "stable negative", "B": "converter",
                                            "C": "positive at baseline", "D": "single scan"}


def test_thresholds_on_clear_data():
    rng = np.random.default_rng(0)
    low, high = rng.normal(1.1, 0.05, 500), rng.normal(1.8, 0.1, 200)
    values = pd.Series(np.concatenate([low, high]))
    assert 1.15 < reference_threshold(pd.Series(low)) < 1.25
    assert 1.2 < mixture_threshold(values) < 1.6
    positive = values > 1.45
    assert ((values >= matched_threshold(values, positive)) == positive).all()
