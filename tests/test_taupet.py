"""Tests on synthetic folders only; no cohort data is touched."""

from pathlib import Path

import pandas as pd

from taupet.tables import compare_with_csvs, link_to_scans, match_ids
from taupet.inventory import build_scan_table, dk_csv_variant
from taupet.reporting import ID_LEAK_PATTERN, mask_ids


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
