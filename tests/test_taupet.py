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


def test_assign_folds_is_balanced_and_stratified():
    from taupet.splits import assign_folds

    strata = pd.Series(["a"] * 23 + ["b"] * 11, index=[f"p{i}" for i in range(34)])
    folds = assign_folds(strata)
    assert folds.index.is_unique and set(folds.index) == set(strata.index)
    assert folds.value_counts().max() - folds.value_counts().min() <= 1  # 34 people: 7,7,7,7,6
    assert folds[strata == "b"].value_counts().max() <= 3  # 11 of stratum b spread over 5 folds
    assert folds.equals(assign_folds(strata))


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


def test_harmonise_centres_orients_and_scales(tmp_path):
    import nibabel as nib

    from taupet.harmonise import BOX_SHAPE, TOP_MARGIN_MM, harmonise

    # LAS image on a 2 mm grid with a spherical "head" off-centre at (20, -10, 5) mm, a long
    # "neck" below it (as in many A4 scans), and a brighter marker on the head's left side.
    shape, affine = (100, 100, 130), np.diag([-2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [100.0, -100.0, -200.0]
    ijk = np.indices(shape).reshape(3, -1).T
    xyz = nib.affines.apply_affine(affine, ijk)
    in_head = np.linalg.norm(xyz - [20, -10, 5], axis=1) < 40
    in_neck = (np.linalg.norm(xyz[:, :2] - [20, -10], axis=1) < 15) & (xyz[:, 2] < -30)
    data = np.where(in_head | in_neck, 1000.0, 0.0)
    data[in_head & (xyz[:, 0] < 20 - 25)] = 3000.0
    path = tmp_path / "pet.nii.gz"
    nib.save(nib.Nifti1Image(data.reshape(shape).astype(np.float32), affine), path)

    volume, _ = harmonise(path)
    assert volume.shape == BOX_SHAPE
    tissue = np.argwhere(volume > 0.5)
    assert np.allclose(tissue[:, :2].mean(axis=0), (np.array(BOX_SHAPE[:2]) - 1) / 2, atol=1.5)
    top_k = BOX_SHAPE[2] - 1 - TOP_MARGIN_MM / 1.5
    assert abs(tissue[:, 2].max() - top_k) <= 1  # top of the head just below the box top
    head_voxels = (volume > 0.5).sum() * 1.5**3 / 1000  # ml of tissue in the box
    assert head_voxels > 0.95 * 4 / 3 * np.pi * 40**3 / 1000  # whole head inside, despite the neck
    marker_i = np.argwhere(volume > 2).mean(axis=0)[0]
    assert marker_i < (BOX_SHAPE[0] - 1) / 2  # left side stays at low i in RAS
    assert abs(np.median(volume[volume > 0.1]) - 1) < 0.05


def test_rigid_transform_shifts_and_rotates_in_mm():
    import torch

    from taupet.data import rigid_transform

    volume = torch.zeros(1, 1, 21, 21, 15)
    volume[0, 0, 10 + 6, 10, 7] = 1.0  # marker 6 voxels (9 mm) along +x from the centre
    no_change = rigid_transform(volume, torch.zeros(1, 3), torch.zeros(1, 3))
    assert torch.allclose(no_change, volume, atol=1e-5)

    def marker(out):
        return [int(i) for i in torch.nonzero(out[0, 0] > 0.5)[0]]

    assert marker(rigid_transform(volume, torch.zeros(1, 3), torch.tensor([[0.0, 0.0, 6.0]]))) == [16, 10, 11]
    assert marker(rigid_transform(volume, torch.zeros(1, 3), torch.tensor([[-4.5, 0.0, 0.0]]))) == [13, 10, 7]
    rotated = rigid_transform(volume, torch.tensor([[0.0, 0.0, 90.0]]), torch.zeros(1, 3))
    assert marker(rotated) == [10, 16, 7]  # +x turns into +y


def test_dataset_and_augment_shapes():
    import torch

    from taupet.data import ScanDataset, augment

    volumes = np.random.default_rng(0).random((3, 24, 24, 16)).astype(np.float16)
    dataset = ScanDataset(volumes, np.ones((3, 68)))
    scan, target = dataset[1]
    assert scan.shape == (1, 24, 24, 16) and scan.dtype == torch.float32 and target.shape == (68,)
    batch = torch.stack([dataset[i][0] for i in range(3)])
    out = augment(batch, torch.Generator().manual_seed(0))
    assert out.shape == batch.shape and torch.isfinite(out).all()


def test_model_outputs_and_validation_errors():
    import torch

    from taupet.data import REGIONS
    from taupet.models import ResNet18Regressor
    from taupet.training import validation_errors

    model = ResNet18Regressor(len(REGIONS), channels=(8, 16, 32, 64)).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 1, 32, 32, 24)).shape == (2, 68)
    true = np.random.default_rng(0).random((5, 68)) + 1
    assert validation_errors(true, true)["regions"] == 0
    errors = validation_errors(true + 0.1, true)
    assert abs(errors["regions"] - 0.1) < 1e-9 and abs(errors["braak3"] - 0.1) < 1e-9


def test_agreement_measures():
    from taupet.evaluation import agreement, annualised_change, positivity_agreement

    true = pd.Series(np.random.default_rng(0).normal(1.2, 0.1, 50))
    perfect = agreement(true, true)
    assert perfect["mae"] == 0 and abs(perfect["icc"] - 1) < 1e-9
    shifted = agreement(true + 0.1, true)
    assert abs(shifted["bias"] - 0.1) < 1e-9 and shifted["r"] > 0.999 and shifted["icc"] < 0.9
    assert positivity_agreement(true, true, threshold=1.2)["kappa"] == 1

    scans = pd.DataFrame({"ID": ["A", "A", "A", "B"], "x": [1.0, 1.1, 1.3, 2.0],
                          "scan_date": pd.to_datetime(["2018-01-01", "2019-01-01", "2020-01-01", "2018-01-01"])})
    change = annualised_change(scans, ["x"])
    assert len(change) == 1 and abs(change["x"].iloc[0] - 0.3 / (730 / 365.25)) < 1e-9


def test_bootstrap_resamples_participants():
    from taupet.evaluation import bootstrap

    ids = pd.Series(["A", "A", "B", "C"])
    draws = bootstrap(ids, lambda drawn: {"n": len(drawn), "has_A": "A" in drawn}, n_draws=50, seed=1)
    assert (draws["n"] == 3).all() and 0 < draws["has_A"].mean() < 1  # 3 participants, not 4 scans
    assert draws.equals(bootstrap(ids, lambda drawn: {"n": len(drawn), "has_A": "A" in drawn},
                                  n_draws=50, seed=1))


def test_checkpoint_restores_training_state(tmp_path):
    import pytest
    import torch

    from taupet.training import Config, load_checkpoint, save_checkpoint

    def setup():
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        return model, optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    def step(model, optimizer, scheduler):
        optimizer.zero_grad(set_to_none=True)  # as in training
        model(torch.randn(4, 3)).sum().backward()
        optimizer.step()
        scheduler.step()

    config, path = Config(run_name="x"), tmp_path / "last.pt"
    model, optimizer, scheduler = setup()
    step(model, optimizer, scheduler)
    save_checkpoint(path, model, optimizer, scheduler, config, epoch=1, best=0.5, history=[{"epoch": 1}])
    step(model, optimizer, scheduler)  # carry on after saving: the reference
    expected = [p.detach().clone() for p in model.parameters()]

    model, optimizer, scheduler = setup()  # a new job
    assert load_checkpoint(path, model, optimizer, scheduler, config) == (1, 0.5, [{"epoch": 1}])
    step(model, optimizer, scheduler)  # same random batch: the random state was restored too
    assert all(torch.equal(a, b) for a, b in zip(expected, model.parameters()))
    assert not path.with_suffix(".tmp").exists()

    with pytest.raises(SystemExit):  # different setting: refuse to mix two runs
        load_checkpoint(path, *setup(), Config(run_name="x", learning_rate=1.0))
    load_checkpoint(path, *setup(), Config(run_name="x", checkpoint_minutes=1))  # not part of the setting


def test_load_pretrained_matches_by_name_and_shape(tmp_path):
    import torch

    from taupet.models import ResNet18Regressor

    source = ResNet18Regressor(5, channels=(8, 16, 32, 64))
    state = {f"module.{k}": v for k, v in source.state_dict().items()}  # MedicalNet-style prefix
    state["module.conv_seg.weight"] = torch.zeros(3)  # a layer our network doesn't have
    torch.save({"state_dict": state}, tmp_path / "weights.pth")

    target = ResNet18Regressor(68, channels=(8, 16, 32, 64))  # different output layer
    loaded, total = target.load_pretrained(str(tmp_path / "weights.pth"))
    assert loaded == total - 2  # all but the head's weight and bias
    assert torch.equal(target.conv1.weight, source.conv1.weight)


def test_job_helpers(tmp_path, monkeypatch):
    import sys

    from taupet.jobs import log_to, remove_empty_results_folder

    empty, full = tmp_path / "a" / "results", tmp_path / "b" / "results"
    empty.mkdir(parents=True)
    full.mkdir(parents=True)
    (full / "keep.txt").write_text("x")
    for folder in (empty, full):
        monkeypatch.setattr(sys, "argv", ["script.py", str(folder)])
        remove_empty_results_folder()
    assert not empty.exists() and (full / "keep.txt").exists()  # only empty folders go

    monkeypatch.setattr(sys, "stdout", sys.stdout)  # restored after the test
    log_to(tmp_path / "run" / "train.log")
    print("epoch 1: done", flush=True)
    assert "epoch 1: done" in (tmp_path / "run" / "train.log").read_text()


def test_warmup_cosine_without_warmup_matches_cosine_annealing():
    from functools import partial

    import torch

    from taupet.training import warmup_cosine
    rates = []
    for make in (lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=50),
                 lambda o: torch.optim.lr_scheduler.LambdaLR(o, partial(warmup_cosine, warmup=0, total=50))):
        optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
        scheduler, seen = make(optimizer), []
        for _ in range(50):
            seen.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        rates.append(seen)
    assert np.allclose(rates[0], rates[1])
    warm = [warmup_cosine(step, warmup=10, total=50) for step in range(50)]
    assert np.isclose(warm[0], 0.1) and np.isclose(warm[9], 1.0) and warm[10] == 1.0 and warm[-1] < 0.01


def test_logged_change_agreement_matches_reported_measure():
    from taupet.data import REGIONS
    from taupet.evaluation import annualised_change
    from taupet.training import change_agreement, with_followup
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"ID": ["sub-9997", "sub-9999", "sub-9999", "sub-9998", "sub-9999", "sub-9998",
                                 "sub-9996", "sub-9996"],
                          "scan_date": pd.to_datetime(["2020-01-01", "2023-06-01", "2020-03-01", "2021-01-01",
                                                       "2021-09-01", "2019-05-01", "2018-01-01", "2022-02-01"])})
    assert [list(rows) for rows in with_followup(table)] == [[6, 7], [5, 3], [2, 4, 1]]
    true, predicted = rng.uniform(1, 2, (2, len(table), len(REGIONS)))
    reported = [annualised_change(add_composites(pd.DataFrame(v, columns=REGIONS)).assign(**table), ["temporal_meta"])
                for v in (predicted, true)]
    expected = np.corrcoef(reported[0]["temporal_meta"], reported[1]["temporal_meta"])[0, 1]
    assert np.isclose(change_agreement(predicted, true, table), expected)


def test_atlas_placed_like_a_scan_and_described_by_position(tmp_path):
    import nibabel as nib

    from taupet.atlas import describe, dk_label_ids, labels_in_box
    from taupet.harmonise import BOX_SHAPE, TOP_MARGIN_MM, VOXEL_MM, place_box
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[:3, 3] = -100  # 1 mm grid, 200 mm cube centred on 0
    grid = np.stack(np.meshgrid(*[np.arange(200) - 100] * 3, indexing="ij"), axis=-1)
    head = (np.linalg.norm(grid - [0, 10, 0], axis=-1) < 80).astype(np.float32)  # head centred at y = 10
    labels = np.zeros((200, 200, 200), dtype=np.int16)
    labels[95:105, 105:115, 165:175] = 1001  # cube centred at (-0.5, 9.5, 69.5) mm; head top z = 80
    labels[45:55, 105:115, 165:175] = 2001   # same cube 50 mm to the left
    in_box = labels_in_box(nib.Nifti1Image(labels, affine), nib.Nifti1Image(head, affine))
    # Box centred on the head (x 0, y 10); head top (as the rule finds it) TOP_MARGIN_MM below the box top
    top = place_box(head, affine)[2]
    found = (np.argwhere(in_box == 1001).mean(axis=0) - (np.array(BOX_SHAPE) - 1) / 2) * VOXEL_MM
    expected_z = (BOX_SHAPE[2] - 1) / 2 * VOXEL_MM - TOP_MARGIN_MM - top + 69.5
    assert np.allclose(found, [-0.5, -0.5, expected_z], atol=1.5)
    a, b = describe(in_box, [1001, 2001])
    assert a.shape == (128,) and np.abs(a - b).max() > 0.1  # different places, different descriptions
    assert np.allclose(describe(in_box, [1001])[0], a)
    lut = tmp_path / "lut.txt"
    lut.write_text("1000 ctx-lh-unknown 0 0 0 0\n1006 ctx-lh-entorhinal 1 1 1 0\n2035 ctx-rh-insula 1 1 1 0\n"
                   "11101 ctx_lh_G_and_S_frontomargin 1 1 1 0\n")
    assert dk_label_ids(lut) == {"lentorhinal": 1006, "rinsula": 2035}


def test_unions_join_touching_regions_weighted_by_volume():
    from taupet.atlas import sample_unions, touching
    labels = np.zeros((12, 4, 4), dtype=np.int32)
    labels[0:2], labels[2:5], labels[5:6], labels[9:11] = 1, 2, 3, 4  # chain 1-2-3; 4 apart
    near = touching(labels, [1, 2, 3, 4])
    assert near.tolist() == [[False, True, False, False], [True, False, True, False],
                             [False, True, False, False], [False, False, False, False]]
    weights = sample_unions(near, np.array([2.0, 3.0, 1.0, 2.0]), 200, np.random.default_rng(0), max_regions=3)
    assert np.allclose(weights.sum(axis=1), 1) and (weights[:, 3] == 0).all()
    members = {tuple(np.flatnonzero(row)) for row in weights}
    assert members == {(0, 1), (1, 2), (0, 1, 2)}  # touching sets only, 2-3 regions
    row = weights[[tuple(np.flatnonzero(r)) == (0, 1) for r in weights]][0]
    assert np.allclose(row[:2], [0.4, 0.6])  # volume-weighted


def test_predict_saves_spread_over_copies():
    import torch

    from taupet.data import REGIONS
    from taupet.evaluation import predict

    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LazyLinear(len(REGIONS))).eval()
    volumes = np.random.default_rng(0).random((3, 24, 24, 16)).astype(np.float16)
    mean, sd = np.ones(len(REGIONS)), np.full(len(REGIONS), 0.1)
    plain = predict(model, mean, sd, volumes, "cpu")
    averaged = predict(model, mean, sd, volumes, "cpu", copies=3)
    assert list(plain.columns) == REGIONS
    spread = averaged[[f"sd_{c}" for c in [*REGIONS, *COMPOSITES]]]
    assert len(averaged) == 3 and (spread.to_numpy() > 0).all()
    assert not np.allclose(averaged[REGIONS], plain[REGIONS])  # copies change the average
