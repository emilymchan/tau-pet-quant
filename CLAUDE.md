# tau-pet-quant

Registration-free regional tau PET (flortaucipir / AV-1451) quantification. A model reads a
lightly harmonised PET volume (no MRI, no nonlinear registration, no skull-strip, no PVC at
inference) and outputs regional SUVRs; the paper's weight rests on agreement in
**annualised longitudinal change** with the MRI-based pipeline. Trained on ADNI, external test on A4.
Handover matters: harmonisation, splits, plan and evaluation must all be reproducible from here.

## Private notes (outside this public repository)
Data facts, results, decisions and cluster details are kept in the private derived folder:
@/lustre/groups/iml/projects/emily/tau-pet-quant/derived/docs/project_notes.md
Status, findings, decisions and next steps: `/lustre/groups/iml/projects/emily/tau-pet-quant/derived/docs/findings.md`.
Read it at the start of a session; update it there, never in this repository.

## Data-handling rules (this repository is public)
- **Never put a real participant ID or scan date in this repository**, in any form: code, tests,
  docs, notebooks, commit messages. Example IDs must be obviously fake (`sub-9999`,
  `ses-2000-01-01`). A pre-commit hook blocks commits containing real IDs.
- No results, counts, clinical values, images or per-subject outputs in the repository: they go
  to the private derived folder. Notebooks are stored without outputs (git filter).
- After cloning, run `scripts/setup_git_safety.sh` once (enables the hook and the notebook filter).
- Notebooks print aggregates only. IDs appear as `sub-X`/`sub_X` and `ses-YYYY-MM-DD`/
  `ses_YYYY_MM_DD`; mask both (`taupet.reporting`).
- A4 is **external test only**. Splits are **by participant** everywhere. Anything fitted or chosen
  from data (thresholds, intensity scaling, hyperparameters) uses ADNI training/validation only.

## Harmonisation (the only preprocessing — keep it PET-only)
1. Resample to 1.5 mm isotropic through each file's affine.
2. Crop/pad to a 240×240×192 mm box (160×160×128 voxels): centred left-right and front-back on the
   head, top 20 mm above the top of the head, about 172 mm below it (room for the cerebellum, the
   reference region). No depth cut. Augmentation: vertical shifts about ±10 mm only.
3. Per-scan intensity scaling: divide by the head median.

## Code conventions
- Conda env `tau-quant`; package `taupet` in `src/`, installed with `pip install -e .`; tests with
  `python -m pytest`, run as a batch job (`scripts/run_tests.sh`), never on the login node.
- Exploration in `notebooks/NN_name.ipynb`; anything reused moves into a package under `src/`
  with tests. Aim for production-quality code: type hints, small pure functions, explicit config.
- Don't generate more than a step needs. Delete only true duplicates and superseded code.
- Exploration notebooks are reference material: keep sections the user may look up again. Cache
  slow ones instead of removing them; ask first.
- Tests for the behaviour that matters (ID safety, scan table, linking), not one per helper.
- The user is using this project to learn (Claude Code, production code, longitudinal analysis,
  foundation models): explain the *why* behind non-obvious choices, briefly.
