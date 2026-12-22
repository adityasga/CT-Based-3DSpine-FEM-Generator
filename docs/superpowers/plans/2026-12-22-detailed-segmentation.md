# Detailed Segmentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `run_pipeline.py detail` adds endplates, discs and CT-guided cortical/trabecular labels to any whole-bone segmentation, with four kinds of quality assessment.

**Architecture:** Small numpy/scipy modules, each a pure function set over arrays in one isotropic RAS grid, joined by `detail_pipeline.py`. Tests use the analytic phantom, whose true geometry is known.

**Tech Stack:** Python 3.11+, numpy, scipy, scikit-image, nibabel, pyvista, pandas, pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-detailed-segmentation-design.md`

## Global Constraints
- No new runtime dependencies. Label IDs stay those of `labels_specs.py`; discs are 100 + upper vertebra ID.
- Tissue codes: 1 cortical, 2 trabecular, 3 superior endplate, 4 inferior endplate, 5 disc.
- Isotropic spacing default 0.8 mm; HU window [-200, 1500]; fallback cortex 1.0 mm.
- Existing commands' behaviour is unchanged.

## Review Focus
- Vertebra cut by the scan edge: flagged, not measured as if whole.
- Body-only label maps (`vbsegm2step`): no arch to remove, endplates still found.
- Sacrum labelled without S1, or with S1 as a separate ID: same S1 endplate.
- A level missing from the labels: other levels are still processed, no disc across the gap.
- Oblique / non-RAS / anisotropic CT: angles are in patient space.

## Tasks
Each task: write the test, see it fail, implement, see it pass, commit.

### Task 1: phantom (`phantom.py`, `tests/conftest.py`)
`make_phantom(spec: PhantomSpec) -> Phantom(ct_img, label_img, truth)`; truth holds endplate normals/centres, thickness per bone, disc masks' heights.
- [ ] test: whole-bone label IDs present; HU of cortex/trabecular/soft tissue recovered in thick regions.

### Task 2: preprocessing + smoothing (`preprocess.py`, `smoothing.py`)
`preprocess_case(ct_img, label_img, spacing, window) -> Volume(hu, norm, labels, affine, spacing, source_spacing)`; `clean_labels(labels, affine, ids) -> (labels, log)`; `laplacian_smooth(v, f, iterations, lamb, max_move) -> v`.
- [ ] tests: isotropic RAS affine from an oblique LPS input; window maps to 0/1; islands removed, holes filled; sphere volume change < 0.1 % and roughness falls.

### Task 3: vertebral bodies (`vertebral_body.py`)
`vertebra_frames(vol) -> {id: Frame(center, up, anterior, left)}`; `body_mask(vol, id, frame) -> mask`.
- [ ] tests: body Dice vs phantom >= 0.93; frame axis within 5 deg; body-only labels pass through.

### Task 4: endplates + discs (`endplates.py`)
`find_endplates(vol, bodies, frames) -> {(id, "superior"|"inferior"): Endplate}`; `segment_discs(vol, endplates) -> labels`; `alignment(endplates) -> rows`.
- [ ] tests: tilt error <= 1.5 deg, centre error <= 0.8 mm; disc height error <= 0.8 mm; missing level gives no disc across the gap; S1 ID split gives the same plane.

### Task 5: cortex (`cortical.py`)
`cortical_density(...)`, `fit_thickness(...) -> ThicknessMap`, `tissue_labels(...)`.
- [ ] tests: thickness recovered at 0.5, 1.0, 2.0 mm within 0.25 mm median; flat (no-cortex) profile falls back.

### Task 6: quality (`detail_quality.py`)
`intrinsic_checks`, `repeatability`, `phantom_scores`, `compare_details`.
- [ ] tests: a deliberately broken segmentation fails the matching check; identical inputs give zero spread.

### Task 7: pipeline, CLI, report, docs (`detail_pipeline.py`, `cmd_functions.py`, `run_pipeline.py`, `report.py`, README, reference)
`detail_all(out, methods, cases, params, workers, overwrite, repeats)`; commands `detail` and `phantom`; `evaluate` shows a detail section when results exist.
- [ ] tests: CLI end to end on a phantom case; second run resumes; report contains the section.
- [ ] run on a real CTSpinoPelvic1K case and inspect the overlays.
