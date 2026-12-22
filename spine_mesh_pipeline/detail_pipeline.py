"""Detailed segmentation of one case: whole-bone labels + CT -> endplates, discs, cortical / trabecular bone.

Results go to <out>/detail/<method>/<NNN_volume_id>/; see docs/PIPELINE_REFERENCE.md for every file and column.
"""
import json
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pyvista as pv
import trimesh
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .cortical import (DISC, ENDPLATE_INFERIOR, ENDPLATE_SUPERIOR, TISSUE_NAMES, CortexParams, bone_surface, calibrate,
                       fit_thickness, reach_inside, snap_and_label)
from .detail_quality import (BONE_NAMES, DISC_OFFSET, compare_details, intrinsic_checks, phantom_scores, repeatability,
                             score_against_body_model, score_against_labels)
from .endplates import NAMES, add_endplate_tissue, alignment, disc_metrics, endplate_table, find_endplates, segment_discs
from .find_directory import case_dir_name, label_path, source_dir
from .labels_specs import GROUND_TRUTH, GROUND_TRUTH_VB
from .mesh_pipeline import run_jobs
from .meshing import ISO_LEVEL, orient_outward, pv_faces, signed_volume
from .preprocess import HU_WINDOW, clean_labels, preprocess_case
from .smoothing import laplacian_smooth, vertex_normals
from .vertebral_body import LUMBAR, S1, SACRUM, segment_bodies

DETAIL_IDS = (*LUMBAR, SACRUM, S1, 30, 31)
DONE_FILE = "detail.json"


@dataclass
class DetailParams:
    spacing_mm: float = 0.8                      # isotropic working grid
    window_hu: tuple = HU_WINDOW                 # intensities are clipped to this and scaled to 0..1
    closing_voxels: int = 1                      # clean-up: seals pinholes in the labels
    smooth_iterations: int = 10                  # Laplacian smoothing of every surface (0 = off)
    snap_to_ct: bool = False                     # even out bone boundaries against the edge seen in the CT
    cortex: CortexParams = field(default_factory=CortexParams)


@dataclass
class Detail:
    vol: object
    bones: dict                                  # {id: mask}; the sacrum includes S1
    frames: dict
    bodies: dict
    thickness: dict                              # {id: ThicknessMap}
    tissue: np.ndarray
    plates: dict
    discs: np.ndarray
    disc_rows: list
    density: float
    blur: float
    truncated: set
    removed: dict
    smoothing_change: dict
    failed: dict
    density_measured: bool = True                # False = assumed or given by the user

    def bone_map(self):
        """Whole-bone IDs (S1 kept as the input had it) with discs added as 100 + the vertebra above."""
        out = self.vol.labels.copy()
        out[self.discs > 0] = self.discs[self.discs > 0] + DISC_OFFSET
        return out

    def body_map(self):
        out = np.zeros_like(self.vol.labels)
        for i, mask in self.bodies.items():
            out[mask] = i
        return out


def _replace(labels, old, new, label_id):
    """Labels with one bone's mask exchanged; new sacrum voxels join the nearer of S1 and sacrum."""
    out = np.where(old & ~new, 0, labels)
    added = np.argwhere(new & ~old)
    if label_id == SACRUM and len(added) and (labels == S1).any() and (labels == SACRUM).any():
        kept = np.argwhere(old & new)
        _, nearest = cKDTree(kept).query(added)
        out[tuple(added.T)] = out[tuple(kept[nearest].T)]
    elif len(added):
        out[tuple(added.T)] = S1 if label_id == SACRUM and not (labels == SACRUM).any() else label_id
    return out.astype(labels.dtype)


def segment_detail(ct_img, label_img, params=None, noise_hu=0.0, shift_mm=(0.0, 0.0, 0.0), seed=0):
    """Run every step on one CT and its whole-bone label map."""
    params = params or DetailParams()
    if noise_hu:
        ct = np.asanyarray(ct_img.dataobj, dtype=np.float32)
        noise = np.random.default_rng(seed).standard_normal(ct.shape, dtype=np.float32)
        noise *= noise_hu
        noise += ct
        ct_img = nib.Nifti1Image(noise, ct_img.affine)
        del ct, noise
    vol = preprocess_case(ct_img, label_img, DETAIL_IDS, params.spacing_mm, params.window_hu, shift_mm=shift_mm)
    vol.labels, log = clean_labels(vol.labels, DETAIL_IDS, params.closing_voxels)

    bones = {i: vol.labels == i for i in (*LUMBAR, 30, 31)}
    bones[SACRUM] = np.isin(vol.labels, (SACRUM, S1))    # S1 is cut from the sacrum by convention, not by anatomy
    bones = {i: bones[i] for i in BONE_NAMES if bones[i].any()}
    if not bones:
        raise ValueError("no lumbar or pelvic bone left after clean-up")
    truncated = {SACRUM if i == S1 else i for i in vol.truncated}
    removed = {i: log.get(i, {}).get("removed_voxels", 0) for i in bones}
    if S1 in log:
        removed[SACRUM] = removed.get(SACRUM, 0) + log[S1]["removed_voxels"]

    surfaces, change, samples = {}, {}, []
    for i, mask in bones.items():
        surfaces[i] = bone_surface(mask, vol, params.smooth_iterations)
        change[i] = 100 * (signed_volume(*surfaces[i]) / (mask.sum() * vol.spacing ** 3) - 1)
        normals = vertex_normals(*surfaces[i])
        samples.append((surfaces[i][0], normals, reach_inside(mask, vol, surfaces[i][0], -normals) / 2))
    density, blur = calibrate(vol, samples, params.cortex, thick_cortex=bool({30, 31} & bones.keys()))
    density_measured = params.cortex.cortical_hu is None and bool({30, 31} & bones.keys())

    tissue, thickness = np.zeros(vol.labels.shape, dtype=np.uint8), {}
    for i, mask in bones.items():
        limit = params.cortex.max_vertebra_mm if i in LUMBAR else params.cortex.max_pelvis_mm
        thickness[i] = fit_thickness(vol, mask, surfaces[i], density, blur, params.cortex, limit, params.snap_to_ct)
        bones[i], codes = snap_and_label(mask, vol, thickness[i], vol.labels > 0, params.snap_to_ct)
        vol.labels = _replace(vol.labels, mask, bones[i], i)
        tissue[mask] = 0
        tissue[bones[i]] = codes[bones[i]]

    frames, bodies, failed = segment_bodies(vol)
    failed = {f"body_{NAMES[i]}": reason for i, reason in failed.items()}
    plates, missing = find_endplates(vol, bones, frames, bodies, dict(
        blur=blur, density=density, max_mm=params.cortex.max_vertebra_mm, max_residual=params.cortex.max_residual_hu,
        default=params.cortex.default_mm))
    failed |= {f"endplate_{name}": reason for name, reason in missing.items()}
    add_endplate_tissue(vol, tissue, {**bodies, SACRUM: bones.get(SACRUM)}, plates)
    discs = segment_discs(vol, plates)
    tissue[discs > 0] = DISC
    return Detail(vol, bones, frames, bodies, thickness, tissue, plates, discs, disc_metrics(vol, plates, discs), density, blur,
                  truncated, removed, change, failed, density_measured)


# ------------------------------------------------------------------------------------------ files
def detail_dir(out, method, case):
    return Path(out) / "detail" / method / case_dir_name(case)


def save_detail(detail, folder, volume_id, params):
    folder.mkdir(parents=True, exist_ok=True)
    vol, surfaces = detail.vol, folder / "surfaces"
    surfaces.mkdir(exist_ok=True)
    for stale in surfaces.glob("*.*"):
        stale.unlink()

    def write(array, name, dtype):
        img = nib.Nifti1Image(array.astype(dtype), vol.affine)
        img.header.set_xyzt_units("mm")
        nib.save(img, str(folder / f"{volume_id}_{name}.nii.gz"))

    write(vol.norm, "ct_norm", np.float32)
    write(detail.bone_map(), "bones", np.uint8)
    write(detail.body_map(), "bodies", np.uint8)
    write(detail.tissue, "tissue", np.uint8)

    for i, tmap in detail.thickness.items():             # bone surface coloured by cortical thickness
        poly = pv.PolyData(tmap.vertices, pv_faces(tmap.faces))
        poly.point_data["cortical_thickness_mm"] = tmap.thickness
        poly.point_data["measured"] = tmap.measured.astype(np.uint8)
        poly.save(str(surfaces / f"{BONE_NAMES[i]}.vtp"))
    for plate in detail.plates.values():
        v, f, used = plate.mesh(params.smooth_iterations)
        poly = pv.PolyData(v, pv_faces(f))
        poly.point_data["height_mm"] = plate.height[plate.footprint][used]
        poly.point_data["thickness_mm"] = plate.thickness[plate.footprint][used]
        poly.save(str(surfaces / f"endplate_{plate.name}.vtp"))
        trimesh.Trimesh(v, f, process=False).export(str(surfaces / f"endplate_{plate.name}.stl"))
    for row in detail.disc_rows:
        mask = detail.discs == row["upper_id"]
        if mask.sum() < 50:
            continue
        v, f, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), ISO_LEVEL)
        v, f = orient_outward(vol.to_world(v - 1.0), f.astype(np.int64))
        v = laplacian_smooth(v, f, params.smooth_iterations, max_move=vol.spacing)
        trimesh.Trimesh(v, f, process=False).export(str(surfaces / f"disc_{row['disc']}.stl"))

    endplate_table(detail.plates).reindex(columns=ENDPLATE_COLUMNS).to_csv(folder / "endplates.csv", index=False)
    pd.DataFrame(detail.disc_rows, columns=DISC_COLUMNS).to_csv(folder / "discs.csv", index=False)
    overlay(detail, folder / "overlay.png", volume_id)


ENDPLATE_COLUMNS = ["level", "side", "sagittal_tilt_deg", "coronal_tilt_deg", "center_right_mm", "center_anterior_mm",
                    "center_superior_mm", "normal_right", "normal_anterior", "normal_superior", "width_mm", "depth_mm", "area_mm2",
                    "concavity_mm", "thickness_mm", "roughness_mm", "measured_pct"]
DISC_COLUMNS = ["disc", "upper_id", "height_mean_mm", "height_anterior_mm", "height_middle_mm", "height_posterior_mm", "wedge_deg",
                "volume_ml", "mean_HU"]


def overlay(detail, path, title):
    """Sagittal, coronal and axial slices with the tissue labels on top: the quickest way to see a failure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    colours = {1: "#eb6834", 2: "#2a78d6", ENDPLATE_SUPERIOR: "#eda100", ENDPLATE_INFERIOR: "#e87ba4", DISC: "#1baf7a"}
    middle = detail.bodies.get(22, next(iter(detail.bodies.values()), next(iter(detail.bones.values()))))
    centre = np.argwhere(middle).mean(0).astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(15, 7))
    for ax, axis, name in zip(axes, range(3), ("sagittal", "coronal", "axial")):
        ct, tissue = np.take(detail.vol.hu, centre[axis], axis).T, np.take(detail.tissue, centre[axis], axis).T
        ax.imshow(ct, cmap="gray", vmin=-200, vmax=1000, origin="lower")
        ax.imshow(np.ma.masked_equal(tissue, 0), cmap=ListedColormap(list(colours.values())), vmin=0.5, vmax=5.5, alpha=0.6,
                  origin="lower", interpolation="nearest")
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    fig.legend(handles=[Patch(color=c, label=TISSUE_NAMES[k].replace("_", " ")) for k, c in colours.items()], loc="lower center", ncol=5,
               frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------ running cases
def process_detail(out, method, case, params, repeats, overwrite):
    """One (method, case) job. Finished cases are skipped unless `overwrite`."""
    folder = detail_dir(out, method, case)
    base = {"method": method, "volume_id": case["volume_id"], "case": case_dir_name(case)}
    ct_path, labels = source_dir(out) / case["ct_file"], label_path(out, method, case)
    settings = json.loads(json.dumps({**asdict(params), "repeats": repeats}))
    settings["label_file_crc"] = zlib.crc32(labels.read_bytes()) if labels.exists() else None
    if (folder / DONE_FILE).exists() and not overwrite:
        saved = json.loads((folder / DONE_FILE).read_text())
        if saved.get("settings") != settings:
            print(f"{method} / {base['case']}: kept a result made with other settings or another label map; use --overwrite to redo it", flush=True)
        return [saved]
    for path in (ct_path, labels):
        if not path.exists():
            return [{**base, "status": f"missing {path}"}]
    start = time.time()
    ct_img, label_img = nib.load(str(ct_path)), nib.load(str(labels))
    detail = segment_detail(ct_img, label_img, params)
    save_detail(detail, folder, case["volume_id"], params)
    pd.DataFrame(intrinsic_checks(detail)).to_csv(folder / "checks.csv", index=False)
    (folder / "repeatability.csv").unlink(missing_ok=True)
    if repeats:
        rerun = lambda noise, shift, seed: segment_detail(ct_img, label_img, params, noise, shift, seed)
        pd.DataFrame(repeatability(rerun, detail, repeats)).to_csv(folder / "repeatability.csv", index=False)
    row = {**base, "status": "completed", "cortical_density_HU": detail.density,
           "cortical_density_source": "measured" if detail.density_measured else "assumed", "scanner_blur_mm": detail.blur,
           "source_spacing_mm": "x".join(f"{s:.3f}" for s in detail.vol.source_spacing), **alignment(detail.plates),
           "not_found": "; ".join(f"{k}: {v}" for k, v in detail.failed.items()), "seconds": round(time.time() - start, 1),
           "settings": settings}
    (folder / DONE_FILE).write_text(json.dumps(row, indent=1))
    return [row]


def _job(args):
    out, method, case = args[:3]
    try:
        return process_detail(*args)
    except Exception as exc:
        return [{"method": method, "volume_id": case["volume_id"], "case": case_dir_name(case), "status": f"failed: {type(exc).__name__}: {exc}"}]


def _score_job(args):
    """Dice and measurement differences for one finished case."""
    out, method, case, body_reference = args
    folder, base = detail_dir(out, method, case), {"method": method, "volume_id": case["volume_id"], "case": case_dir_name(case)}
    scores, measures = [], []
    published = label_path(out, GROUND_TRUTH, case)
    if published.exists():
        rows = score_against_labels(folder, case["volume_id"], nib.load(str(published)), nib.load(str(label_path(out, method, case))))
        scores += [{**base, "reference": "published_labels", **row} for row in rows]
    reference = detail_dir(out, GROUND_TRUTH, case)
    if method != GROUND_TRUTH and (reference / DONE_FILE).exists():
        s, m = compare_details(folder, reference, case["volume_id"])
        scores += [{**base, "reference": GROUND_TRUTH, **row} for row in s]
        measures += [{**base, "reference": GROUND_TRUTH, **row} for row in m]
    model = Path(body_reference) / case["volume_id"] if body_reference else None
    if model and (model / "vertebrae_body.nii.gz").exists() and (model / "intervertebral_discs.nii.gz").exists():
        scores += [{**base, "reference": "vertebrae_body_model", **row} for row in score_against_body_model(folder, case["volume_id"], model)]
    elif model:
        print(f"{base['case']}: no vertebrae_body.nii.gz / intervertebral_discs.nii.gz in {model}", flush=True)
    return [("score", row) for row in scores] + [("measure", row) for row in measures]


def detail_all(out, methods, cases, params=None, workers=2, overwrite=False, repeats=0, body_reference=None):
    """Every method x case, then the summary tables in <out>/evaluation/detail_*.csv. Returns the per-case table."""
    params = params or DetailParams()
    methods = [m for m in dict.fromkeys(methods) if m != GROUND_TRUTH_VB]
    rows = run_jobs(_job, [(out, m, c, params, repeats, overwrite) for c in cases for m in methods], workers,
                    lambda j: f"detail {j[1]} / {case_dir_name(j[2])}")
    done = {(r["method"], r["volume_id"]) for r in rows if r["status"] == "completed"}
    scored = run_jobs(_score_job, [(out, m, c, body_reference) for c in cases for m in methods if (m, c["volume_id"]) in done], workers,
                      lambda j: f"scores {j[1]} / {case_dir_name(j[2])}")
    evaluation = Path(out) / "evaluation"
    evaluation.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "settings"} for r in rows])
    table.to_csv(evaluation / "detail_cases.csv", index=False)

    def collect(name):
        parts = []
        for c in cases:
            for m in methods:
                path = detail_dir(out, m, c) / f"{name}.csv"
                if (m, c["volume_id"]) in done and path.exists() and path.stat().st_size > 2:
                    part = pd.read_csv(path)
                    for column, value in (("case", case_dir_name(c)), ("volume_id", c["volume_id"]), ("method", m)):
                        part.insert(0, column, value)
                    parts.append(part)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    tables = {name: collect(name) for name in ("endplates", "discs", "checks", "repeatability")}
    tables["dice"] = pd.DataFrame([row for kind, row in scored if kind == "score"])
    tables["measurement_differences"] = pd.DataFrame([row for kind, row in scored if kind == "measure"])
    for name, part in tables.items():
        path = evaluation / f"detail_{name}.csv"
        path.unlink(missing_ok=True)                     # a table from an earlier run must not outlive its results
        if len(part):
            part.to_csv(path, index=False)
    return table


def run_phantom(out, params=None, spec=None):
    """Segment the synthetic spine and score it against its known geometry; also saves it for viewing."""
    from .phantom import PhantomSpec, make_phantom
    params = params or DetailParams()
    phantom = make_phantom(spec or PhantomSpec(label_error_mm=0.6))  # as rough as a good automatic segmentation
    folder, evaluation = Path(out) / "detail" / "phantom", Path(out) / "evaluation"
    evaluation.mkdir(parents=True, exist_ok=True)
    detail = segment_detail(phantom.ct_img, phantom.label_img, params)
    save_detail(detail, folder, "phantom", params)
    nib.save(phantom.ct_img, str(folder / "phantom_ct.nii.gz"))
    nib.save(phantom.label_img, str(folder / "phantom_label.nii.gz"))
    table = pd.DataFrame(phantom_scores(detail, phantom))
    table.to_csv(evaluation / "detail_phantom.csv", index=False)
    return table
