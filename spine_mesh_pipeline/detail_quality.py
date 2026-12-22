"""Four independent looks at the quality of a detailed segmentation.

  compare_details    against a reference (Dice, HD95, ASSD, volume; endplate angle and position; disc height)
  intrinsic_checks   no reference needed: is the result consistent with the CT and with anatomy?
  repeatability      does the answer hold when the scan is slightly noisier and shifted by part of a voxel?
  phantom_scores     synthetic spine whose true geometry is known

Dice is reported wherever two label maps of the same structure exist.
"""
from collections.abc import Mapping

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

from .cortical import CORTICAL, ENDPLATE_INFERIOR, ENDPLATE_SUPERIOR, TRABECULAR
from .endplates import NAMES, disc_pairs
from .mesh_quality import distance_summary, surface_distances
from .smoothing import vertex_normals
from .vertebral_body import LUMBAR, SACRUM

BONE_NAMES = {**{i: f"vertebra_{NAMES[i]}" for i in LUMBAR}, SACRUM: "sacrum_with_S1", 30: "hip_left", 31: "hip_right"}
DISC_OFFSET = 100
CORTICAL_CODES = (CORTICAL, ENDPLATE_SUPERIOR, ENDPLATE_INFERIOR)      # the endplate is part of the bony shell
DISC_NAMES = {u: f"disc_{NAMES[u]}-{NAMES[l]}" for u, l in zip((*LUMBAR,), (*LUMBAR[1:], SACRUM))}


# ------------------------------------------------------------------------------------------ Dice and distances
def dice(a, b):
    """2 |A and B| / (|A| + |B|): 1 = identical, 0 = no overlap. NaN if both are empty."""
    total = int(a.sum()) + int(b.sum())
    return 2.0 * int(np.logical_and(a, b).sum()) / total if total else float("nan")


def overlap(prediction, reference):
    """Dice, precision, recall and volume error of two masks on the same grid."""
    p, r, both = int(prediction.sum()), int(reference.sum()), int(np.logical_and(prediction, reference).sum())
    return {"dice": 2.0 * both / (p + r) if p + r else np.nan, "precision": both / p if p else np.nan,
            "recall": both / r if r else np.nan, "volume_diff_pct": 100.0 * (p - r) / r if r else np.nan}


def _crop(*masks, pad=3):
    present = np.argwhere(np.logical_or.reduce(masks))
    lo, hi = np.maximum(present.min(0) - pad, 0), present.max(0) + pad + 1
    return tuple(m[tuple(slice(a, b) for a, b in zip(lo, hi))] for m in masks)


def structure_scores(prediction, reference, spacing):
    """overlap() plus surface distances measured between the two mask surfaces."""
    from .meshing import ISO_LEVEL
    from skimage.measure import marching_cubes
    if not prediction.any() or not reference.any():
        return {**overlap(prediction, reference), "detection": "missed" if reference.any() else "not_in_reference"}
    p, r = _crop(prediction, reference)
    surfaces = [marching_cubes(np.pad(m, 1).astype(np.float32), ISO_LEVEL, spacing=(spacing,) * 3)[:2] for m in (p, r)]
    distances = surface_distances(surfaces[0][0], surfaces[0][1].astype(np.int64), surfaces[1][0], surfaces[1][1].astype(np.int64))
    return {**overlap(p, r), "detection": "both", **distance_summary("surface", *distances)}


def on_grid(img, affine, shape):
    """A label image moved to another grid, one label at a time (linear interpolation, then the strongest wins)."""
    data = np.asanyarray(img.dataobj)
    m = np.linalg.inv(img.affine) @ affine                                   # target voxel -> source voxel
    if data.shape == tuple(shape) and np.allclose(m, np.eye(4), atol=1e-4):
        return np.asarray(data)
    data = data if data.dtype == np.uint8 else np.clip(np.rint(data), 0, 255).astype(np.uint8)
    back = np.linalg.inv(m)
    out, best = np.zeros(shape, dtype=np.uint8), np.full(shape, 0.5, dtype=np.float32)
    for value, box in enumerate(ndimage.find_objects(data), 1):
        if box is None:
            continue
        box = tuple(slice(max(b.start - 2, 0), b.stop + 2) for b in box)      # only the part each label occupies
        corners = np.array(np.meshgrid(*[(b.start, b.stop) for b in box])).reshape(3, -1).T
        corners = corners @ back[:3, :3].T + back[:3, 3]
        lo = np.maximum(np.floor(corners.min(0)).astype(int) - 1, 0)
        hi = np.minimum(np.ceil(corners.max(0)).astype(int) + 2, shape)
        if (hi <= lo).any():
            continue
        start = np.array([b.start for b in box])
        weight = ndimage.affine_transform((data[box] == value).astype(np.float32), m[:3, :3], m[:3, :3] @ lo + m[:3, 3] - start,
                                          output_shape=tuple(hi - lo), order=1)
        target = tuple(slice(a, b) for a, b in zip(lo, hi))
        wins = weight >= best[target]
        out[target][wins], best[target][wins] = value, weight[wins]
    return out


class Masks(Mapping):
    """{structure name: mask}, each mask built when asked for: thirty full-size masks would fill the memory."""

    def __init__(self, makers):
        self.makers = makers

    def __getitem__(self, name):
        return self.makers[name]()

    def __iter__(self):
        return iter(self.makers)

    def __len__(self):
        return len(self.makers)


def masks_of(bones, bodies, tissue):
    """Masks for everything that can be scored with Dice."""
    ids = {i: (SACRUM, 29) if i == SACRUM else (i,) for i in BONE_NAMES}
    whole = lambda i: np.isin(bones, ids[i])
    candidates = {name: lambda i=i: whole(i) for i, name in BONE_NAMES.items()}
    candidates |= {f"body_{NAMES[i]}": lambda i=i: bodies == i for i in LUMBAR}
    candidates |= {name: lambda i=i: bones == DISC_OFFSET + i for i, name in DISC_NAMES.items()}
    candidates |= {f"cortical_{name}": lambda i=i: np.isin(tissue, CORTICAL_CODES) & whole(i) for i, name in BONE_NAMES.items()}
    candidates |= {f"trabecular_{name}": lambda i=i: (tissue == TRABECULAR) & whole(i) for i, name in BONE_NAMES.items()}
    return Masks({name: make for name, make in candidates.items() if make().any()})


def part_of(name):
    for prefix, part in (("body_", "vertebral body"), ("disc_", "disc"), ("cortical_", "cortical bone"), ("trabecular_", "trabecular bone")):
        if name.startswith(prefix):
            return part
    return "whole bone"


def score_masks(prediction, reference, spacing):
    rows = []
    for name in list(dict.fromkeys([*reference, *prediction])):
        r = reference[name] if name in reference else None
        p = prediction[name] if name in prediction else np.zeros_like(r)
        r = np.zeros_like(p) if r is None else r
        rows.append({"structure": name, "part": part_of(name), **structure_scores(p, r, spacing)})
    return rows


def compare_details(folder, reference_folder, volume_id):
    """Dice / distance rows and endplate + disc measurement differences between two saved results of one case."""
    read = lambda f, kind: nib.load(str(f / f"{volume_id}_{kind}.nii.gz"))
    base = read(reference_folder, "bones")
    grid = (base.affine, base.shape)
    reference = masks_of(*(np.asarray(read(reference_folder, k).dataobj) for k in ("bones", "bodies", "tissue")))
    prediction = masks_of(*(on_grid(read(folder, k), *grid) for k in ("bones", "bodies", "tissue")))
    rows = score_masks(prediction, reference, float(base.header.get_zooms()[0]))
    a, b = (pd.read_csv(f / "endplates.csv").set_index(["level", "side"]) for f in (folder, reference_folder))
    c, d = (pd.read_csv(f / "discs.csv").set_index("disc") for f in (folder, reference_folder))
    measures = endplate_differences(a, b)
    measures += [{"structure": k, "height_diff_mm": c.loc[k, "height_mean_mm"] - d.loc[k, "height_mean_mm"],
                  "wedge_diff_deg": c.loc[k, "wedge_deg"] - d.loc[k, "wedge_deg"]} for k in c.index.intersection(d.index)]
    return rows, measures


def score_against_labels(folder, volume_id, published_img, input_img):
    """Whole-bone Dice against the dataset's labels, for the finished segmentation and (dice_input) the label map it started from."""
    bones_img = nib.load(str(folder / f"{volume_id}_bones.nii.gz"))
    grid = (bones_img.affine, bones_img.shape)
    nothing = np.zeros(bones_img.shape, dtype=np.uint8)
    whole = lambda x: Masks({k: make for k, make in masks_of(x, nothing, nothing).makers.items() if part_of(k) == "whole bone"})
    reference = whole(on_grid(published_img, *grid))
    rows = score_masks(whole(np.asarray(bones_img.dataobj)), reference, float(bones_img.header.get_zooms()[0]))
    before = whole(on_grid(input_img, *grid))
    for row in rows:
        name = row["structure"]
        row["dice_input"] = dice(before[name], reference[name]) if name in before and name in reference else 0.0
    return rows


def endplate_differences(a, b):
    normal, center = ["normal_right", "normal_anterior", "normal_superior"], ["center_right_mm", "center_anterior_mm", "center_superior_mm"]
    rows = []
    for key in a.index.intersection(b.index):
        x, y = a.loc[key], b.loc[key]
        n1, n2 = x[normal].to_numpy(float), y[normal].to_numpy(float)
        rows.append({"structure": f"{key[0]}_{key[1]}", "angle_diff_deg": float(np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1)))),
                     "sagittal_diff_deg": x["sagittal_tilt_deg"] - y["sagittal_tilt_deg"],
                     "position_diff_mm": float(abs((x[center].to_numpy(float) - y[center].to_numpy(float)) @ n2))})
    return rows


def score_against_body_model(folder, volume_id, model_folder):
    """Dice of bodies and discs against TotalSegmentator's `vertebrae_body` task (vertebrae_body.nii.gz +
    intervertebral_discs.nii.gz). It labels neither levels nor discs, so its voxels take the level of the structure
    they overlap most; a disc merged or missed by either side therefore shows up as a low score."""
    bones_img = nib.load(str(folder / f"{volume_id}_bones.nii.gz"))
    grid, spacing = (bones_img.affine, bones_img.shape), float(bones_img.header.get_zooms()[0])
    bones = np.asarray(bones_img.dataobj)
    bodies = np.asarray(nib.load(str(folder / f"{volume_id}_bodies.nii.gz")).dataobj)
    model_body = on_grid(nib.load(str(model_folder / "vertebrae_body.nii.gz")), *grid) > 0
    model_disc, _ = ndimage.label(on_grid(nib.load(str(model_folder / "intervertebral_discs.nii.gz")), *grid) > 0)
    prediction = {f"body_{NAMES[i]}": lambda i=i: bodies == i for i in LUMBAR if (bodies == i).any()}
    reference = {f"body_{NAMES[i]}": lambda i=i: model_body & (bones == i) for i in LUMBAR if (bodies == i).any()}
    for i, name in DISC_NAMES.items():
        mask = bones == DISC_OFFSET + i
        if mask.any():
            hits = np.bincount(model_disc[mask], minlength=1)
            hits[0] = 0
            best = hits.argmax() if hits.any() else -1
            prediction[name], reference[name] = lambda i=i: bones == DISC_OFFSET + i, lambda best=best: model_disc == best
    return score_masks(Masks(prediction), Masks(reference), spacing)


# ------------------------------------------------------------------------------------------ no reference needed
def _check(structure, check, value, low, high, meaning):
    value = float(value)
    return {"structure": structure, "check": check, "value": value, "limit_low": low, "limit_high": high,
            "passed": bool((low is None or value >= low) and (high is None or value <= high)), "meaning": meaning}


def intrinsic_checks(detail):
    vol, rows = detail.vol, []
    for i, mask in detail.bones.items():
        name, tmap = BONE_NAMES[i], detail.thickness[i]
        pelvis = i in (SACRUM, 30, 31)
        shell, core = np.isin(detail.tissue, CORTICAL_CODES) & mask, (detail.tissue == TRABECULAR) & mask
        if core.any() and shell.any():
            rows.append(_check(name, "cortical_minus_trabecular_HU", vol.hu[shell].mean() - vol.hu[core].mean(), 100, None,
                               "the shell must be clearly denser than the core"))
        normals = vertex_normals(tmap.vertices, tmap.faces)
        inside, outside = (vol.sample(vol.hu, tmap.vertices + d * normals) for d in (-0.8, 1.2))
        rows.append(_check(name, "surface_on_bone_edge_pct", 100 * (inside - outside > 100).mean(), 80, None,
                           "share of the surface where density drops by > 100 HU going outwards"))
        rows.append(_check(name, "surface_offset_mm", np.median(np.abs(tmap.edge[tmap.measured])) if tmap.measured.any() else np.nan,
                           None, 0.8, "typical distance between the label surface and the bone edge seen in the CT"))
        rows.append(_check(name, "thickness_median_mm", np.median(tmap.thickness), 0.2, 3.0 if pelvis else 2.0,
                           "plausible cortical thickness"))
        rows.append(_check(name, "thickness_measured_pct", 100 * tmap.measured.mean(), 50, None,
                           "share of the cortex measured from the CT instead of filled in"))
        rows.append(_check(name, "removed_by_cleaning_pct", 100 * detail.removed.get(i, 0) / max(mask.sum(), 1), None, 2,
                           "loose islands in the input label map"))
        rows.append(_check(name, "smoothing_volume_change_pct", detail.smoothing_change[i], -1.5, 1.5, "smoothing must not shrink the bone"))
        rows.append(_check(name, "complete_in_scan", 0 if i in detail.truncated else 1, 1, None, "0 = cut off by the edge of the scan"))
    rows.append(_check("scan", "cortical_density_measured", int(detail.density_measured), 1, None,
                       "0 = no hip in view, so cortical density is assumed and thickness is less certain"))
    for i, body in detail.bodies.items():
        rows.append(_check(f"body_{NAMES[i]}", "left_right_symmetry_dice", mirror_dice(vol, body, detail.frames[i]), 0.88, None,
                           "Dice between the body and its own mirror image"))
        rows.append(_check(f"body_{NAMES[i]}", "canal_found", int(detail.frames[i].canal_found), 1, None,
                           "0 = body separated without the spinal canal as landmark"))
    if 30 in detail.bones and 31 in detail.bones and not {30, 31} & detail.truncated:
        a, b = detail.bones[30].sum(), detail.bones[31].sum()
        rows.append(_check("hips", "left_right_volume_diff_pct", 200 * abs(int(a) - int(b)) / (a + b), None, 10, "left and right hip should match in size"))
    for plate in detail.plates.values():
        name = f"endplate_{plate.name}"
        rows.append(_check(name, "measured_pct", plate.metrics["measured_pct"], 70, None, "share of the endplate placed by the CT"))
        rows.append(_check(name, "roughness_mm", plate.metrics["roughness_mm"], None, 0.6, "fine-scale unevenness; high = noise"))
        rows.append(_check(name, "depth_to_width", plate.metrics["depth_mm"] / plate.metrics["width_mm"], 0.45, 0.95,
                           "outside this range part of the endplate is missing or something was added"))
    for upper_id, upper, lower in disc_pairs(detail.plates):
        name, mask = DISC_NAMES[upper_id], detail.discs == upper_id
        rows.append(_check(name, "overlap_with_bone_voxels", (mask & (vol.labels > 0)).sum(), None, 0, "disc and bone must not share voxels"))
        occupied = (mask | (vol.labels > 0)).astype(np.float32)
        touching = np.concatenate([vol.sample(occupied, p.points() + p.outward * 1.0 * p.frame.up) > 0.5 for p in (upper, lower)])
        rows.append(_check(name, "contact_with_endplates_pct", 100 * touching.mean(), 90, None, "no gap between disc and endplates"))
    for name, reason in detail.failed.items():
        rows.append({"structure": name, "check": "found", "value": 0.0, "limit_low": 1, "limit_high": None, "passed": False, "meaning": reason})
    return rows


def mirror_dice(vol, body, frame):
    """Overlap of a body with its reflection in its own midsagittal plane (placed at the body's centroid)."""
    index = np.argwhere(body)
    local = frame.to_local(vol.to_world(index))
    middle = local[:, 0].mean()
    local[:, 0] = 2 * middle - local[:, 0]
    return float((vol.sample(body.astype(np.float32), frame.to_world(local)) >= 0.5).mean())   # equal sizes: Dice = overlap share


# ------------------------------------------------------------------------------------------ repeatability
def repeatability(run, base, repeats, noise_hu=15.0, seed=0):
    """Re-run the segmentation on a slightly noisier CT with the grid shifted by part of a voxel.

    run(noise_hu, shift_mm, seed) -> detail. Returns one row per structure and measure: the largest change seen, or
    the lowest Dice against the unperturbed result.
    """
    rng, rows = np.random.default_rng(seed), []
    grid = (base.vol.affine, base.vol.labels.shape)
    reference = detail_masks(base)
    for repeat in range(repeats):
        other = run(noise_hu, rng.uniform(-0.5, 0.5, 3) * base.vol.spacing, seed + 1 + repeat)
        moved = masks_of(*(on_grid(nib.Nifti1Image(m, other.vol.affine), *grid) for m in (other.bone_map(), other.body_map(), other.tissue)))
        for name in reference:
            if part_of(name) != "whole bone":                  # the input outline is the same in every repeat
                rows.append({"structure": name, "measure": "dice", "value": dice(reference[name], moved[name]) if name in moved else 0.0})
        for key in base.plates.keys() & other.plates.keys():
            p, q = base.plates[key], other.plates[key]
            angle = np.degrees(np.arccos(np.clip(p.frame.up @ q.frame.up, -1, 1)))
            rows.append({"structure": p.name, "measure": "endplate_angle_deg", "value": float(angle)})
            rows.append({"structure": p.name, "measure": "endplate_position_mm",
                         "value": float(abs((q.frame.center - p.frame.center) @ p.frame.up))})
        for i in base.thickness.keys() & other.thickness.keys():
            rows.append({"structure": BONE_NAMES[i], "measure": "thickness_median_mm",
                         "value": float(abs(np.median(other.thickness[i].thickness) - np.median(base.thickness[i].thickness)))})
        del other, moved                                       # before the next run needs the room
    if not rows:
        return []
    table = pd.DataFrame(rows).groupby(["structure", "measure"])["value"].agg(["mean", "min", "max"]).reset_index()
    table["worst"] = np.where(table["measure"] == "dice", table["min"], table["max"])
    return table[["structure", "measure", "mean", "worst"]].assign(repeats=repeats).to_dict("records")


def detail_masks(detail):
    return masks_of(detail.bone_map(), detail.body_map(), detail.tissue)


# ------------------------------------------------------------------------------------------ phantom
def phantom_scores(detail, phantom):
    """Errors against the phantom's known geometry, and Dice against its true label maps."""
    grid, rows = (detail.vol.affine, detail.vol.labels.shape), []
    bones, discs = on_grid(phantom.truth_img, *grid).copy(), on_grid(phantom.disc_img, *grid)
    bones[(discs > 0) & (bones == 0)] = discs[(discs > 0) & (bones == 0)] + DISC_OFFSET
    truth = masks_of(bones, on_grid(phantom.body_img, *grid), on_grid(phantom.tissue_img, *grid))
    for row in score_masks(detail_masks(detail), truth, detail.vol.spacing):
        rows.append({"structure": row["structure"], "measure": "dice", "value": row["dice"], "truth": 1.0, "error": row["dice"] - 1})
    for key, target in phantom.endplates.items():
        if key not in detail.plates:
            rows.append({"structure": f"{NAMES[key[0]]}_{key[1]}", "measure": "endplate_angle_deg", "value": np.nan, "truth": 0.0, "error": np.nan})
            continue
        plate = detail.plates[key]
        angle = float(np.degrees(np.arccos(np.clip(plate.frame.up @ target["normal"], -1, 1))))
        offset = float((plate.points().mean(0) - target["center"]) @ target["normal"])
        rows.append({"structure": plate.name, "measure": "endplate_angle_deg", "value": angle, "truth": 0.0, "error": angle})
        rows.append({"structure": plate.name, "measure": "endplate_position_mm", "value": offset, "truth": 0.0, "error": offset})
    for i, true_mm in phantom.thickness.items():
        tmap = detail.thickness[i]
        value = float(np.median(tmap.thickness[tmap.measured])) if tmap.measured.any() else np.nan
        rows.append({"structure": BONE_NAMES[i], "measure": "cortical_thickness_mm", "value": value, "truth": true_mm, "error": value - true_mm})
    for row in detail.disc_rows:
        rows.append({"structure": f"disc_{row['disc']}", "measure": "disc_height_mm", "value": row["height_mean_mm"],
                     "truth": phantom.disc_height, "error": row["height_mean_mm"] - phantom.disc_height})
    return rows
