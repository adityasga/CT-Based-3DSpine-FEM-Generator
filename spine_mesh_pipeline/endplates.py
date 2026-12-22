"""Endplate surfaces (shape, position, orientation), the discs between them, and spinal alignment.

Each endplate is a height map over a plane: a 0.5 mm grid of columns along the endplate's own normal. The label map
says roughly where the surface is; the CT profile in each column then places it to sub-voxel precision (the same
two-step model as the cortex, see cortical.py). Orientation comes from the rim, as on a radiograph, so a deep or
uneven hollow in the middle does not tilt it.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage

from .cortical import DISC, ENDPLATE_INFERIOR, ENDPLATE_SUPERIOR, STEP_MM, fit_profiles, sample_profiles
from .smoothing import adjacency, laplacian_smooth
from .vertebral_body import LUMBAR, SACRUM, Frame, _largest, make_frame, robust_plane

GRID_MM = 0.5
NAMES = {20: "L1", 21: "L2", 22: "L3", 23: "L4", 24: "L5", SACRUM: "S1"}


@dataclass
class Endplate:
    label_id: int
    side: str                             # "superior" | "inferior"
    frame: Frame                          # centre on the rim plane; `up` is the endplate normal (always upwards)
    axis_right: np.ndarray                # grid coordinates, mm
    axis_anterior: np.ndarray
    height: np.ndarray                    # surface height above the rim plane, mm, [right, anterior]
    footprint: np.ndarray                 # which columns are endplate
    measured: np.ndarray                  # columns placed by the CT rather than by the label map
    thickness: np.ndarray                 # density-equivalent thickness, mm
    metrics: dict = field(default_factory=dict)

    @property
    def outward(self):
        return 1.0 if self.side == "superior" else -1.0

    @property
    def name(self):
        return f"{NAMES[self.label_id]}_{self.side}"

    def points(self, mask=None):
        r, a = np.meshgrid(self.axis_right, self.axis_anterior, indexing="ij")
        mask = self.footprint if mask is None else mask
        return self.frame.to_world(np.stack([r[mask], a[mask], self.height[mask]], axis=1))

    def signed(self, world):
        """(clearance, outline) of world points: clearance > 0 on the disc side, outline < 0 inside the footprint (mm)."""
        local = self.frame.to_local(world)
        where = ((local[..., :2] - [self.axis_right[0], self.axis_anterior[0]]) / GRID_MM).reshape(-1, 2).T
        height = ndimage.map_coordinates(self.height, where, order=1, mode="nearest").reshape(local.shape[:-1])
        outline = ndimage.map_coordinates(self._outline(), where, order=1, mode="nearest").reshape(local.shape[:-1])
        return self.outward * (local[..., 2] - height), outline

    def _outline(self):
        if not hasattr(self, "_outline_map"):
            f = np.pad(self.footprint, 1)
            d = ndimage.distance_transform_edt(~f) - ndimage.distance_transform_edt(f)
            self._outline_map = (d - 0.5 * np.sign(d))[1:-1, 1:-1] * GRID_MM
        return self._outline_map

    def mesh(self, smooth_iterations=10):
        """Triangulated endplate surface (open sheet), Laplacian-smoothed."""
        index = np.full(self.footprint.shape, -1)
        index[self.footprint] = np.arange(self.footprint.sum())
        a, b, c, d = index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]
        full = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
        faces = np.vstack([np.stack([a[full], b[full], c[full]], 1), np.stack([a[full], c[full], d[full]], 1)])
        if self.side == "inferior":
            faces = faces[:, ::-1]
        used, faces = np.unique(faces, return_inverse=True)
        vertices, faces = self.points()[used], faces.reshape(-1, 3)
        edge = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        unique, count = np.unique(edge, axis=0, return_counts=True)
        free = np.ones(len(vertices), bool)
        free[unique[count == 1].ravel()] = False                  # an open sheet would curl in from its border
        neighbours = adjacency(len(vertices), faces)
        for _ in range(smooth_iterations):
            vertices[free] += 0.5 * (neighbours @ vertices - vertices)[free]
        return vertices, faces, used


def tilts(normal):
    """Forward lean and lean to patient right of an upward normal, degrees."""
    return float(np.degrees(np.arctan2(normal[1], normal[2]))), float(np.degrees(np.arctan2(normal[0], normal[2])))


def _columns(vol, field, frame, outward, axis_r, axis_a, up_to, down_to, step=0.25):
    """Height of the first bone met in each column when coming from the disc side (NaN if none)."""
    s = np.arange(up_to, -down_to - step / 2, -step)                          # from outside to inside
    r, a, w = np.meshgrid(axis_r, axis_a, s * outward, indexing="ij")
    value = vol.sample(field, frame.to_world(np.stack([r, a, w], axis=-1)))
    bone = value >= 0.5
    first = bone.argmax(axis=2)
    found = bone.any(axis=2) & (first > 0)                                    # bone from the very start = not a surface
    k = np.clip(first, 1, None)[..., None]
    v1, v0 = np.take_along_axis(value, k, 2)[..., 0], np.take_along_axis(value, k - 1, 2)[..., 0]
    exact = s[k[..., 0]] + step * (v1 - 0.5) / np.maximum(v1 - v0, 1e-6)
    return np.where(found, outward * exact, np.nan)


def _footprint(height, axis_r, axis_a, allowed, below, above, max_slope):
    """Connected patch around the middle that stays near the plane and is not steep."""
    known = np.isfinite(height)
    filled = _fill(height, known)
    smooth = ndimage.gaussian_filter(filled, 1.5)
    slope = np.hypot(*np.gradient(smooth, GRID_MM))
    near_plane = known & allowed & (filled > -below) & (filled < above)
    patch = near_plane & (slope < max_slope)
    patch = ndimage.binary_opening(patch, np.ones((3, 3), bool), iterations=3)
    if not patch.any():
        return patch
    parts, n = ndimage.label(patch)
    if n > 1:                                                                 # the piece nearest the centre, by size
        r, a = np.meshgrid(axis_r, axis_a, indexing="ij")
        score = ndimage.sum_labels(np.exp(-(r ** 2 + a ** 2) / 200.0), parts, range(1, n + 1))
        patch = parts == int(np.argmax(score)) + 1
    # the bone edge itself always looks steep: take back the last 1.5 mm out to the true rim
    patch = ndimage.binary_dilation(patch, iterations=3, mask=near_plane)
    return ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(patch, 4), np.ones((3, 3), bool), iterations=3)[4:-4, 4:-4])


def _fill(values, known):
    if known.all() or not known.any():
        return np.nan_to_num(values)
    index = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return values[tuple(index)]


def _rim(footprint, inner=5.0, outer=1.0):
    depth = ndimage.distance_transform_edt(np.pad(footprint, 1))[1:-1, 1:-1] * GRID_MM
    return (depth > outer) & (depth <= inner)


def _smooth_heights(height, footprint, rounds=6):
    """Median then Laplacian smoothing of the height map, using endplate columns only."""
    height = np.where(footprint, height, np.nan)
    filled = ndimage.median_filter(_fill(height, footprint), 3)
    kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
    weight = np.maximum(ndimage.convolve(footprint.astype(float), kernel, mode="constant"), 1e-9)
    for _ in range(rounds):
        mean = ndimage.convolve(np.where(footprint, filled, 0.0), kernel, mode="constant") / weight
        filled = np.where(footprint, 0.5 * filled + 0.5 * mean, filled)
    return filled


def _fit_endplate(vol, mask, label_id, side, frame, cortex, half, limits, rounds=4):
    """Shared by vertebrae and sacrum. `limits` = dict(below, above, max_slope, reach)."""
    outward = 1.0 if side == "superior" else -1.0
    field = mask.astype(np.float32)
    axis_r, axis_a = (np.arange(-h, h + GRID_MM / 2, GRID_MM) for h in half)
    r, a = np.meshgrid(axis_r, axis_a, indexing="ij")
    below, above = (limits["below"], limits["above"]) if outward > 0 else (limits["above"], limits["below"])
    for round_index in range(rounds):
        height = _columns(vol, field, frame, outward, axis_r, axis_a, limits["reach"], limits["reach"])
        loose = 1.0 + (rounds - 1 - round_index)                              # start tolerant: the first plane is a guess
        allowed = limits["outline"](r, a) if limits.get("outline") else np.ones_like(r, bool)
        footprint = _footprint(height, axis_r, axis_a, allowed, below * loose, above * loose, limits["max_slope"] * (1 + 0.3 * (loose - 1)))
        if footprint.sum() * GRID_MM ** 2 < 150:
            raise ValueError("no endplate-like surface found")
        height = _fill(height, np.isfinite(height))                           # a pinhole inside the outline has no height of its own
        if round_index == rounds - 1:
            break
        frame = _level(frame, height, footprint, r, a)
    # CT: place the bone edge in every column
    index = np.flatnonzero(footprint)
    local = np.stack([r.ravel()[index], a.ravel()[index], height.ravel()[index]], axis=1)
    inward = np.tile(-outward * frame.up, (len(index), 1))
    profiles, x = sample_profiles(vol, frame.to_world(local), inward, 4.5)
    fit = fit_profiles(profiles, x, cortex["blur"], cortex["density"], cortex["max_mm"], cortex["max_residual"])
    ok = fit.ok & (np.abs(fit.edge) < 1.5)
    refined, measured, thick = height.copy(), np.zeros_like(footprint), np.full(footprint.shape, np.nan)
    refined.ravel()[index[ok]] -= outward * fit.edge[ok]
    measured.ravel()[index[ok]] = True
    thick.ravel()[index[ok]] = fit.thickness[ok]
    if measured.any() and not ok.all():                                       # same average correction where the CT is unclear
        refined.ravel()[index[~ok]] -= outward * np.median(fit.edge[ok])
    refined = _smooth_heights(refined, footprint)
    thick = _fill(thick, np.isfinite(thick)) if measured.any() else np.full(footprint.shape, cortex["default"])
    final = _level(frame, refined, footprint, r, a)
    plate = Endplate(label_id, side, final, axis_r, axis_a, np.zeros_like(refined), footprint, measured, thick)
    _regrid(plate, frame, refined, footprint, measured, thick)
    return plate


def _level(frame, height, footprint, r, a):
    """New frame whose plane follows the rim and whose origin is the middle of the footprint."""
    rim = _rim(footprint)
    if rim.sum() < 60:
        rim = footprint
    points = np.stack([r[rim], a[rim], height[rim]], axis=1)
    center, normal, _ = robust_plane(points)
    middle = np.array([r[footprint].mean(), a[footprint].mean(), 0.0])
    middle[2] = center[2] - (normal[:2] @ (middle[:2] - center[:2])) / normal[2]
    return make_frame(frame.to_world(middle), frame.axes.T @ normal, frame.anterior, frame.canal_found)


def _regrid(plate, old, height, footprint, measured, thick):
    """Move the height map from the grid of `old` to the plate's final frame (a small tilt and shift)."""
    r, a = np.meshgrid(plate.axis_right, plate.axis_anterior, indexing="ij")
    guess = np.zeros_like(r)
    for _ in range(4):
        local = old.to_local(plate.frame.to_world(np.stack([r, a, guess], axis=-1)))
        where = np.stack([(local[..., 0] - plate.axis_right[0]) / GRID_MM, (local[..., 1] - plate.axis_anterior[0]) / GRID_MM])
        surface = ndimage.map_coordinates(height, where, order=1, mode="nearest")
        guess = guess + (surface - local[..., 2]) / max(plate.frame.up @ old.up, 0.5)
    take = lambda m, order: ndimage.map_coordinates(m.astype(float), where, order=order, mode="constant")
    plate.height, plate.footprint = guess, take(footprint, 1) >= 0.5
    plate.measured = (take(measured, 0) > 0.5) & plate.footprint
    plate.thickness = ndimage.map_coordinates(thick, where, order=1, mode="nearest")
    plate.metrics = _measure(plate)


def _measure(plate):
    f, r, a = plate.footprint, plate.axis_right, plate.axis_anterior
    slope = np.gradient(plate.height, GRID_MM)
    area = float((np.sqrt(1 + slope[0] ** 2 + slope[1] ** 2) * f).sum() * GRID_MM ** 2)
    hollow = -plate.outward * plate.height[f]                                 # > 0 where the surface dips into the bone
    central = f & (np.abs(np.meshgrid(r, a, indexing="ij")[0]) < 3)
    sagittal, coronal = tilts(plate.frame.up)
    n, c = plate.frame.up, plate.frame.center
    return {"center_right_mm": c[0], "center_anterior_mm": c[1], "center_superior_mm": c[2],
            "normal_right": n[0], "normal_anterior": n[1], "normal_superior": n[2],
            "sagittal_tilt_deg": sagittal, "coronal_tilt_deg": coronal,
            "width_mm": float(f.any(axis=1).sum() * GRID_MM), "depth_mm": float(central.any(axis=0).sum() * GRID_MM),
            "area_mm2": area, "concavity_mm": float(max(np.percentile(hollow, 99), 0.0)),
            "thickness_mm": float(np.median(plate.thickness[plate.measured])) if plate.measured.any() else np.nan,
            "roughness_mm": float(np.std((plate.height - ndimage.gaussian_filter(plate.height, 4))[_rim(f, 1e9, 3.0)])),
            "measured_pct": float(100 * plate.measured.sum() / max(f.sum(), 1))}


def find_endplates(vol, bones, frames, bodies, cortex):
    """({(id, side): Endplate}, {name: reason}) for L1-L5 and the top of S1.

    `bones` maps ID -> whole-bone mask (sacrum already joined with S1); `cortex` = dict(blur, density, max_mm,
    max_residual, default). Bones cut by the scan edge are measured only if the endplate itself is inside the scan.
    """
    plates, failed = {}, {}
    for label_id, body in bodies.items():
        frame = frames[label_id]
        along = frame.to_local(vol.to_world(np.argwhere(body)))[:, 2]
        for side, position in (("superior", np.percentile(along, 97)), ("inferior", np.percentile(along, 3))):
            start = Frame(frame.to_world([0, 0, position]), frame.right, frame.anterior, frame.up, frame.canal_found)
            try:
                plates[label_id, side] = _fit_endplate(vol, body, label_id, side, start, cortex, (36.0, 28.0),
                                                       dict(below=5.0, above=4.5, max_slope=1.0, reach=9.0))
            except (ValueError, np.linalg.LinAlgError) as exc:
                failed[f"{NAMES[label_id]}_{side}"] = str(exc)
    if SACRUM in bones:
        above = plates.get((24, "inferior"))
        if above is None:
            failed["S1_superior"] = "needs the L5 inferior endplate to locate it"
        else:
            try:
                plates[SACRUM, "superior"] = _sacral_endplate(vol, bones[SACRUM], above, cortex)
            except (ValueError, np.linalg.LinAlgError) as exc:
                failed["S1_superior"] = str(exc)
    for key in [k for k, p in plates.items() if _outside_scan(vol, p)]:
        failed[plates.pop(key).name] = "cut by the edge of the scan"
    return plates, failed


def _outside_scan(vol, plate):
    index = vol.to_index(plate.points())
    return bool(((index < 1) | (index > np.array(vol.labels.shape) - 2)).any(axis=1).mean() > 0.01)


def _sacral_endplate(vol, mask, above, cortex):
    """The sacrum has no body label to start from: drop from the L5 inferior endplate onto it, then follow the surface."""
    rim = above.points()
    s = np.arange(0.0, 30.0, 0.5)
    down = make_frame(np.zeros(3), above.frame.up + 0.25 * above.frame.anterior, above.frame.anterior).up
    hit = vol.sample(mask.astype(np.float32), rim[::7, None, :] - s[None, :, None] * down) >= 0.5
    found = hit.any(axis=1)
    if found.mean() < 0.4:
        raise ValueError("sacrum not found below L5")
    points = rim[::7][found] - s[hit[found].argmax(axis=1)][:, None] * down
    center, normal, _ = robust_plane(points)
    start = make_frame(center, normal, above.frame.anterior)
    # beside the endplate the sacral ala continue at a similar height, so the L5 outline bounds the search sideways
    half_width = above.metrics["width_mm"] / 2 + 3.0
    half_depth = above.metrics["depth_mm"] / 2 + 5.0
    outline = lambda r, a: np.abs(r / half_width) ** 2.5 + np.abs(a / half_depth) ** 2.5 < 1
    return _fit_endplate(vol, mask, SACRUM, "superior", start, cortex, (36.0, 28.0),
                         dict(below=4.0, above=3.5, max_slope=0.9, reach=9.0, outline=outline))


# ------------------------------------------------------------------------------------------------ discs
def disc_pairs(plates):
    """(upper id, inferior endplate, superior endplate) for every pair of neighbouring levels that has both."""
    order = [*LUMBAR, SACRUM]
    return [(u, plates[u, "inferior"], plates[l, "superior"]) for u, l in zip(order, order[1:])
            if (u, "inferior") in plates and (l, "superior") in plates]


def segment_discs(vol, plates):
    """uint8 map holding, for each disc, the ID of the vertebra above it: the space between two facing endplates,
    inside an outline that blends from one to the other, minus bone."""
    discs = np.zeros_like(vol.labels)
    for upper_id, upper, lower in disc_pairs(plates):
        points = np.vstack([upper.points(), lower.points()])
        lo = np.maximum(np.floor(vol.to_index(points.min(0) - 2)).astype(int), 0)
        hi = np.minimum(np.ceil(vol.to_index(points.max(0) + 2)).astype(int) + 1, vol.labels.shape)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        world = vol.to_world(np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), axis=-1))
        gap_u, outline_u = upper.signed(world)
        gap_l, outline_l = lower.signed(world)
        share = np.clip(gap_u / np.maximum(gap_u + gap_l, 1e-6), 0, 1)
        inside = (gap_u > 0) & (gap_l > 0) & ((1 - share) * outline_u + share * outline_l < 0) & (vol.labels[box] == 0)
        if inside.any():
            discs[box][_largest(inside)] = upper_id
    return discs


def disc_metrics(vol, plates, discs):
    rows = []
    core = ndimage.binary_erosion(discs > 0, iterations=2)                    # clear of blur from the endplates
    for upper_id, upper, lower in disc_pairs(plates):
        inside = core & (discs == upper_id)
        inside = inside if inside.any() else discs == upper_id
        axis = upper.frame.up + lower.frame.up
        axis /= np.linalg.norm(axis)
        start = lower.points()
        s = np.zeros(len(start))                                              # march from the lower to the upper endplate
        for _ in range(8):
            gap, outline = upper.signed(start + s[:, None] * axis)
            s += gap / max(axis @ upper.frame.up, 0.5)
        height = np.where((outline < 0) & (s > 0), s, np.nan)
        forward = lower.frame.to_local(start)[:, 1]
        front, back = np.nanpercentile(forward, 80), np.nanpercentile(forward, 20)
        rows.append({"disc": f"{NAMES[upper_id]}-{NAMES[lower.label_id]}", "upper_id": upper_id,
                     "height_mean_mm": float(np.nanmean(height)), "height_anterior_mm": float(np.nanmean(height[forward > front])),
                     "height_middle_mm": float(np.nanmean(height[(forward <= front) & (forward >= back)])),
                     "height_posterior_mm": float(np.nanmean(height[forward < back])),
                     "wedge_deg": tilts(lower.frame.up)[0] - tilts(upper.frame.up)[0],
                     "volume_ml": float((discs == upper_id).sum() * vol.spacing ** 3 / 1000),
                     "mean_HU": float(vol.hu[inside].mean()) if inside.any() else np.nan})
    return rows


def alignment(plates):
    """Sagittal angles between endplates (degrees). Lordosis is positive."""
    lean = {key: tilts(p.frame.up)[0] for key, p in plates.items()}
    out = {}
    if (SACRUM, "superior") in lean:
        out["sacral_slope_deg"] = lean[SACRUM, "superior"]
        if (20, "superior") in lean:
            out["lordosis_L1_S1_deg"] = lean[SACRUM, "superior"] - lean[20, "superior"]
        if (23, "superior") in lean:
            out["lordosis_L4_S1_deg"] = lean[SACRUM, "superior"] - lean[23, "superior"]
    for i in LUMBAR:
        if (i, "superior") in lean and (i, "inferior") in lean:
            out[f"{NAMES[i]}_wedge_deg"] = lean[i, "inferior"] - lean[i, "superior"]
    return out


def endplate_table(plates):
    return pd.DataFrame([{"level": NAMES[p.label_id], "side": p.side, **p.metrics} for _, p in sorted(plates.items())])


def add_endplate_tissue(vol, tissue, bodies_or_bones, plates):
    """Mark the endplate layer inside each body: from the measured surface down to its thickness, at least one voxel."""
    for (label_id, side), plate in plates.items():
        code = ENDPLATE_SUPERIOR if side == "superior" else ENDPLATE_INFERIOR
        mask = bodies_or_bones[label_id]
        index = vol.to_index(plate.points())
        lo = np.maximum(np.floor(index.min(0)).astype(int) - 5, 0)
        hi = np.minimum(np.ceil(index.max(0)).astype(int) + 6, mask.shape)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        near = np.argwhere(mask[box]) + lo
        clearance, outline = plate.signed(vol.to_world(near))
        local = plate.frame.to_local(vol.to_world(near))
        where = ((local[:, :2] - [plate.axis_right[0], plate.axis_anterior[0]]) / GRID_MM).T
        thick = ndimage.map_coordinates(plate.thickness, where, order=1, mode="nearest")
        chosen = (outline < 0) & (-clearance < np.maximum(thick, vol.spacing)) & (clearance < 2.0)
        tissue[tuple(near[chosen].T)] = code
    return tissue
