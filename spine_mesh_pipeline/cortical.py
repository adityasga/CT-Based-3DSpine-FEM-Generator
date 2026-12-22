"""CT-guided cortical / trabecular split.

A vertebral cortex (~0.2-0.5 mm) is thinner than a CT voxel (~0.8 mm), so its true edge cannot be read off the
image: the scanner blurs it into a wide, low peak. What the blur does not change is the amount of extra density
under that peak. So at every surface point the CT profile along the inward normal is fitted with

    soft tissue y0  |  cortex y1, thickness t  |  trabecular bone y2        all blurred by a Gaussian of width sigma

with y1 (density of solid cortex) and sigma (scanner blur) fixed for the whole scan, and y0, y2, the edge position
and t free. This is the approach of Treece et al., Med Image Anal 2010;14:276-290. Where the fit is unusable, t is
taken from the neighbouring surface, or the fixed default if nothing nearby is usable.

t is the thickness a layer of density y1 would need to explain the image. In a porous layer such as the bony
endplate it is therefore smaller than the anatomical thickness.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.special import ndtr
from skimage.measure import marching_cubes

from .meshing import ISO_LEVEL, orient_outward
from .smoothing import adjacency, laplacian_smooth, vertex_normals

CORTICAL, TRABECULAR, ENDPLATE_SUPERIOR, ENDPLATE_INFERIOR, DISC = 1, 2, 3, 4, 5
TISSUE_NAMES = {CORTICAL: "cortical", TRABECULAR: "trabecular", ENDPLATE_SUPERIOR: "endplate_superior",
                ENDPLATE_INFERIOR: "endplate_inferior", DISC: "disc"}
OUTSIDE_MM = 2.0                          # how far the profile reaches into the soft tissue
STEP_MM = 0.2
MIN_RISE_HU = 150.0
SNAP_LIMIT_MM = 1.2
DEPTHS_MM = (2.0, 3.0, 4.5, 6.0)          # inward reach, chosen per point so it stops before the far cortex


@dataclass
class CortexParams:
    default_mm: float = 1.0               # used where the CT gives no usable answer
    min_mm: float = 0.2
    max_vertebra_mm: float = 3.0
    max_pelvis_mm: float = 5.0
    cortical_hu: float | None = None      # density of solid cortex; None = estimated from the scan
    assumed_cortical_hu: float = 1250.0   # used when no hip is in view: only thick cortex shows its true density
    blur_mm: float | None = None          # scanner blur (Gaussian sigma); None = estimated from the scan
    max_residual_hu: float = 130.0        # a worse fit than this is not used


@dataclass
class ProfileFit:
    edge: np.ndarray                      # outer bone edge relative to the starting point, mm, positive = inward
    thickness: np.ndarray                 # mm
    outside: np.ndarray                   # y0, HU
    inside: np.ndarray                    # y2, HU
    residual: np.ndarray                  # root-mean-square misfit, HU
    ok: np.ndarray


@dataclass
class ThicknessMap:
    vertices: np.ndarray                  # bone surface, evened out against the CT
    faces: np.ndarray
    thickness: np.ndarray                 # mm, after filling and smoothing
    edge: np.ndarray                      # mm inward from the label surface to the CT bone edge
    measured: np.ndarray                  # True where the CT fit was used directly
    label_vertices: np.ndarray            # the same surface as the input labels had it
    offset: float                         # typical depth of the CT edge below the input outline, mm


def _design(x, edges, thicknesses, sigma):
    """For each (edge, t): the cortex curve b and an orthonormal basis of the two free curves (outside, inside)."""
    e, t = (a.ravel() for a in np.meshgrid(edges, thicknesses, indexing="ij"))
    a = ndtr((x - e[:, None]) / sigma)
    b = ndtr((x - e[:, None] - t[:, None]) / sigma)
    q1 = 1 - a
    q1 = q1 / np.linalg.norm(q1, axis=1, keepdims=True)
    q2 = b - (b * q1).sum(1, keepdims=True) * q1
    q2 = q2 / np.maximum(np.linalg.norm(q2, axis=1, keepdims=True), 1e-9)
    return a - b, q1, q2


def fit_profiles(profiles, x, sigma, cortical_hu, max_thickness, max_residual, chunk=20000):
    """Fit every row of `profiles` (HU at positions x, mm inward). Exhaustive over a small grid, then refined."""
    edges = np.arange(-1.6, 1.61, 0.2)
    thicknesses = np.unique(np.round(np.concatenate([np.arange(0, 1.2, 0.15), np.arange(1.2, max_thickness + 0.3, 0.3)]), 3))
    curve, q1, q2 = _design(x, edges, thicknesses, sigma)
    shape = (len(edges), len(thicknesses))
    parts = []
    for start in range(0, len(profiles), chunk):
        y = profiles[start:start + chunk].astype(np.float64)
        # squared misfit after the best outside / inside levels are projected out
        cb, c1, c2 = y @ curve.T, y @ q1.T, y @ q2.T
        c1 -= cortical_hu * (curve * q1).sum(1)
        c2 -= cortical_hu * (curve * q2).sum(1)
        cost = (y ** 2).sum(1)[:, None] - 2 * cortical_hu * cb + cortical_hu ** 2 * (curve ** 2).sum(1) - c1 ** 2 - c2 ** 2
        cost = cost.reshape(-1, *shape)
        best = cost.reshape(len(y), -1).argmin(1)
        i, j = np.unravel_index(best, shape)
        row = np.arange(len(y))

        def refine(k, n, values, take):
            """Vertex of the parabola through the best grid point and its neighbours."""
            inner = (k > 0) & (k < n - 1)
            k0 = np.clip(k, 1, n - 2)
            xa, xb, xc = values[k0 - 1], values[k0], values[k0 + 1]
            fa, fb, fc = take(k0 - 1), take(k0), take(k0 + 1)
            top = (xb - xa) ** 2 * (fb - fc) - (xb - xc) ** 2 * (fb - fa)
            bottom = (xb - xa) * (fb - fc) - (xb - xc) * (fb - fa)
            vertex = xb - 0.5 * top / np.where(np.abs(bottom) < 1e-12, np.inf, bottom)
            return np.where(inner, np.clip(vertex, xa, xc), values[k])

        edge = refine(i, shape[0], edges, lambda k: cost[row, k, j])
        thick = refine(j, shape[1], thicknesses, lambda k: cost[row, i, k])
        # outside / inside levels at the refined solution (2 x 2 least squares per row)
        a = ndtr((x - edge[:, None]) / sigma)
        b = ndtr((x - edge[:, None] - thick[:, None]) / sigma)
        u, w, r = 1 - a, b, y - cortical_hu * (a - b)
        uu, ww, uw = (u * u).sum(1), (w * w).sum(1), (u * w).sum(1)
        det = np.maximum(uu * ww - uw ** 2, 1e-9)
        y0 = (ww * (r * u).sum(1) - uw * (r * w).sum(1)) / det
        y2 = (uu * (r * w).sum(1) - uw * (r * u).sum(1)) / det
        residual = np.sqrt(((r - y0[:, None] * u - y2[:, None] * w) ** 2).mean(1))
        rise = y.max(1) - y0                  # no rise from outside to bone means there is no edge to measure
        ok = ((residual < max_residual) & (rise > MIN_RISE_HU) & (y2 < 0.8 * cortical_hu) & (y0 < 0.6 * cortical_hu) & (y2 > -300)
              & (i > 0) & (i < shape[0] - 1) & (j < shape[1] - 1))
        parts.append((edge, thick, y0, y2, residual, ok))
    if not parts:
        return ProfileFit(*[np.zeros(0)] * 5, np.zeros(0, bool))
    return ProfileFit(*[np.concatenate(p) for p in zip(*parts)])


def sample_profiles(vol, points, inward, depth):
    """HU along each inward direction, from OUTSIDE_MM outside to `depth` inside. Returns (profiles, x)."""
    x = np.arange(-OUTSIDE_MM, depth + STEP_MM / 2, STEP_MM)
    line = points[:, None, :] + x[None, :, None] * inward[:, None, :]
    return vol.to_hu(vol.sample(vol.norm, line)), x


def bone_surface(mask, vol, smooth_iterations=10):
    """Smoothed label surface of one bone in world mm, wound outwards."""
    padded = np.pad(mask, 1).astype(np.float32)
    v, f, _, _ = marching_cubes(padded, ISO_LEVEL)
    v, f = orient_outward(vol.to_world(v - 1.0), f.astype(np.int64))
    return laplacian_smooth(v, f, smooth_iterations, max_move=vol.spacing), f


def reach_inside(mask, vol, points, inward, limit=12.5, step=0.5):
    """Distance along the inward normal until the bone ends: how much bone there is behind each surface point."""
    s = np.arange(1.0, limit, step)
    inside = vol.sample(mask.astype(np.float32), points[:, None, :] + s[None, :, None] * inward[:, None, :]) > 0.5
    first_out = np.where(inside.all(1), len(s), (~inside).argmax(1))
    return 1.0 + step * first_out


def _groups(half):
    """Index of the deepest profile that stops before the middle of the bone; -1 where the bone is too thin."""
    return np.searchsorted(DEPTHS_MM, half, side="right") - 1


def calibrate(vol, surfaces, params, thick_cortex=True, rng_seed=0, n=6000):
    """Scan-wide cortical density and blur, from a random sample of surface points of every bone.

    Density: a high percentile of the profile peaks, which comes from the thickest cortex (pelvis, pedicles), where
    the blur no longer lowers the peak. Without thick cortex in view (thick_cortex=False) every peak is lowered and the
    percentile would overstate thickness by about half, so an assumed typical density is the least it can be. Blur: the value that explains the sampled profiles best.
    """
    rng = np.random.default_rng(rng_seed)
    profiles = []
    for vertices, normals, half in surfaces:
        pick = np.flatnonzero(half >= DEPTHS_MM[1])
        pick = rng.choice(pick, min(n // len(surfaces), len(pick)), replace=False)
        y, x = sample_profiles(vol, vertices[pick], -normals[pick], DEPTHS_MM[1])
        profiles.append(y)
    profiles = np.vstack(profiles)
    density = params.cortical_hu
    if density is None:
        window = np.abs(x) <= 2.0
        density = float(np.clip(np.percentile(profiles[:, window].max(1), 98), 900.0, vol.window[1]))
        density = density if thick_cortex else max(density, params.assumed_cortical_hu)
    blur = params.blur_mm
    if blur is None:
        candidates = np.arange(0.4, 1.21, 0.1)
        misfit = [np.median(fit_profiles(profiles, x, s, density, 3.0, np.inf).residual) for s in candidates]
        blur = float(candidates[int(np.argmin(misfit))])
    return density, blur


def spread(values, known, vertices, faces, default, rounds=40):
    """Fill unknown vertices from known neighbours, moving outwards; anything never reached gets `default`."""
    neighbours = adjacency(len(vertices), faces)
    value, weight = np.where(known, values, 0.0), known.astype(float)
    for _ in range(rounds):
        if weight.all():
            break
        w = neighbours @ weight
        average = (neighbours @ (value * weight)) / np.maximum(w, 1e-12)
        new = (weight == 0) & (w > 0)
        value[new], weight[new] = average[new], 1.0
    return np.where(weight > 0, value, default)


def fit_thickness(vol, mask, surface, density, blur, params, max_thickness, snap=True):
    """Cortical thickness at every vertex of one bone."""
    vertices, faces = surface
    normals = vertex_normals(vertices, faces)
    reach = reach_inside(mask, vol, vertices, -normals)
    group = _groups(reach / 2)
    thickness, edge = np.full(len(vertices), np.nan), np.zeros(len(vertices))
    ok = np.zeros(len(vertices), bool)
    for g, depth in enumerate(DEPTHS_MM):
        pick = np.flatnonzero(group == g)
        if len(pick) == 0:
            continue
        y, x = sample_profiles(vol, vertices[pick], -normals[pick], depth)
        fit = fit_profiles(y, x, blur, density, min(max_thickness, depth - 0.5), params.max_residual_hu)
        thickness[pick], edge[pick], ok[pick] = fit.thickness, fit.edge, fit.ok
    # single-vertex outliers: compare with the average of the usable neighbours
    neighbours = adjacency(len(vertices), faces)
    w = neighbours @ ok.astype(float)
    average = (neighbours @ np.where(ok, thickness, 0.0)) / np.maximum(w, 1e-12)
    ok &= ~((w > 0) & (np.abs(thickness - average) > 1.5))
    filled = np.clip(spread(thickness, ok, vertices, faces, params.default_mm), params.min_mm, max_thickness)
    edge = spread(edge, ok, vertices, faces, 0.0)
    for _ in range(3):                    # light smoothing: neighbouring profiles share most of their voxels
        filled = 0.5 * filled + 0.5 * (neighbours @ filled)
        edge = 0.5 * edge + 0.5 * (neighbours @ edge)
    edge = np.clip(edge, -SNAP_LIMIT_MM, np.minimum(SNAP_LIMIT_MM, 0.35 * reach))      # never eat through thin bone
    offset = float(np.median(edge[ok])) if ok.any() else 0.0
    move = np.clip(edge - offset, -SNAP_LIMIT_MM, SNAP_LIMIT_MM)
    moved = laplacian_smooth(vertices - normals * move[:, None], faces, 5, max_move=vol.spacing / 2) if snap else vertices
    return ThicknessMap(moved, faces, np.minimum(filled, reach / 2), edge, ok, vertices, offset)


def snap_and_label(mask, vol, tmap, blocked=None, snap=True):
    """(bone mask, tissue codes) for one bone, both on the volume's grid.

    With snap, dents and bumps in the bone's boundary are evened out: it is moved to follow the edge the CT shows, at the
    label map's own typical distance from that edge (tmap.offset). Moving it all the way would impose a different outline
    convention: published labels sit about 0.6 mm outside the fitted edge, which is 16 % of a vertebra's volume.
    Voxels in `blocked` (other bones) are never taken. A voxel is cortical when it lies outside the inner cortical surface
    seen in the CT (edge + thickness). The layer is always about one voxel thick so it stays closed; where the true cortex
    is thinner, the thickness map holds the answer.
    """
    index = np.argwhere(mask)
    lo, hi = np.maximum(index.min(0) - 4, 0), np.minimum(index.max(0) + 5, mask.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    crop = np.pad(mask[box], 1)
    half = vol.spacing / 2
    depth = (ndimage.distance_transform_edt(crop) * vol.spacing - half) * crop
    depth -= (ndimage.distance_transform_edt(~crop) * vol.spacing - half) * ~crop
    depth, crop = depth[1:-1, 1:-1, 1:-1], crop[1:-1, 1:-1, 1:-1]
    move = np.clip(tmap.edge - tmap.offset, -SNAP_LIMIT_MM, SNAP_LIMIT_MM) if snap else np.zeros(len(tmap.thickness))
    band = np.argwhere((depth > -SNAP_LIMIT_MM - half) & (depth < tmap.thickness.max() + 2 * SNAP_LIMIT_MM + vol.spacing))
    _, vertex = cKDTree(tmap.label_vertices).query(vol.to_world(band + lo), workers=-1)
    here = tuple(band.T)
    inner = np.maximum(tmap.edge + tmap.thickness - move, 0.75 * vol.spacing)       # below the new outline, mm
    depth[here] -= move[vertex]                                  # now measured from the new outline
    bone = crop.copy()
    if snap:
        bone[here] = depth[here] > 0
        if blocked is not None:
            bone &= ~blocked[box] | crop
        parts, n = ndimage.label(bone)
        if n > 1:
            sizes = np.bincount(parts.ravel())
            sizes[0] = 0
            bone = parts == sizes.argmax()
        bone = ndimage.binary_fill_holes(bone)
    tissue = np.where(bone, TRABECULAR, 0).astype(np.uint8)
    shallow = depth[here] < inner[vertex]
    cortex = np.zeros_like(bone)
    cortex[here] = shallow
    tissue[bone & cortex] = CORTICAL
    out_mask, out_tissue = np.zeros_like(mask), np.zeros(mask.shape, dtype=np.uint8)
    out_mask[box], out_tissue[box] = bone, tissue
    return out_mask, out_tissue
