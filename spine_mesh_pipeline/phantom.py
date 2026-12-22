"""Synthetic lumbar spine + pelvis CT whose endplate tilt, disc height and cortical thickness are known exactly.

No public dataset labels endplates or the cortical / trabecular boundary, so this is the only place where the
detailed segmentation can be scored against a true answer. The shapes are simple (elliptical bodies with concave
endplates, tube-like posterior elements, a wedge-shaped sacrum, ellipsoidal hips): good for checking the
measurement method, not a stand-in for real anatomy.

World axes are RAS: x = patient right, y = anterior, z = superior, in mm.
"""
from dataclasses import dataclass, field

import nibabel as nib
import numpy as np
from scipy import ndimage

SACRUM, S1, HIP_LEFT, HIP_RIGHT = 26, 29, 30, 31
L1 = 20


@dataclass
class PhantomSpec:
    levels: tuple = (20, 21, 22, 23, 24)         # vertebra label IDs, top to bottom
    hips: bool = True
    # forward lean (degrees) of each surface's normal; L1..L5 superior / inferior, S1 superior
    superior_tilt: dict = field(default_factory=lambda: {20: -14.0, 21: -9.0, 22: -2.0, 23: 6.0, 24: 16.0, SACRUM: 38.0})
    inferior_tilt: dict = field(default_factory=lambda: {20: -10.0, 21: -5.0, 22: 3.0, 23: 11.0, 24: 24.0})
    coronal_tilt: float = 3.0                    # all levels lean this much towards patient right
    half_width: float = 22.0                     # body, left-right
    half_depth: float = 16.0                     # body, front-back
    half_height: float = 13.0
    concavity: float = 1.5                       # endplate depth at its centre, mm
    disc_height: float = 10.0                    # rim to rim along the axis, at the disc centre
    cortex_vertebra: float = 0.8
    cortex_sacrum: float = 1.2
    cortex_hip: float = 2.0
    hu_soft: float = 40.0
    hu_disc: float = 90.0
    hu_trabecular: float = 200.0
    hu_cortical: float = 1300.0
    voxel: tuple = (0.7, 0.7, 1.0)
    psf_sigma: float = 0.5                       # scanner blur, mm
    noise_hu: float = 20.0
    scan_rotation_deg: float = 0.0               # rotates the voxel grid (not the anatomy) about x: an oblique scan
    label_error_mm: float = 0.0                  # typical boundary error added to the input labels (smooth bumps, ~4 mm across)
    split_s1: bool = False                       # label the top of the sacrum as S1 (29), as CTSpinoPelvic1K does
    seed: int = 0


@dataclass
class Phantom:
    ct_img: nib.Nifti1Image
    label_img: nib.Nifti1Image                   # the input labels, with label_error_mm of boundary error
    truth_img: nib.Nifti1Image                   # the exact whole-bone labels
    body_img: nib.Nifti1Image                    # vertebral bodies only, same IDs
    tissue_img: nib.Nifti1Image                  # true cortical (1) / trabecular (2) / disc (5) voxels
    disc_img: nib.Nifti1Image                    # discs, holding the ID of the vertebra above
    endplates: dict                              # (id, "superior" | "inferior") -> {"center", "normal"}
    thickness: dict                              # id -> mm
    disc_height: float                           # mean distance between the two (concave) endplates
    spec: PhantomSpec


def tilt_vector(sagittal_deg, coronal_deg):
    """Unit normal leaning forward by sagittal_deg and to patient right by coronal_deg."""
    v = np.array([np.tan(np.radians(coronal_deg)), np.tan(np.radians(sagittal_deg)), 1.0])
    return v / np.linalg.norm(v)


def _axes(up):
    right = np.cross([0.0, 1.0, 0.0], up)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(up, right), up])          # rows: right, anterior, up


def _capsule(p, a, b, radius):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * ab, axis=-1) - radius


def _ellipse_distance(x, y, a, b):
    """First-order signed distance to an ellipse: accurate near its outline, which is all the shells need."""
    f = np.sqrt((x / a) ** 2 + (y / b) ** 2)
    return (f - 1) * f / np.maximum(np.sqrt((x / a ** 2) ** 2 + (y / b ** 2) ** 2), 1e-6)


def _plate_distance(world, center, normal, axes, spec, sign):
    """Signed distance to a concave endplate; negative on the bone side. sign +1 superior, -1 inferior."""
    q = (world - center) @ axes.T
    r2 = np.minimum((q[..., 0] / spec.half_width) ** 2 + (q[..., 1] / spec.half_depth) ** 2, 1.0)
    return sign * ((world - center) @ normal) + spec.concavity * (1 - r2)


def _body_distance(world, center, axes, plates, spec):
    q = (world - center) @ axes.T
    distance = _ellipse_distance(q[..., 0], q[..., 1], spec.half_width, spec.half_depth)
    for plate_center, normal, sign in plates:
        distance = np.maximum(distance, _plate_distance(world, plate_center, normal, axes, spec, sign))
    return distance


def _arch_distance(world, center, axes, spec, spinous=22.0):
    q, wall = (world - center) @ axes.T, -spec.half_depth
    parts = []
    for side in (-1, 1):
        parts.append(_capsule(q, (13 * side, wall + 3, 4), (14 * side, wall - 14, 3), 4.5))      # pedicle
        parts.append(_capsule(q, (14 * side, wall - 14, 3), (0, wall - 26, -2), 4.0))            # lamina
        parts.append(_capsule(q, (14 * side, wall - 14, 3), (34 * side, wall - 17, 3), 4.0))     # transverse process
    parts.append(_capsule(q, (0, wall - 26, -2), (0, wall - 26 - spinous, -6), 4.0))
    return np.min(parts, axis=0)


def _render(hu, labels, bodies, tissue, grid_origin, h, label_id, bounds, shape, thickness, spec, body=None, given=None, bumps=None):
    """Paint one bone into the fine grid, anti-aliased, so thin cortex keeps its true mass."""
    lo = np.clip(np.floor((bounds[0] - grid_origin) / h).astype(int), 0, hu.shape)
    hi = np.clip(np.ceil((bounds[1] - grid_origin) / h).astype(int) + 1, 0, hu.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    world = np.stack(np.meshgrid(*[grid_origin[k] + h * np.arange(lo[k], hi[k]) for k in range(3)], indexing="ij"), axis=-1)
    d = shape(world)
    outer, inner = np.clip(0.5 - d / h, 0, 1), np.clip(0.5 - (d + thickness) / h, 0, 1)
    hu[box] = hu[box] * (1 - outer) + spec.hu_cortical * (outer - inner) + spec.hu_trabecular * inner
    labels[box][d < 0] = label_id
    if given is not None:
        given[box][d + bumps[box] < 0] = label_id
    tissue[box][d < 0] = 2
    tissue[box][(d < 0) & (d > -thickness)] = 1
    if body is not None:
        bodies[box][body(world) < 0] = label_id


def make_phantom(spec=None):
    spec = spec or PhantomSpec()
    h = 0.5
    # stack upwards from the sacrum: every position follows from the tilts and heights
    plates, centers, axes = {}, {}, {}
    normal = tilt_vector(spec.superior_tilt[SACRUM], spec.coronal_tilt)
    plates[SACRUM, "superior"] = (np.zeros(3), normal)
    centers[SACRUM], axes[SACRUM] = np.zeros(3), _axes(normal)
    top, top_normal = np.zeros(3), normal
    for level in range(24, min(spec.levels) - 1, -1):
        n_inf = tilt_vector(spec.inferior_tilt[level], spec.coronal_tilt)
        n_sup = tilt_vector(spec.superior_tilt[level], spec.coronal_tilt)
        between = top_normal + n_inf
        inferior = top + spec.disc_height * between / np.linalg.norm(between)
        up = (n_inf + n_sup) / np.linalg.norm(n_inf + n_sup)
        superior = inferior + 2 * spec.half_height * up
        plates[level, "inferior"], plates[level, "superior"] = (inferior, n_inf), (superior, n_sup)
        centers[level], axes[level] = (inferior + superior) / 2, _axes(up)
        top, top_normal = superior, n_sup

    lateral = 85.0 if spec.hips else 45.0
    low = np.array([-lateral, -75.0, -65.0])
    high = np.array([lateral, 45.0, top[2] + 25.0])
    low[1], high[1] = min(low[1], top[1] - 75), max(high[1], top[1] + 30)
    size = np.ceil((high - low) / h).astype(int)
    hu = np.full(size, spec.hu_soft, dtype=np.float32)
    labels, bodies, tissue, discs = (np.zeros(size, dtype=np.uint8) for _ in range(4))

    given = bumps = None
    if spec.label_error_mm:
        given = np.zeros(size, dtype=np.uint8)
        coarse = np.random.default_rng(spec.seed + 1).normal(size=size // 4 + 2)      # 2 mm lattice, blurred to ~4 mm bumps
        coarse = ndimage.gaussian_filter(coarse, 1.0)
        bumps = ndimage.affine_transform(coarse * spec.label_error_mm / coarse.std(), np.full(3, 0.25), output_shape=tuple(size),
                                         order=1).astype(np.float32)

    # discs first; the bones are painted over them
    for lower, upper in [(SACRUM, 24)] + [(k + 1, k) for k in range(23, min(spec.levels) - 1, -1)]:
        a, b = plates[lower, "superior"], plates[upper, "inferior"]
        mid, axis = (a[0] + b[0]) / 2, _axes((a[1] + b[1]) / np.linalg.norm(a[1] + b[1]))
        lo = np.clip(((mid - 28 - low) / h).astype(int), 0, size)
        hi = np.clip(((mid + 28 - low) / h).astype(int), 0, size)
        world = np.stack(np.meshgrid(*[low[k] + h * np.arange(lo[k], hi[k]) for k in range(3)], indexing="ij"), axis=-1)
        q = (world - mid) @ axis.T
        inside = _ellipse_distance(q[..., 0], q[..., 1], spec.half_width, spec.half_depth) < 0
        inside &= ((world - a[0]) @ a[1] > -3) & ((world - b[0]) @ b[1] < 3)
        box = tuple(slice(x, y) for x, y in zip(lo, hi))
        hu[box][inside] = spec.hu_disc
        between = inside & (_plate_distance(world, *a, axes[lower], spec, 1) > 0) & (_plate_distance(world, *b, axes[upper], spec, -1) > 0)
        tissue[box][between], discs[box][between] = 5, upper

    thickness = {}
    for level in spec.levels:
        c, ax = centers[level], axes[level]
        ends = [(*plates[level, "superior"], 1), (*plates[level, "inferior"], -1)]
        body = lambda w, c=c, ax=ax, ends=ends: _body_distance(w, c, ax, ends, spec)
        shape = lambda w, c=c, ax=ax, body=body: np.minimum(body(w), _arch_distance(w, c, ax, spec))
        _render(hu, labels, bodies, tissue, low, h, level, (c - [42, 72, 36], c + [42, 28, 32]), shape, spec.cortex_vertebra, spec, body, given, bumps)
        thickness[level] = spec.cortex_vertebra

    ax, end = axes[SACRUM], (*plates[SACRUM, "superior"], 1)

    def sacrum(w):
        q = w @ ax.T
        taper = np.clip(1 + q[..., 2] / 90, 0.35, 1.0)
        core = np.maximum(_ellipse_distance(q[..., 0] / taper, q[..., 1] / taper, spec.half_width, spec.half_depth) * taper,
                          _plate_distance(w, end[0], end[1], ax, spec, 1))
        core = np.maximum(core, -q[..., 2] - 45)
        ala = np.minimum(_capsule(q, (-18, -4, -16), (-34, -8, -22), 9.0), _capsule(q, (18, -4, -16), (34, -8, -22), 9.0))
        arch = _arch_distance(w, -13 * ax[2], ax, spec, spinous=6.0)
        return np.minimum(np.minimum(core, ala), arch)

    _render(hu, labels, bodies, tissue, low, h, SACRUM, (np.array([-46, -60, -62]), np.array([46, 32, 14])), sacrum, spec.cortex_sacrum, spec,
            None, given, bumps)
    thickness[SACRUM] = spec.cortex_sacrum
    if spec.split_s1:
        axis_z = [low[k] + h * np.arange(size[k]) for k in range(3)]
        height = axis_z[0][:, None, None] * ax[2, 0] + axis_z[1][None, :, None] * ax[2, 1] + axis_z[2][None, None, :] * ax[2, 2]
        for array in (labels, given):
            if array is not None:
                array[(array == SACRUM) & (height > -24)] = S1
    if spec.hips:
        for label_id, x in ((HIP_LEFT, -65.0), (HIP_RIGHT, 65.0)):
            c, half = np.array([x, -5.0, -8.0]), np.array([11.0, 40.0, 48.0])

            def hip(w, c=c, half=half):
                q = (w - c) / half
                f = np.linalg.norm(q, axis=-1)
                return (f - 1) * f / np.maximum(np.linalg.norm(q / half, axis=-1), 1e-6)

            _render(hu, labels, bodies, tissue, low, h, label_id, (c - half - 2, c + half + 2), hip, spec.cortex_hip, spec, None, given, bumps)
            thickness[label_id] = spec.cortex_hip

    # sample onto the scanner grid
    hu = ndimage.gaussian_filter(hu, spec.psf_sigma / h, mode="nearest")
    voxel = np.asarray(spec.voxel, float)
    angle = np.radians(spec.scan_rotation_deg)
    rotation = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    middle, extent = (low + high) / 2, np.abs(rotation.T) @ (high - low)
    count = np.ceil(extent / voxel).astype(int)
    affine = np.eye(4)
    affine[:3, :3] = rotation * voxel
    affine[:3, 3] = middle - affine[:3, :3] @ ((count - 1) / 2)
    matrix, offset = affine[:3, :3] / h, (affine[:3, 3] - low) / h
    ct = ndimage.affine_transform(hu, matrix, offset, output_shape=tuple(count), order=1, cval=spec.hu_soft)
    ct += np.random.default_rng(spec.seed).normal(0, spec.noise_hu, ct.shape).astype(np.float32)
    sample = lambda a: ndimage.affine_transform(a, matrix, offset, output_shape=tuple(count), order=0, cval=0)
    discs[labels > 0] = 0
    kept = {key: value for key, value in plates.items() if key[0] in spec.levels or key[0] == SACRUM}
    truth = {key: {"center": c - (1 if key[1] == "superior" else -1) * n * spec.concavity / 2, "normal": n} for key, (c, n) in kept.items()}
    return Phantom(nib.Nifti1Image(ct, affine), nib.Nifti1Image(sample(labels if given is None else given), affine),
                   nib.Nifti1Image(sample(labels), affine), nib.Nifti1Image(sample(bodies), affine),
                   nib.Nifti1Image(sample(tissue), affine), nib.Nifti1Image(sample(discs), affine),
                   truth, thickness, spec.disc_height + spec.concavity, spec)
