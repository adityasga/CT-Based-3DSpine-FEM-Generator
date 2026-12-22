"""CT + label map -> one isotropic, patient-aligned grid with normalised intensities, and voxel clean-up.

This runs after the whole-bone model, never before it: the pretrained networks expect raw Hounsfield units and do
their own resampling and scaling.
"""
from dataclasses import dataclass, field

import nibabel as nib
import numpy as np
from scipy import ndimage

HU_WINDOW = (-200.0, 1500.0)
OUTSIDE_HU = -1024.0


@dataclass
class Volume:
    """Everything on one grid whose axes are patient right / anterior / superior: world = origin + spacing * index."""
    hu: np.ndarray                       # raw Hounsfield units
    norm: np.ndarray                     # clipped to the window and scaled to 0..1
    labels: np.ndarray                   # whole-bone label IDs
    origin: np.ndarray
    spacing: float
    window: tuple = HU_WINDOW
    source_spacing: np.ndarray = field(default_factory=lambda: np.ones(3))  # original voxel size along right / anterior / superior
    truncated: set = field(default_factory=set)                             # bones cut by the edge of the scan

    @property
    def affine(self):
        affine = np.diag([self.spacing] * 3 + [1.0])
        affine[:3, 3] = self.origin
        return affine

    def to_world(self, index):
        return self.origin + self.spacing * np.asarray(index, float)

    def to_index(self, world):
        return (np.asarray(world, float) - self.origin) / self.spacing

    def sample(self, array, world, order=1):
        """Interpolate `array` at world points of shape (..., 3)."""
        world = np.asarray(world, float)
        index = self.to_index(world.reshape(-1, 3)).T
        return ndimage.map_coordinates(array, index, order=order, mode="nearest").reshape(world.shape[:-1])

    def to_hu(self, normalised):
        return self.window[0] + np.asarray(normalised) * (self.window[1] - self.window[0])


def normalize_hu(hu, window=HU_WINDOW):
    low, high = window
    return ((np.clip(hu, low, high) - low) / (high - low)).astype(np.float32)


def touches_edge(labels, ids):
    """IDs whose voxels reach the first or last plane of the scan: that bone is incomplete."""
    faces = [labels[(slice(None),) * axis + (side,)] for axis in range(3) for side in (0, -1)]
    present = set().union(*(np.unique(face).tolist() for face in faces))
    return {i for i in ids if i in present}


def preprocess_case(ct_img, label_img, ids, spacing=0.8, window=HU_WINDOW, margin_mm=15.0, shift_mm=(0.0, 0.0, 0.0)):
    """Resample to isotropic voxels aligned with the patient axes, cropped to the bones in `ids` plus a margin.

    The CT is interpolated linearly. Each bone's mask is interpolated on its own and the strongest wins, which
    avoids the staircase that nearest-neighbour label resampling leaves on anisotropic scans.
    shift_mm moves the output grid by a sub-voxel amount (used by the repeatability check).
    """
    label_data = np.asanyarray(label_img.dataobj)
    if label_data.ndim > 3:
        label_data = label_data[..., 0]
    if label_data.dtype != np.uint8:                           # every ID used here fits; uint8 keeps large scans quick
        label_data = np.clip(np.rint(label_data), 0, 255).astype(np.uint8)
    if ct_img.shape[:3] != label_data.shape or not np.allclose(ct_img.affine, label_img.affine, atol=1e-3):
        raise ValueError("CT and label map are on different grids")
    affine = ct_img.affine
    boxes = {i: b for i, b in enumerate(ndimage.find_objects(label_data, max_label=max(ids)), 1) if b is not None and i in ids}
    if not boxes:
        raise ValueError("none of the requested bones are in the label map")

    def corners(low, high):
        grid = np.array(np.meshgrid(*zip(low, high), indexing="ij")).reshape(3, -1).T
        return nib.affines.apply_affine(affine, grid)

    points = np.vstack([corners([s.start for s in b], [s.stop - 1 for s in b]) for b in boxes.values()])
    scan = corners([0, 0, 0], np.array(label_data.shape) - 1)
    low = np.maximum(points.min(axis=0) - margin_mm, scan.min(axis=0))
    high = np.minimum(points.max(axis=0) + margin_mm, scan.max(axis=0))
    origin = low + np.asarray(shift_mm, float)
    shape = tuple(np.maximum(np.floor((high - low) / spacing).astype(int) + 1, 1))
    to_source = np.linalg.inv(affine)
    matrix = to_source[:3, :3] * spacing
    offset = to_source[:3, :3] @ origin + to_source[:3, 3]

    ct = np.asanyarray(ct_img.dataobj, dtype=np.float32)
    ct = ct[..., 0] if ct.ndim > 3 else ct
    hu = ndimage.affine_transform(ct, matrix, offset, output_shape=shape, order=1, cval=OUTSIDE_HU)

    best, labels = np.full(shape, 0.5, dtype=np.float32), np.zeros(shape, dtype=np.uint8)
    for label_id, box in boxes.items():
        start = np.array([max(s.start - 1, 0) for s in box])
        crop = tuple(slice(a, s.stop + 1) for a, s in zip(start, box))
        inside = (nib.affines.apply_affine(affine, np.array(np.meshgrid(*[(s.start - 1, s.stop) for s in box], indexing="ij")).reshape(3, -1).T)
                  - origin) / spacing
        lo = np.clip(np.floor(inside.min(axis=0)).astype(int), 0, shape)
        hi = np.clip(np.ceil(inside.max(axis=0)).astype(int) + 1, 0, shape)
        target = tuple(slice(a, b) for a, b in zip(lo, hi))
        weight = ndimage.affine_transform((label_data[crop] == label_id).astype(np.float32), matrix,
                                          offset + matrix @ lo - start, output_shape=tuple(hi - lo), order=1)
        wins = weight >= best[target]
        labels[target][wins] = label_id
        best[target][wins] = weight[wins]

    zooms = np.linalg.norm(affine[:3, :3], axis=0)
    direction = np.abs(affine[:3, :3] / zooms)                 # how much of each source axis lies along each patient axis
    source = np.sqrt((direction ** 2) @ (zooms ** 2))
    return Volume(hu, normalize_hu(hu, window), labels, origin, float(spacing), tuple(window), source,
                  touches_edge(label_data, boxes))


def clean_labels(labels, ids, closing_voxels=1, min_voxels=50):
    """Per bone: seal pinholes, keep the largest piece, fill cavities. Never takes voxels from another bone.

    Returns (labels, log) where log[id] counts the voxels removed as islands and added as fill.
    """
    out, log = np.zeros_like(labels), {}
    face = ndimage.generate_binary_structure(3, 1)
    boxes = ndimage.find_objects(labels)
    for label_id in ids:
        box = boxes[label_id - 1] if label_id <= len(boxes) else None
        if box is None:
            continue
        grown = tuple(slice(max(s.start - 3, 0), s.stop + 3) for s in box)
        raw = labels[grown] == label_id
        mask = np.pad(raw, closing_voxels + 1)
        if closing_voxels:
            mask = ndimage.binary_closing(mask, face, iterations=closing_voxels)
        parts, n = ndimage.label(mask, structure=face)
        if n > 1:
            sizes = np.bincount(parts.ravel())
            sizes[0] = 0
            mask = parts == sizes.argmax()
        mask = ndimage.binary_fill_holes(mask)
        trim = closing_voxels + 1
        mask = mask[trim:-trim, trim:-trim, trim:-trim]
        mask &= raw | (labels[grown] == 0)
        if mask.sum() < min_voxels:
            log[label_id] = {"pieces": int(n), "removed_voxels": int(raw.sum()), "filled_voxels": 0}
            continue
        out[grown][mask] = label_id
        log[label_id] = {"pieces": int(n), "removed_voxels": int((raw & ~mask).sum()), "filled_voxels": int((mask & ~raw).sum())}
    return out, log
