"""Local axes of each vertebra, and the vertebral body separated from its posterior arch.

The spinal canal is the landmark: it is the only hole a vertebra has when sliced across its own axis, and its front
wall is the back of the vertebral body. Slicing has to follow the tilt of the vertebra, so the axes and the body are
found together, over a few rounds.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

SACRUM, S1 = 26, 29
LUMBAR = (20, 21, 22, 23, 24)


@dataclass
class Frame:
    """Patient-specific axes of one bone (unit vectors in world RAS)."""
    center: np.ndarray
    right: np.ndarray
    anterior: np.ndarray
    up: np.ndarray
    canal_found: bool = True

    @property
    def axes(self):
        return np.stack([self.right, self.anterior, self.up])

    def to_local(self, world):
        return (np.asarray(world, float) - self.center) @ self.axes.T

    def to_world(self, local):
        return self.center + np.asarray(local, float) @ self.axes


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def make_frame(center, up, anterior_hint, canal_found=True):
    up = unit(up)
    anterior = unit(anterior_hint - (anterior_hint @ up) * up)
    return Frame(np.asarray(center, float), np.cross(anterior, up), anterior, up, canal_found)


def robust_plane(points, weights=None, rounds=10):
    """Plane through points by iteratively re-weighted least squares (Tukey). Returns (centre, normal with z > 0, residuals)."""
    weights = np.ones(len(points)) if weights is None else weights
    w = weights.copy()
    for _ in range(rounds):
        center = (points * w[:, None]).sum(0) / w.sum()
        _, _, vt = np.linalg.svd((points - center) * np.sqrt(w)[:, None], full_matrices=False)
        normal = vt[2] if vt[2][2] >= 0 else -vt[2]
        residual = (points - center) @ normal
        scale = max(1.4826 * np.median(np.abs(residual)), 0.15)
        w = weights * np.clip(1 - (residual / (4.685 * scale)) ** 2, 0, None) ** 2
    return center, normal, residual


def initial_up(centers, label_id):
    """Direction of the spine at this level from the neighbouring vertebrae; straight up if there are none."""
    above, below = centers.get(label_id - 1), centers.get(label_id + 1)
    here = centers[label_id]
    direction = (above if above is not None else here) - (below if below is not None else here)
    return unit(direction) if np.linalg.norm(direction) > 1 and direction[2] > 0 else np.array([0.0, 0.0, 1.0])


def _reslice(vol, mask, frame, half, step):
    """The mask sampled on a box aligned with the bone's own axes: array[right, anterior, up]."""
    axis = [np.arange(-h, h + step / 2, step) for h in half]
    local = np.stack(np.meshgrid(*axis, indexing="ij"), axis=-1)
    return vol.sample(mask, frame.to_world(local)) > 0.5, axis


def _canal(block, axis, step):
    """Front wall (anterior coordinate) and centre of the spinal canal, or None if no slice shows a closed ring."""
    hole = np.zeros_like(block)
    for k in range(block.shape[2]):
        plane = block[:, :, k]
        if plane.any():
            hole[:, :, k] = ndimage.binary_fill_holes(plane) & ~plane
    hole = ndimage.binary_opening(hole, np.ones((3, 3, 1), bool))
    parts, n = ndimage.label(hole)
    if n == 0:
        return None
    # slicing through a concave endplate also gives a ring; the canal is the hole well behind the body's centre
    behind = [i for i, c in enumerate(ndimage.center_of_mass(hole, parts, range(1, n + 1)), 1) if axis[1][0] + step * c[1] < -12.0]
    if not behind:
        return None
    sizes = np.bincount(parts.ravel())
    hole = parts == max(behind, key=lambda i: sizes[i])
    area = hole.sum(axis=(0, 1)) * step ** 2
    if area.max() < 60:                                          # a nutrient-vessel gap, not a canal
        return None
    index = np.argwhere(hole[:, :, area > 0.5 * area.max()])
    front = np.percentile(axis[1][index[:, 1]], 98) + step / 2
    return float(front), np.array([axis[0][index[:, 0]].mean(), axis[1][index[:, 1]].mean()])


def _open_in_plane(block, step, radius, regrow):
    """Drop anything narrower than 2 x radius across the axis (pedicle stubs, transverse processes).

    The outline that survives in enough slices is kept in all of them: a slice through a concave endplate is only a thin
    rim, and that rim is what sets the endplate's orientation.
    """
    far = (step, step, 1e4)                                      # distances within each slice only
    padded = np.pad(block, ((1, 1), (1, 1), (0, 0)))
    core = ndimage.distance_transform_edt(padded, sampling=far) > radius
    if not core.any():
        return block
    near = ndimage.distance_transform_edt(~core, sampling=far) <= radius + regrow
    slices = max(int(padded.any(axis=(0, 1)).sum()), 1)
    return (padded & (near.sum(axis=2, keepdims=True) > 0.15 * slices))[1:-1, 1:-1]


def _largest(mask):
    parts, n = ndimage.label(mask)
    if n < 2:
        return mask
    sizes = np.bincount(parts.ravel())
    sizes[0] = 0
    return parts == sizes.argmax()


def _end_normal(block, axis, top):
    """Normal (local axes) of the upper or lower surface of a body block, from its central columns."""
    has = block.any(axis=2)
    inner = ndimage.distance_transform_edt(np.pad(has, 1))[1:-1, 1:-1] * (axis[0][1] - axis[0][0]) > 4.0
    if inner.sum() < 50:
        return np.array([0.0, 0.0, 1.0])
    flipped = block[:, :, ::-1] if top else block
    first = flipped.argmax(axis=2)
    height = axis[2][::-1][first] if top else axis[2][first]
    r, a = np.meshgrid(axis[0], axis[1], indexing="ij")
    return robust_plane(np.stack([r[inner], a[inner], height[inner]], axis=1))[1]


def segment_body(vol, label_id, centers, rounds=4, fine_step=0.8):
    """(Frame, body mask on the volume's grid) for one lumbar vertebra. A label without an arch is returned whole."""
    mask = vol.labels == label_id
    field = mask.astype(np.float32)
    inside = np.argwhere(mask)
    depth = ndimage.distance_transform_edt(mask[tuple(slice(a, b + 1) for a, b in zip(inside.min(0), inside.max(0)))])
    thickest = inside.min(0) + np.array(np.unravel_index(ndimage.gaussian_filter(depth, 3).argmax(), depth.shape))
    frame = make_frame(vol.to_world(thickest), initial_up(centers, label_id), np.array([0.0, 1.0, 0.0]))
    half = (50.0, 65.0, 30.0)
    for round_index in range(rounds):
        step = fine_step if round_index >= rounds - 2 else 2 * fine_step      # early rounds only steer the axes
        block, axis = _reslice(vol, field, frame, half, step)
        canal = _canal(block, axis, step)
        body = block.copy()
        if canal is not None:
            body[:, axis[1] < canal[0], :] = False
        else:                                                    # broken ring or body-only label: use the body's own size
            width = ndimage.distance_transform_edt(block[np.abs(axis[0]) < 4].any(0)) * step
            body[:, axis[1] < -1.5 * max(width.max(), 9.0), :] = False
        body = _largest(_open_in_plane(body, step, radius=9.0, regrow=1.5))
        normals = [_end_normal(body, axis, top) for top in (True, False)]
        up = frame.axes.T @ unit(unit(normals[0]) + unit(normals[1]))
        middle = np.array([axis[k][np.argwhere(body)[:, k]].mean() for k in range(3)])
        forward = frame.anterior
        if canal is not None:                                    # straight ahead = from the canal to the body
            forward = frame.axes.T @ np.array([middle[0] - canal[1][0], middle[1] - canal[1][1], 0.0])
        if round_index == rounds - 1:
            break
        frame = make_frame(frame.to_world(middle), up, forward, canal is not None)
    # back to the volume's grid; the answer never leaves the original label
    index = np.argwhere(mask)
    local = frame.to_local(vol.to_world(index))
    where = ((local + np.array(half)) / step).T
    keep = ndimage.map_coordinates(body.astype(np.float32), where, order=1) >= 0.5
    out = np.zeros_like(mask)
    out[tuple(index[keep].T)] = True
    frame.canal_found = canal is not None
    return frame, _largest(out)


def segment_bodies(vol, ids=LUMBAR):
    """({id: Frame}, {id: mask}, {id: reason}) for the lumbar vertebrae present in the label map."""
    present = set(np.unique(vol.labels).tolist())
    centers = {}
    for i in ids:
        if i in present:
            centers[i] = vol.to_world(ndimage.center_of_mass(vol.labels == i))
    frames, bodies, failed = {}, {}, {}
    for i in centers:
        try:
            frames[i], bodies[i] = segment_body(vol, i, centers)
        except (ValueError, IndexError, np.linalg.LinAlgError) as exc:
            failed[i] = f"{type(exc).__name__}: {exc}"
    return frames, bodies, failed
