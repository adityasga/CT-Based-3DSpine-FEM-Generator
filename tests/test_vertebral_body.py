import numpy as np
from conftest import IDS, load

from spine_mesh_pipeline.preprocess import preprocess_case
from spine_mesh_pipeline.vertebral_body import robust_plane, segment_bodies


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def angle(a, b):
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))


def test_body_and_axes_match_the_phantom(phantom, volume):
    frames, bodies, failed = segment_bodies(volume)
    truth = preprocess_case(phantom.ct_img, phantom.label_img, IDS)
    body = volume.sample(phantom_body(phantom, volume), volume.to_world(np.argwhere(np.ones_like(volume.labels))), order=0)
    body = np.rint(body).astype(int).reshape(volume.labels.shape)
    assert not failed and truth.labels.shape == volume.labels.shape
    for level in (23, 24):
        assert dice(bodies[level], body == level) > 0.93
        ends = phantom.endplates[level, "superior"]["normal"] + phantom.endplates[level, "inferior"]["normal"]
        assert angle(frames[level].up, ends / np.linalg.norm(ends)) < 3
        assert frames[level].canal_found and frames[level].anterior[1] > 0.8 and frames[level].right[0] > 0.9


def phantom_body(phantom, volume):
    from scipy import ndimage
    inverse = np.linalg.inv(phantom.body_img.affine)
    return ndimage.affine_transform(np.asarray(phantom.body_img.dataobj), inverse[:3, :3] * volume.spacing,
                                    inverse[:3, :3] @ volume.origin + inverse[:3, 3], output_shape=volume.labels.shape, order=0)


def test_body_only_labels_are_kept_whole(phantom):
    vol = load(phantom, labels=phantom.body_img)
    frames, bodies, _ = segment_bodies(vol)
    assert (bodies[24].sum() / (vol.labels == 24).sum()) > 0.97 and not frames[24].canal_found


def test_missing_levels_are_skipped(volume):
    from dataclasses import replace
    vol = replace(volume, labels=np.where(volume.labels == 23, 0, volume.labels))
    assert set(segment_bodies(vol)[1]) == {24}


def test_robust_plane_ignores_a_spur():
    rng = np.random.default_rng(0)
    p = np.column_stack([rng.uniform(-20, 20, (2000, 2)), rng.normal(0, 0.2, 2000)])
    p[p[:, 1] > 16, 2] += 5
    assert angle(robust_plane(p)[1], np.array([0, 0, 1.0])) < 0.5
