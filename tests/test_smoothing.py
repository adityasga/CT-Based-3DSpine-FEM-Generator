import numpy as np
from skimage.measure import marching_cubes

from spine_mesh_pipeline.meshing import orient_outward, signed_volume
from spine_mesh_pipeline.smoothing import laplacian_smooth


def voxel_sphere(radius=12):
    x = np.arange(-15, 16)
    mask = sum(np.meshgrid(x ** 2, x ** 2, x ** 2, indexing="ij")) <= radius ** 2
    v, f, _, _ = marching_cubes(mask.astype(np.float32), 0.49)
    return orient_outward(v.astype(float) - 15, f.astype(np.int64))


def test_smoother_without_losing_volume():
    v, f = voxel_sphere()
    s = laplacian_smooth(v, f)
    assert abs(signed_volume(s, f) / signed_volume(v, f) - 1) < 1e-3
    assert np.linalg.norm(s, axis=1).std() < 0.5 * np.linalg.norm(v, axis=1).std()


def test_no_vertex_moves_further_than_allowed():
    v, f = voxel_sphere()
    s = laplacian_smooth(v, f, iterations=50, max_move=0.3)
    assert np.linalg.norm(s - v, axis=1).max() <= 0.3 + 1e-9
