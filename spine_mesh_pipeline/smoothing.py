"""Laplacian surface smoothing that gives back the volume it takes.

Plain Laplacian smoothing pulls every vertex towards its neighbours' average, so convex bone shrinks a little on
each pass. Here the lost volume is returned afterwards by a uniform offset along the vertex normals, and no vertex
may end up further than `max_move` from where it started, so thin processes and endplate rims survive.
"""
import numpy as np
from scipy import sparse

from .meshing import signed_volume


def adjacency(n_vertices, faces):
    """Row-normalised vertex adjacency: (A @ x)[i] is the mean of x over the neighbours of vertex i."""
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    links = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(n_vertices, n_vertices))
    links = ((links + links.T) > 0).astype(float)
    degree = np.asarray(links.sum(axis=1)).ravel()
    return sparse.diags(1.0 / np.maximum(degree, 1)) @ links


def vertex_normals(vertices, faces):
    """Area-weighted outward unit normals (the faces must be wound outwards)."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    face_normals = np.cross(b - a, c - a)
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def surface_area(vertices, faces):
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def laplacian_smooth(vertices, faces, iterations=15, lamb=0.5, max_move=None):
    """Smoothed copy of `vertices`; `faces` stay valid. max_move in mm (None = unlimited)."""
    vertices = np.asarray(vertices, dtype=float)
    if iterations <= 0 or len(faces) == 0:
        return vertices.copy()
    neighbours, start, moved = adjacency(len(vertices), faces), vertices, vertices.copy()
    volume = signed_volume(start, faces)
    for _ in range(iterations):
        moved += lamb * (neighbours @ moved - moved)

    def limited(points):
        if max_move is None:
            return points
        step = points - start
        length = np.linalg.norm(step, axis=1, keepdims=True)
        return start + step * np.minimum(1.0, max_move / np.maximum(length, 1e-12))

    moved = limited(moved)
    for _ in range(4):
        missing = volume - signed_volume(moved, faces)
        moved = limited(moved + vertex_normals(moved, faces) * missing / surface_area(moved, faces))
    return moved
