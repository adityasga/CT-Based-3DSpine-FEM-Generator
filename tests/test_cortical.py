import numpy as np
import pytest
from scipy.special import ndtr

from spine_mesh_pipeline.cortical import (CORTICAL, STEP_MM, TRABECULAR, CortexParams, bone_surface, calibrate, fit_profiles,
                                          fit_thickness, reach_inside, snap_and_label)
from spine_mesh_pipeline.phantom import PhantomSpec, make_phantom
from spine_mesh_pipeline.smoothing import vertex_normals


def profile(edge, t, sigma=0.6, y=(40, 1300, 200), noise=0.0, n=200):
    x = np.arange(-2, 4.5 + STEP_MM / 2, STEP_MM)
    a, b = ndtr((x - edge) / sigma), ndtr((x - edge - t) / sigma)
    clean = y[0] * (1 - a) + y[1] * (a - b) + y[2] * b
    return clean + np.random.default_rng(0).normal(0, noise, (n, len(x))), x


@pytest.mark.parametrize("t", [0.3, 0.5, 1.0, 2.0])
def test_profile_thickness_below_and_above_the_blur(t):
    y, x = profile(0.35, t, noise=15)
    fit = fit_profiles(y, x, 0.6, 1300, 3.0, 130)
    assert abs(np.median(fit.thickness) - t) < 0.1 and abs(np.median(fit.edge) - 0.35) < 0.1 and fit.ok.mean() > 0.95


def test_no_cortex_means_zero_thickness_and_a_flat_profile_is_rejected():
    y, x = profile(0.0, 0.0)
    assert np.median(fit_profiles(y, x, 0.6, 1300, 3.0, 130).thickness) < 0.05
    solid = np.full((10, len(x)), 1200.0)
    assert not fit_profiles(solid, x, 0.6, 1300, 3.0, 130).ok.any()


@pytest.mark.parametrize("t", [0.5, 1.0, 2.0])
def test_thickness_in_a_scan(t):
    from conftest import load
    ph = make_phantom(PhantomSpec(levels=(24,), hips=False, cortex_vertebra=t))
    vol = load(ph)
    mask = vol.labels == 24
    surface = bone_surface(mask, vol)
    normals = vertex_normals(*surface)
    half = reach_inside(mask, vol, surface[0], -normals) / 2
    density, blur = calibrate(vol, [(surface[0], normals, half)], CortexParams(cortical_hu=1300))
    tmap = fit_thickness(vol, mask, surface, density, blur, CortexParams(), 3.0)
    assert abs(np.median(tmap.thickness[tmap.measured]) - t) < 0.25
    assert tmap.measured.mean() > 0.5
    bone, tissue = snap_and_label(mask, vol, tmap)
    assert set(np.unique(tissue[bone])) == {CORTICAL, TRABECULAR} and not tissue[~bone].any()


def test_unusable_ct_falls_back_to_the_default(volume):
    from dataclasses import replace
    vol = replace(volume, norm=np.full_like(volume.norm, 0.5))
    mask = vol.labels == 24
    tmap = fit_thickness(vol, mask, bone_surface(mask, vol), 1300, 0.6, CortexParams(default_mm=0.9), 3.0)
    assert not tmap.measured.any() and np.median(tmap.thickness) == pytest.approx(0.9)


def test_snapping_repairs_label_boundary_errors():
    from conftest import load
    from spine_mesh_pipeline.detail_quality import dice, on_grid
    ph = make_phantom(PhantomSpec(levels=(24,), hips=False, label_error_mm=0.6))
    vol = load(ph)
    mask = vol.labels == 24
    truth = on_grid(ph.truth_img, vol.affine, mask.shape) == 24
    tmap = fit_thickness(vol, mask, bone_surface(mask, vol), 1300, 0.6, CortexParams(), 3.0)
    bone, _ = snap_and_label(mask, vol, tmap, blocked=(vol.labels > 0) & ~mask)
    assert dice(bone, truth) > dice(mask, truth) + 0.01
    assert not (bone & (vol.labels == 26)).any()


def test_snapping_keeps_the_label_maps_own_outline_convention():
    """Published labels sit outside the CT edge on purpose; evening out must not shrink the bone to that edge."""
    from conftest import load
    from scipy import ndimage
    vol = load(make_phantom(PhantomSpec(levels=(24,), hips=False)))
    mask = ndimage.binary_dilation(vol.labels == 24) & (vol.labels != 26)
    tmap = fit_thickness(vol, mask, bone_surface(mask, vol), 1300, 0.6, CortexParams(), 3.0)
    assert 0.3 < tmap.offset < 1.1
    bone, tissue = snap_and_label(mask, vol, tmap, blocked=(vol.labels > 0) & ~mask)
    assert abs(bone.sum() / mask.sum() - 1) < 0.05
    kept, _ = snap_and_label(mask, vol, tmap, snap=False)
    assert np.array_equal(kept, mask)
