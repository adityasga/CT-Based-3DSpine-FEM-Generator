import nibabel as nib
import numpy as np
import pytest
from conftest import IDS, load
from scipy import ndimage

from spine_mesh_pipeline.phantom import PhantomSpec, make_phantom
from spine_mesh_pipeline.preprocess import clean_labels, normalize_hu, preprocess_case


def test_phantom_has_the_requested_bones_and_densities(phantom):
    labels, ct = np.asarray(phantom.label_img.dataobj), phantom.ct_img.get_fdata()
    assert set(np.unique(labels)) == {0, 23, 24, 26}
    deep = ndimage.distance_transform_edt(labels == 24, sampling=phantom.spec.voxel) > 5
    assert abs(ct[deep].mean() - phantom.spec.hu_trabecular) < 15


def test_window_maps_to_zero_and_one():
    np.testing.assert_allclose(normalize_hu(np.array([-1024, -200, 650, 1500, 3000.0])), [0, 0, 0.5, 1, 1])


def test_isotropic_patient_aligned_grid(volume):
    assert np.allclose(volume.affine[:3, :3], np.eye(3) * 0.8)
    assert volume.hu.shape == volume.norm.shape == volume.labels.shape
    assert 0 <= volume.norm.min() and volume.norm.max() <= 1


@pytest.mark.parametrize("codes", ["LPS", "PIR"])
def test_stored_axis_order_does_not_matter(phantom, volume, codes):
    turn = nib.orientations.ornt_transform(nib.orientations.io_orientation(phantom.ct_img.affine), nib.orientations.axcodes2ornt(codes))
    vol = preprocess_case(phantom.ct_img.as_reoriented(turn), phantom.label_img.as_reoriented(turn), IDS)
    np.testing.assert_allclose(vol.origin, preprocess_case(phantom.ct_img, phantom.label_img, IDS).origin, atol=1e-3)
    np.testing.assert_allclose(vol.source_spacing, volume.source_spacing, atol=1e-3)


def test_label_volume_survives_resampling(phantom, volume):
    before = (np.asarray(phantom.label_img.dataobj) == 24).sum() * np.prod(phantom.spec.voxel)
    after = (volume.labels == 24).sum() * volume.spacing ** 3
    assert abs(after / before - 1) < 0.02


def test_cleaning_removes_islands_and_fills_holes():
    labels = np.zeros((40, 40, 40), np.uint8)
    labels[5:30, 5:30, 5:30] = 24
    labels[15:19, 15:19, 15:19] = 0
    labels[35:38, 35:38, 35:38] = 24
    cleaned, log = clean_labels(labels, [24])
    assert cleaned[16, 16, 16] == 24 and cleaned[36, 36, 36] == 0
    assert log[24]["removed_voxels"] == 27 and log[24]["filled_voxels"] == 64


def test_bone_cut_by_the_scan_edge_is_flagged(phantom):
    ct, labels = (img.slicer[:, :, 60:] for img in (phantom.ct_img, phantom.label_img))
    vol = preprocess_case(ct, labels, IDS)
    assert 26 in vol.truncated and 23 not in vol.truncated


def test_mismatched_grids_are_refused(phantom):
    with pytest.raises(ValueError, match="different grids"):
        preprocess_case(phantom.ct_img, phantom.label_img.slicer[:, :, 1:], IDS)
