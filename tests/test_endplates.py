from dataclasses import replace

import numpy as np
import pytest
from conftest import load

from spine_mesh_pipeline.endplates import alignment, disc_metrics, find_endplates, segment_discs, tilts
from spine_mesh_pipeline.phantom import PhantomSpec, make_phantom
from spine_mesh_pipeline.vertebral_body import SACRUM, segment_bodies

CORTEX = dict(blur=0.6, density=1300.0, max_mm=3.0, max_residual=130.0, default=1.0)


def run(vol):
    frames, bodies, _ = segment_bodies(vol)
    bones = {i: vol.labels == i for i in (23, 24)} | {SACRUM: np.isin(vol.labels, (26, 29))}
    return find_endplates(vol, bones, frames, bodies, CORTEX)


def angle(a, b):
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))


def check(phantom, plates, keys):
    for key in keys:
        truth, plate = phantom.endplates[key], plates[key]
        assert angle(plate.frame.up, truth["normal"]) < 1.5, key
        surface = plate.points()
        distance = abs((surface.mean(0) - truth["center"]) @ truth["normal"])
        assert distance < 0.5, (key, distance)


@pytest.fixture(scope="module")
def plates(volume):
    found, failed = run(volume)
    assert not failed
    return found


def test_orientation_and_position(phantom, plates):
    check(phantom, plates, phantom.endplates)


def test_size_and_shape(phantom, plates):
    m = plates[24, "superior"].metrics
    assert abs(m["width_mm"] - 44) < 3 and abs(m["depth_mm"] - 32) < 3
    assert abs(m["concavity_mm"] - phantom.spec.concavity) < 0.6
    assert abs(m["thickness_mm"] - phantom.spec.cortex_vertebra) < 0.25
    assert m["measured_pct"] > 80


def test_discs(phantom, volume, plates):
    discs = segment_discs(volume, plates)
    assert set(np.unique(discs)) == {0, 23, 24} and not (discs.astype(bool) & (volume.labels > 0)).any()
    for row in disc_metrics(volume, plates, discs):
        assert abs(row["height_mean_mm"] - phantom.disc_height) < 0.8
        assert abs(row["mean_HU"] - phantom.spec.hu_disc) < 40
    wedge = {r["disc"]: r["wedge_deg"] for r in disc_metrics(volume, plates, discs)}
    assert abs(wedge["L5-S1"] - 14) < 2


def test_alignment_matches_the_built_in_angles(plates):
    a = alignment(plates)
    assert abs(a["sacral_slope_deg"] - 38) < 1.5 and abs(a["lordosis_L4_S1_deg"] - 32) < 2


def test_missing_level_gives_no_disc_across_the_gap(volume):
    vol = replace(volume, labels=np.where(volume.labels == 24, 0, volume.labels))
    found, failed = run(vol)
    assert set(found) == {(23, "superior"), (23, "inferior")} and "S1_superior" in failed
    assert not segment_discs(vol, found).any()


@pytest.mark.parametrize("change", [dict(split_s1=True), dict(scan_rotation_deg=20.0, voxel=(0.6, 0.6, 1.5))])
def test_split_sacrum_and_oblique_scan(change):
    phantom = make_phantom(PhantomSpec(levels=(24,), hips=False, **change))
    vol = load(phantom)
    found, failed = run(vol)
    assert not failed
    check(phantom, found, phantom.endplates)


def test_tilt_signs():
    assert tilts(np.array([0.0, 0.5, 0.866]))[0] == pytest.approx(30, abs=0.1)
