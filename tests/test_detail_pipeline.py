"""End to end on the small phantom: files, resume, scores, checks, repeatability, report."""
import csv
import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from conftest import load  # noqa: F401  (puts the repository on sys.path)
from spine_mesh_pipeline.detail_pipeline import DetailParams, detail_all, detail_dir, segment_detail
from spine_mesh_pipeline.detail_quality import dice, intrinsic_checks, on_grid, overlap, phantom_scores, repeatability
from spine_mesh_pipeline.detail_report import detail_section, write_detail_report


@pytest.fixture(scope="module")
def detail(phantom):
    return segment_detail(phantom.ct_img, phantom.label_img)


@pytest.fixture(scope="module")
def project(phantom, tmp_path_factory):
    """A project folder with one case, a good copy of its labels and a method that swapped L4 and L5."""
    out = tmp_path_factory.mktemp("project")
    data = np.asarray(phantom.label_img.dataobj)
    swapped = data.copy()
    swapped[data == 23], swapped[data == 24] = 24, 23
    for path, img in ((out / "source_nifti/ct/p1_ct.nii.gz", phantom.ct_img), (out / "source_nifti/labels/p1_label.nii.gz", phantom.label_img),
                      (out / "segmentations/swapped/p1_label.nii.gz", nib.Nifti1Image(swapped, phantom.label_img.affine))):
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(img, str(path))
    case = {"sample_index": 1, "volume_id": "p1", "ct_file": "ct/p1_ct.nii.gz", "label_file": "labels/p1_label.nii.gz"}
    missing = {**case, "sample_index": 2, "volume_id": "p2", "ct_file": "ct/p2_ct.nii.gz", "label_file": "labels/p2_label.nii.gz"}
    table = detail_all(out, ["ground_truth", "swapped"], [case, missing], workers=2)
    return out, case, table


def test_dice_by_hand():
    a, b = np.zeros((4, 4, 4), bool), np.zeros((4, 4, 4), bool)
    a[:2], b[1:3] = True, True                       # 32 voxels each, 16 shared
    assert dice(a, b) == 0.5 and dice(a, a) == 1.0 and dice(a, ~a) == 0.0 and np.isnan(dice(a & ~a, a & ~a))
    assert overlap(a, b)["precision"] == 0.5 and overlap(a, b)["volume_diff_pct"] == 0.0


def test_on_grid_returns_labels_after_a_flip_and_resample():
    data = np.zeros((40, 40, 40), np.uint8)
    data[8:20, 8:30, 10:30], data[20:32, 8:30, 10:30] = 24, 200
    flipped = nib.Nifti1Image(data[::-1], np.array([[-1.0, 0, 0, 39], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
    assert np.array_equal(on_grid(flipped, np.eye(4), data.shape), data)
    fine = on_grid(nib.Nifti1Image(data, np.eye(4)), np.diag([0.5, 0.5, 0.5, 1]), (80, 80, 80))
    assert set(np.unique(fine)) == {0, 24, 200} and dice(fine[::2, ::2, ::2] == 24, data == 24) > 0.99


def test_known_geometry_is_recovered(detail, phantom):
    table = pd.DataFrame(phantom_scores(detail, phantom))
    worst = table.assign(error=table["error"].abs()).groupby("measure")["error"].max()
    assert worst["endplate_angle_deg"] < 1 and worst["endplate_position_mm"] < 0.4 and worst["disc_height_mm"] < 0.5
    assert worst["cortical_thickness_mm"] < 0.3
    found = table[table["measure"] == "dice"].set_index("structure")["value"]
    assert found["vertebra_L5"] > 0.95 and found["body_L5"] > 0.95 and found["disc_L4-L5"] > 0.93
    assert found["cortical_vertebra_L5"] > 0.7 and found["trabecular_vertebra_L5"] > 0.93


def test_checks_pass_on_a_good_result_and_catch_bad_ones(detail, phantom):
    good = pd.DataFrame(intrinsic_checks(detail))
    assert set(good[~good["passed"]]["check"]) == {"cortical_density_measured"}, good[~good["passed"]].to_string()   # no hips here

    shifted = np.roll(np.asarray(phantom.label_img.dataobj), 8, axis=0)           # labels 4 mm or more beside the bone
    bad = pd.DataFrame(intrinsic_checks(segment_detail(phantom.ct_img, nib.Nifti1Image(shifted, phantom.label_img.affine))))
    assert not bad[bad["check"] == "surface_on_bone_edge_pct"]["passed"].any()

    flat = nib.Nifti1Image(np.full(phantom.ct_img.shape, 300, np.float32), phantom.ct_img.affine)
    blank = pd.DataFrame(intrinsic_checks(segment_detail(flat, phantom.label_img)))
    assert not blank[blank["check"].isin(["thickness_measured_pct", "cortical_minus_trabecular_HU"])]["passed"].any()


def test_repeatability_is_perfect_for_identical_runs_and_sees_changes(detail, phantom):
    same = pd.DataFrame(repeatability(lambda *a: detail, detail, 1))
    assert (same[same["measure"] == "dice"]["worst"] == 1).all() and (same[same["measure"] != "dice"]["worst"].abs() < 1e-3).all()
    again = pd.DataFrame(repeatability(lambda n, s, seed: segment_detail(phantom.ct_img, phantom.label_img, None, n, s, seed), detail, 1))
    values = again[again["measure"] == "dice"]["worst"]
    assert values.max() < 1 and values.min() > 0.6
    assert again[again["measure"] == "endplate_angle_deg"]["worst"].max() < 1


def test_files_and_scores(project):
    out, case, table = project
    folder = detail_dir(out, "ground_truth", case)
    for name in ("p1_ct_norm.nii.gz", "p1_bones.nii.gz", "p1_bodies.nii.gz", "p1_tissue.nii.gz", "endplates.csv", "discs.csv", "checks.csv",
                 "overlay.png", "surfaces/vertebra_L5.vtp", "surfaces/endplate_L5_superior.stl", "surfaces/disc_L4-L5.stl"):
        assert (folder / name).exists(), name
    norm = nib.load(str(folder / "p1_ct_norm.nii.gz"))
    assert np.allclose(norm.header.get_zooms(), 0.8) and 0 <= np.asarray(norm.dataobj).min() and np.asarray(norm.dataobj).max() <= 1
    status = table.set_index(["method", "volume_id"])["status"]
    assert status["ground_truth", "p1"] == status["swapped", "p1"] == "completed" and status["ground_truth", "p2"].startswith("missing")

    scores = pd.read_csv(out / "evaluation/detail_dice.csv").set_index(["reference", "method", "structure"])["dice"]
    assert scores["published_labels", "ground_truth", "vertebra_L5"] > 0.95
    assert scores["published_labels", "swapped", "vertebra_L5"] < 0.1 and scores["published_labels", "swapped", "sacrum_with_S1"] > 0.95


def test_finished_cases_are_kept(project, capsys):
    out, case, _ = project
    done = detail_dir(out, "ground_truth", case) / "detail.json"
    before = done.stat().st_mtime_ns
    detail_all(out, ["ground_truth"], [case], workers=1)
    assert done.stat().st_mtime_ns == before and "other settings" not in capsys.readouterr().out
    detail_all(out, ["ground_truth"], [case], DetailParams(spacing_mm=1.0), workers=1)
    assert done.stat().st_mtime_ns == before and "other settings" in capsys.readouterr().out


def test_report_section(project, tmp_path):
    out, case, _ = project
    detail_all(out, ["ground_truth", "swapped"], [case, {**case, "sample_index": 2, "volume_id": "p2", "ct_file": "none.nii.gz"}], workers=1)
    text = detail_section(out)
    assert "published labels" in text and "L5" in text and "did not finish" in text
    assert write_detail_report(out).read_text().startswith("<!doctype html>")
    assert detail_section(tmp_path) == ""            # stage never run: report.html stays as it was
