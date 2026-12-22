"""The detailed-segmentation part of the HTML report, built from <out>/evaluation/detail_*.csv."""
from pathlib import Path

import pandas as pd

from .labels_specs import GROUND_TRUTH

PARTS = ["whole bone", "vertebral body", "disc", "cortical bone", "trabecular bone"]
REFERENCES = {
    "published_labels": ("Dice against the dataset's published labels",
                         "Whole bones only: the dataset has no labels for the finer parts. <code>dice input</code> scores the label map as it came "
                         "in, <code>dice</code> after cleaning (and <code>--snap-to-ct</code>, if used). For <code>ground_truth</code> this "
                         "only shows how little those steps changed the published outline."),
    "vertebrae_body_model": ("Dice against an independent vertebral-body and disc model",
                             "TotalSegmentator's <code>vertebrae_body</code> task, a separate neural network. It is not a gold standard: this is "
                             "agreement between two automatic methods, and for the <code>totalsegmentator</code> approach both come from the same project. "
                             "It does not name levels, so they are taken from this pipeline."),
    GROUND_TRUTH: ("Dice against the same analysis run on the published labels",
                   "How much each approach's label map changes the derived parts. Both sides use the same CT and the same code, so errors they "
                   "share do not show."),
}


def load_tables(out):
    folder = Path(out) / "evaluation"
    names = ("cases", "endplates", "discs", "checks", "repeatability", "dice", "measurement_differences", "phantom")
    return {n: pd.read_csv(folder / f"detail_{n}.csv", dtype={"volume_id": str}) for n in names if (folder / f"detail_{n}.csv").exists()}


def summarize_dice(dice):
    """One row per reference, approach and part. A structure that one side lacks counts as Dice 0."""
    grouped = dice.groupby(["reference", "method", "part"], sort=False)
    out = grouped["dice"].agg(structures="size", dice_mean="mean", dice_min="min")
    for column, name in (("dice_input", "dice_input_mean"), ("precision", "precision_mean"), ("recall", "recall_mean"),
                         ("surface_hd95_mm", "hd95_mm_median"), ("surface_assd_mm", "assd_mm_mean"), ("volume_diff_pct", "volume_diff_pct_mean")):
        if column in dice and dice[column].notna().any():
            out[name] = grouped[column].median() if name.endswith("median") else grouped[column].mean()
    out = out.reset_index()
    out["part"] = pd.Categorical(out["part"], PARTS, ordered=True)
    return out.sort_values(["reference", "method", "part"]).astype({"part": str}).reset_index(drop=True)


def detail_section(out):
    """HTML for report.html; empty if the `detail` and `phantom` stages were not run."""
    from .report import strip_chart, table_html
    t = load_tables(out)
    if not {"cases", "phantom"} & t.keys():
        return ""
    s = ["<h2>Detailed segmentation: endplates, discs, cortical and trabecular bone</h2>"]
    done = pd.DataFrame()
    if "cases" in t:
        cases = t["cases"]
        done = cases[cases["status"] == "completed"]
        failed = cases[cases["status"] != "completed"]
        if len(failed):
            s.append(f"<div class='card'><b>{len(failed)} of {len(cases)} runs did not finish.</b>" + table_html(failed, ["method", "case", "status"]) + "</div>")
        if "not_found" in done and done["not_found"].notna().any():
            s.append("<div class='card'><b>Some structures could not be found.</b>"
                     + table_html(done[done["not_found"].notna()], ["method", "case", "not_found"]) + "</div>")

    if "dice" in t:
        dice, summary = t["dice"], summarize_dice(t["dice"])
        for reference, (title, note) in REFERENCES.items():
            rows = dice[dice["reference"] == reference]
            if not len(rows):
                continue
            table = summary[summary["reference"] == reference].dropna(axis=1, how="all")
            s.append(f"<h3>{title}</h3><p>{note}</p>" + table_html(table, [c for c in table.columns if c != "reference"], digits=3))
            charts = [strip_chart(part.assign(method=part["part"]), "dice", PARTS, f"Dice: {method}", "one dot per structure, 1 is perfect")
                      for method, part in rows.groupby("method", sort=False)
                      if (reference, method) != ("published_labels", GROUND_TRUTH)]      # its own labels: always about 1
            width = "" if len(charts) > 1 else ";max-width:560px"             # a lone chart would fill the page
            s.append(f"<div class='charts' style='margin-top:12px{width}'>{''.join(charts)}</div>" if charts else "")

    if "phantom" in t:
        ph = t["phantom"]
        s.append("<h3>Synthetic spine with known geometry</h3><p>A computer-made CT whose true endplates, discs and cortical thickness are known, "
                 "with realistic blur and noise and with roughened input labels. It measures the method's own error, but its anatomy is simpler "
                 "than a patient's.</p>")
        rows = ph[ph["measure"] == "dice"].copy()
        rows["part"] = [_part(x) for x in rows["structure"]]
        by_part = rows.groupby("part", sort=False)["value"].agg(structures="size", dice_mean="mean", dice_min="min").reset_index()
        s.append(table_html(by_part, list(by_part.columns), digits=3))
        errors = ph[ph["measure"] != "dice"]
        errors = errors.assign(absolute=errors["error"].abs()).groupby("measure", sort=False)
        table = pd.DataFrame({"items": errors.size(), "not_measured": errors["error"].apply(lambda e: int(e.isna().sum())),
                              "mean_error": errors["error"].mean(), "worst_absolute_error": errors["absolute"].max()}).reset_index()
        s.append(table_html(table, list(table.columns)))

    if len(done):
        angles = [c for c in done.columns if c.endswith("_deg") and "wedge" not in c]
        s.append("<h3>Alignment and cortical calibration</h3>"
                 + table_html(done, ["method", "case", *angles, "cortical_density_HU", "cortical_density_source", "scanner_blur_mm", "source_spacing_mm"]))
        if "endplates" in t:
            s.append("<h3>Endplates</h3><p>Sagittal tilt: positive leans forward. Coronal tilt: positive leans to the patient's right.</p>"
                     + table_html(t["endplates"], ["method", "case", "level", "side", "sagittal_tilt_deg", "coronal_tilt_deg", "width_mm", "depth_mm",
                                                   "area_mm2", "concavity_mm", "thickness_mm", "measured_pct"]))
        if "discs" in t:
            s.append("<h3>Discs</h3>" + table_html(t["discs"], ["method", "case", "disc", "height_anterior_mm", "height_middle_mm", "height_posterior_mm",
                                                                "wedge_deg", "volume_ml", "mean_HU"]))
    if "measurement_differences" in t:
        d = t["measurement_differences"]
        columns = [c for c in ("angle_diff_deg", "position_diff_mm", "height_diff_mm", "wedge_diff_deg") if c in d]
        table = d.groupby("method", sort=False)[columns].agg(lambda x: x.abs().median()).reset_index()
        worst = d.groupby("method", sort=False)[columns].agg(lambda x: x.abs().max()).reset_index(drop=True).add_suffix("_worst")
        table = pd.concat([table, worst], axis=1)
        s.append("<h3>Endplate and disc measurements compared with those from the published labels</h3><p>Median and worst absolute difference.</p>"
                 + table_html(table, list(table.columns)))
    if "repeatability" in t:
        r = t["repeatability"]
        r = r.assign(part=[_part(x) if m == "dice" else "" for x, m in zip(r["structure"], r["measure"])])
        table = r.groupby(["method", "measure", "part"], sort=False).agg(items=("mean", "size"), mean=("mean", "mean"), low=("worst", "min"),
                                                                         high=("worst", "max")).reset_index()
        table["worst"] = table["low"].where(table["measure"] == "dice", table["high"])
        s.append("<h3>Repeatability</h3><p>The same scan segmented again with added noise and the grid shifted by up to half a voxel: "
                 "Dice between runs, and the change in each measurement.</p>"
                 + table_html(table, ["method", "measure", "part", "items", "mean", "worst"], digits=3))
    if "checks" in t:
        checks = t["checks"]
        failed = checks[~checks["passed"].astype(bool)]
        s.append(f"<h3>Checks without a reference: {len(checks) - len(failed)} of {len(checks)} passed</h3>")
        by_check = checks.groupby("check", sort=False).agg(items=("value", "size"), passed=("passed", "sum"), median=("value", "median"),
                                                          lowest=("value", "min"), highest=("value", "max"), limit_low=("limit_low", "min"),
                                                          limit_high=("limit_high", "max"), meaning=("meaning", "first")).reset_index()
        s.append(table_html(by_check[by_check["check"] != "found"], [c for c in by_check.columns]))
        if len(failed):
            s.append("<h3>Failed checks</h3>" + table_html(failed.head(200), ["method", "case", "structure", "check", "value", "meaning"]))
    return "".join(s)


def _part(name):
    from .detail_quality import part_of
    return part_of(name)


def write_detail_report(out):
    """A page with only this section, for runs that skipped the mesh stage."""
    from .report import page_html
    path = Path(out) / "evaluation" / "detail_report.html"
    path.write_text(page_html("Detailed spine segmentation", f"<h1>Detailed spine and pelvis segmentation</h1>{detail_section(out)}"), encoding="utf-8")
    return path
