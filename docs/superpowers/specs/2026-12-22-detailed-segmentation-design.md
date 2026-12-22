# Detailed lumbar + pelvis segmentation (endplates, discs, cortical / trabecular)

**Status:** approved in conversation, 2026-12-22.

## Intent
Turn a lumbar/pelvic CT plus a whole-bone label map (any existing method) into labels and surfaces that keep
endplate geometry and orientation, and separate cortical from trabecular bone, then assess the result in
several independent ways. Assumed purpose: input to the finite-element models this repo builds.

## Goals
- Isotropic resampling and intensity normalisation as an explicit, recorded step.
- Vertebral bodies, endplates (L1-L5 superior + inferior, S1 superior), discs (L1-L2 ... L5-S1).
- Patient-specific cortical / trabecular split in vertebrae, sacrum and hips.
- Laplacian smoothing (volume-corrected) after segmentation; island / noise removal and hole filling before it.
- Four quality assessments: published labels, reference-free checks, repeatability, synthetic phantom.
- One new CLI command that works on every method's label maps; results shown in the existing report.

## Non-goals
- Training a network; replacing the whole-bone models; changing `mesh` or `biphasic`; material properties.

## Constraints
- Pretrained models take raw HU, so preprocessing is applied after them, never before.
- Cortex (~0.2-0.5 mm in a vertebral body) is thinner than a voxel. Thickness is estimated from the blurred
  profile and is an estimate; a voxel label can never be thinner than one voxel. Thickness maps, not voxel
  counts, carry the sub-voxel answer.
- No public reference exists for endplates or the cortical/trabecular split.

## Approaches considered
| | Trade-off |
|---|---|
| **CT-guided thickness (chosen by the user)** | patient-specific; noisier on thin bone; needs a fallback |
| Fixed-thickness shell everywhere | repeatable and simple, not patient-specific; already in `biphasic.py` |
| Single HU threshold | fails at sub-voxel cortex and in low-density bone; dropped |

## How it works
1. **Preprocess**: reorient to RAS, resample CT (linear) and labels to isotropic spacing (0.8 mm default);
   clip to [-200, 1500] HU and scale to [0, 1]. Raw HU is kept alongside.
2. **Clean**: per bone closing, largest component, hole filling.
3. **Vertebral body**: find the spinal canal, build a local frame (up / anterior / left), cut the arch off at
   the canal's anterior wall. A label with no arch is taken as already being a body.
4. **Endplates**: rays along the body axis find the bone edge at sub-voxel precision from the CT, bounded to
   stay near the label surface; the height map is Laplacian-smoothed; a robust plane gives centre, normal,
   tilts, width, depth, area, concavity.
5. **Discs**: the space between facing endplates inside their blended outline, minus bone.
6. **Cortex**: at each surface point fit a blurred two-step profile (soft tissue / cortex / trabecular) with the
   cortical density fixed per patient; the free parameters are edge position and thickness. Thickness is limited
   per bone; poor fits take the neighbourhood median, or the fixed default when nothing nearby is usable.
7. **Smooth**: Laplacian with volume correction on every exported surface.

## Quality
- **Reference labels**: Dice, HD95, ASSD, volume error for whole bones; and, method vs `ground_truth`
  processed identically, the differences in endplate angle/centre and disc / cortical Dice.
- **Reference-free**: cortical HU > trabecular HU, edge sharpness, thickness plausibility, usable-fit share,
  left/right symmetry, overlaps and gaps, smoothing volume change. Each has a stated pass limit.
- **Repeatability**: re-run with added noise and sub-voxel shifts; report spread.
- **Phantom**: synthetic L1-S1 + hips with exact tilt and thickness; report error.
