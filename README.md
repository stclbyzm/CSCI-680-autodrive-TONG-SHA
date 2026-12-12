# Autonomous-Driving Rendering Experiment Code

Project-specific analysis and diagnostic code for Tong Sha's CSCI 680 course
report, *Rendering Fidelity in Autonomous Driving Simulation*. The perception
experiments compare recorded camera images with InstantNuRec replays. The
CARLA scripts cover a separate road-map import and camera diagnostic.

## What is included

| Folder | Scripts | Status and purpose |
|---|---|---|
| `perception/` | `compare_nurec_detection.py`, `analyze_nurec_pilot.py` | Pipeline used for the two real-camera versus InstantNuRec clip pilots: pair frames, run one detector, match predictions, and compute image scores. |
| `perception/` | `compare_clip_results.py`, `plot_detection_agreement.py` | Validate downloaded result bundles, compare the two clips, and draw the report figure. |
| `perception/` | `detection_sensitivity.py` | Reanalyze retained predictions at alternative confidence/IoU settings and in three consecutive temporal segments. This packaged script was verified on both saved clip result bundles. |
| `perception/` | `matched_box_diagnostics.py` | Recompute matched-box overlap and confidence-difference summaries from both saved clip result bundles. |
| `perception/` | `run_perception_clip.sh` | Portable packaging wrapper for the existing measured pipeline. This wrapper has been syntax checked; it has not rerun the experiments. |
| `diagnostics/` | `inspect_nurec_alignment.py` | Sample five real/neural frame pairs and check source exposure timing and decoded frame order. |
| `diagnostics/` | `build_carla_empty_junction85_copy.py`, `diagnose_carla_map.py` | Controlled map-compatibility and standalone native-CARLA diagnostics. The map builder accepts only the reviewed map hash. The standalone map/camera diagnostic was run for that clip. |
| `diagnostics/` | `prepare_pinhole_preview.py`, `three_way_camera_plan.py`, `assemble_three_way_preview.py`, `run_three_way_preview.sh` | Prepared five-frame projection/pose/capture workflow. The complete three-way capture was not run at the experiment pause; this is not a completed matched-renderer result. |

Original input data, generated images, detections, result CSV/JSON files, neural
checkpoints, upstream source files and credentials are not included. The code
does not download datasets or authenticate to any service. The upstream
InstantNuRec checkout and licensed data must be obtained separately.

## Dependencies

Use an environment compatible with the installed
[NVIDIA InstantNuRec](https://github.com/NVIDIA/instant-nurec) checkout and its
NCore SDK. Install PyTorch/torchvision using the versions and CUDA support
required by that installation. The small analysis dependency list is in
`requirements-analysis.txt`; it does not replace the upstream environment.
The `upath` import is provided by `universal_pathlib`. Both `ffmpeg` and
`ffprobe` must be on `PATH`. Detector and LPIPS weights may be downloaded by
their libraries on first use.

The native-CARLA diagnostics additionally require the CARLA 0.9.16 Linux
server and a separate compatible Python environment containing its `carla`
client package. The scripts do not install drivers, containers, or CARLA.
Pass the server directory and Python executable explicitly in the commands
below. `reportlab` is needed only for the PDF plot. `Pillow` is needed for the
optional annotated PNGs and image assembly.

`run.json` written by the detector records the actual torch/torchvision
versions and device. The archive does not claim a fully pinned reproduction
environment. Library versions and the InstantNuRec commit should be recorded
with any new run.

## Run the measured perception pipeline

Run from this codebase directory with the InstantNuRec environment activated
and its package importable. In these examples, paths under `data/` are
placeholders for separately acquired inputs; each output directory must be new.

```bash
python perception/compare_nurec_detection.py \
  data/pai_CLIP_UUID.json data/pai_CLIP_UUID.render.mp4 results/clip/detection_pilot
python perception/analyze_nurec_pilot.py \
  results/clip/detection_pilot results/clip/detection_analysis
```

The equivalent portable wrapper is:

```bash
bash perception/run_perception_clip.sh \
  data/pai_CLIP_UUID.json data/pai_CLIP_UUID.render.mp4 results/clip python
```

Supply the original clip manifest and the corresponding full front-camera
InstantNuRec render. The detector script checks that the decoded frames are
numbered consecutively and match the source frame count. This assumes the
render was produced in that source camera's frame order. It is not a substitute
for independently checking the render provenance and timing.

The protocol is fixed in the scripts: `camera_front_wide_120fov`, 784 x 448
source/render images, SSDLite320 MobileNetV3 with `COCO_V1` weights, confidence
at least 0.30, and six road-user classes. Source frames use the same
`CameraSubsampler` resizing used by the existing InstantNuRec pipeline.

The detector creates `real/`, `rendered/`, `detections.jsonl` and `run.json`.
The analysis creates `per_frame.csv` and `summary.json`. PNGs decoded from the
rendered MP4 inherit its lossy compression. Use lossless neural outputs when
designing a final reconstruction-fidelity study.

## Compare the two existing clip protocols

The comparison utility intentionally checks the two pilot UUIDs and requires
599 frames for each; it is a result-audit script rather than a general dataset
benchmark. An earlier result directory can contain the four metadata files at
its root; the rainy result directory can use `detection_pilot/` and
`detection_analysis/` subdirectories.

```bash
python perception/compare_clip_results.py results/earlier results/rainy
python perception/compare_clip_results.py results/earlier results/rainy \
  --overlays figures/rainy_detection_pairs
python perception/plot_detection_agreement.py \
  results/earlier/per_frame.csv results/rainy/detection_analysis/per_frame.csv \
  figures/detection_agreement.pdf
```

Create the parent `figures/` directory before writing the PDF. The two clip
IDs are `000da9de-0ee5-465a-9a2d-e7e91d3016bb` and
`028508ba-ef59-48d3-a95b-94eb92e3b063`. The latter is described as the rainy
clip in the report and script labels.

The sensitivity script uses the packaged sibling result-audit helper, without
depending on the original workspace layout. Run it on the same result inputs:

```bash
python perception/detection_sensitivity.py results/earlier results/rainy \
  results/detection_sensitivity.json
```

Its settings are `(confidence, IoU)` = `(0.30, 0.30)`, `(0.30, 0.40)`,
`(0.30, 0.50)`, `(0.30, 0.70)`, `(0.40, 0.50)` and `(0.50, 0.50)`.
It checks the baseline match count against the saved analysis and reports the
baseline separately for frames 0-199, 200-399 and 400-598. It uses maximum
same-class match count; IoU tie breaking cannot change the disagreement score
at fixed cardinality. These are sensitivity descriptions of the existing
predictions, not independent replications. Predictions below confidence 0.30
were not retained, so lower detector thresholds cannot be recovered without
rerunning inference. Create the output parent directory first.

To recompute the matched-box diagnostics reported alongside the sensitivity
analysis:

```bash
python perception/matched_box_diagnostics.py results/earlier results/rainy \
  > results/matched_boxes.json
```

This reports matched-box median IoU, mean/median neural-minus-real detector
confidence, inclusive confidence-difference quartiles, the number of positive
confidence differences, and class totals. It checks original per-frame match
counts and the mean confidence difference. Confidence is a detector score,
not a calibrated probability of correctness. This helper's exhaustive matching
is intended for the sparse pilot detections, not a large dense-box benchmark.

## Metric interpretation

Predictions are paired one-to-one only when their classes match and their IoU
is at least 0.50. Assignment maximizes eligible match count before total IoU.
For R real-image boxes, N neural-image boxes and M matched pairs, the
per-frame detection disagreement is `(R + N - 2*M) / (R + N - M)`.
When both sides are empty, this statistic is undefined and is excluded from
the descriptive correlations. Both-empty frames are counted explicitly.

SSIM uses full-image RGB values with Gaussian weighting, sigma 1.5 and
population covariance. LPIPS uses AlexNet version 0.1 with normalization.
Spearman correlations compare disagreement with `1 - SSIM` and LPIPS within
each clip, only on frames with at least one detection. Consecutive video
frames are temporally dependent; these correlations are descriptions, not
independent-sample significance tests or held-out prediction performance.

The real image is an observation anchor, not a bounding-box annotation. Without
ground-truth labels, unmatched predictions cannot be identified as false
positives or misses. These scripts measure detector agreement and image
similarity. They do not measure detection accuracy, AEB response, collision
rate, safety disagreement, or real-world driving validity.

## Prepared three-way geometry workflow

First create the five-frame timing/alignment preview in the InstantNuRec
environment. The script samples source indices 0, 149, 299, 449 and 598 for a
599-frame sequence.

```bash
python diagnostics/inspect_nurec_alignment.py \
  data/pai_CLIP_UUID.json data/pai_CLIP_UUID.render.mp4 results/alignment_preview
```

For the reviewed clip only, the controlled compatibility-copy helper accepts
the original extracted `carla_input/` and refuses any other map hash:

```bash
python diagnostics/build_carla_empty_junction85_copy.py \
  data/carla_input data/carla_input_fixed85 results/carla_input_fixed85.tar.gz
```

It removes the previously reviewed empty junction 85 and road 8's predecessor
reference to it, while checking the other XML geometry and JSON copies. The
generated manifest describes the copy operation; actual runtime status belongs
to the separate CARLA diagnostic output. This is a clip-specific adaptation,
not a general OpenDRIVE repair method.

The following runner executes native rendering and is included as a prepared
workflow, not as evidence that the complete workflow already ran. Supply
interpreter and server paths for the local machine, and use three available
consecutive ports starting at the final argument.

```bash
bash diagnostics/run_three_way_preview.sh \
  data/pai_CLIP_UUID.json results/alignment_preview data/carla_input_fixed85 \
  results/three_way_preview .venv-instant/bin/python .venv-carla/bin/python \
  software/CARLA_0.9.16 27120
```

Native CARLA contains only the road mesh in daylight, without reconstructed
buildings, roadside objects or replayed traffic. Its images are a geometry
diagnostic; pixel metrics against the real/neural scenes would not isolate
rendering backend. The pinhole reprojection uses a common geometric validity
mask without inpainting. Source/neural rolling shutter is retained; this
change of camera projection does not dewarp time. CARLA camera poses use the
recorded exposure midpoint. The workflow is a source-trajectory preview, not
a held-out-view generalization experiment or closed-loop safety evaluation.

## Provenance and redistribution

These are project-specific wrappers, analysis and diagnostic scripts. Upstream
NVIDIA, CARLA and LPIPS source trees are not included. Relevant interfaces and
formulas are identified by URLs in script comments. Obtain and use each
dependency and dataset under its own license and access conditions:

- [InstantNuRec software and environment](https://github.com/NVIDIA/instant-nurec)
- [InstantNuRec camera-rectification interface](https://github.com/NVIDIA/instant-nurec/blob/main/docs/camera_rectification.md)
- [CARLA 0.9.16 NuRec projection interface](https://github.com/carla-simulator/carla/blob/0.9.16/PythonAPI/examples/nvidia/nurec/projection_functions.py)
- [LPIPS software](https://github.com/richzhang/PerceptualSimilarity)

`files_sha256.json` records the file hashes. `VALIDATION.md` describes the
packaging checks and their limits.

Packaging adaptations are limited to the portable shell runners, the sibling
loader in `detection_sensitivity.py`, and explicit normalization of zero-count
summary classes in `compare_clip_results.py`. The latter preserves the result
audit across Python 3.9 and Python 3.10+, whose `Counter` equality rules differ.
`matched_box_diagnostics.py` replaces `zip(..., strict=True)` with an explicit
equal-length check followed by ordinary `zip`, preserving the check on Python
3.9 as well as later versions.
The measurement scripts and their scientific definitions are unchanged.
