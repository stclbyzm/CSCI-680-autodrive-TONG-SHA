# Packaging validation

- All 12 Python files passed AST syntax parsing.
- Both shell runners passed `bash -n`.
- Eleven Python scripts returned successfully for `--help` in the packaging
  environment, confirming their argument parsers can load without the GPU SDK.
- `plot_detection_agreement.py --help` requires its top-level `reportlab`
  import. `reportlab` was absent from the packaging Python; this dependency is
  declared in `requirements-analysis.txt`. The plot script passed syntax
  parsing, but its CLI was not exercised successfully in this environment.
- CLI help does not import or validate the deferred GPU, NCore, InstantNuRec,
  CARLA, detector, SSIM or LPIPS runtime dependencies. The report's completed
  pilot runs and the packaging checks are distinct forms of evidence.
- The packaged `detection_sensitivity.py` was run on the two existing saved
  result bundles. Its output exactly matched the report's original sensitivity
  JSON. This is local reanalysis of retained predictions and existing image
  scores, without new inference, images or server experiments.
- The packaged `matched_box_diagnostics.py` was run on both saved result
  bundles. Its match totals, overlap medians, confidence mean/median/quartiles,
  higher-neural-confidence counts and class totals matched the corresponding
  report-analysis values exactly. Output field names differ from the earlier
  exploratory JSON; equality was checked after mapping those field names.
- No source/render pairing, detector inference, image-score computation, CARLA
  launch, dataset access, authentication or server experiment was run while
  creating this code supplement. The two portable shell wrappers are packaging
  adaptations and have not been executed end to end.
- The archive includes no input data, generated results, upstream source tree,
  or credentials. Measurement scripts were copied
  without editing. The sensitivity script uses a sibling helper path; the
  result-audit helper normalizes explicit zero counts for Python 3.9/3.10+
  compatibility. The matched-box helper uses an explicit equal-length check
  compatible with Python 3.9. The portable runners and documentation were newly
  added.

The per-file check outcomes are in `validation_checks.json`. File digests are
in `files_sha256.json`; copied-script provenance is in `script_provenance.json`.
