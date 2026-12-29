# Joint axis and bar-label calibration for numerical transcription of public-health bar charts
Anonymous PLOS ONE candidate repository (R56-B), not published. The six original author-written source modules in source/ exactly match their historical frozen bytes in both NCHS periods; include OCR, mark localization, robust joint scale calibration and readout.

## CPU run
Create Python 3.12-compatible environment outside repository. Actual tested Python 3.12.14, Tesseract runtime 5.5.4 and packages in requirements.txt. Keep outputs outside the checked manifest tree.

    python -m pip install -r requirements.txt
    python -B scripts/replay_frozen_nchs.py --out ../nchs_replay
    python -B scripts/verify_external_positions.py --out ../external_replay
    python -B run_all.py --out ../aggregate_checks

Two NCHS cohorts: exact authored functions using frozen numeric observations, official aggregate position references, three-arm positional rescoring, 1/5/10% accuracy, MARE and report-cluster confidence intervals. All seven Table 3 rows can be recomputed from frozen positional error/flag tables plus six OECD figure error sums. Aggregate runner rechecks Fig 3/4 and main numerical tables. No model training or GPU.

## Optional fresh image inference
Download exact official Tesseract language resource to a directory outside repository (see MODEL_RESOURCES.md). Installed pinned RapidOCR dependency provides its pretrained resource without redistribution.

    python -B scripts/download_nchs_rasters.py --out ../official_rasters --cohort all
    python -B scripts/fresh_raster_replay.py --rasters ../official_rasters --tessdata ../tessdata --out ../fresh_results --workers 2

Public CDC URL list and frozen SHA-256 are in sources/nchs_frozen_observation_and_output_receipts.csv. Downloader verifies bytes before saving; retrieve matching official file manually when access fails; never substitute a changed source. Fresh script compares output to the frozen expected marks, not given gold during inference.

## What actually ran
- Before unnecessary OCR text minimization: 226 frozen chart observations x 3 arms, 2,328 disclosed positional references plus two withheld, all main counts/MARE and twelve report-cluster confidence intervals reproduced; maximum mark value error 7.9581e-13. Final export removes unused OCR strings and uses exact authored Boolean share cue; at author direction no new replay was run after that export minimization.
- External Table 3: all seven source rows, 2,740 positions and 8,220 arm rows recomputed from derived archived errors and flags. OECD MARE from six archived chart-level sums. No source-specific raw image re-adjudication.
- Fresh OCR from official archived hash-matching raw source bytes: 20 charts (8 earlier, 12 later), 60/60 arms matched the historical numeric and geographic results. Remaining 206 not newly fully tested in this audit; dedicated experiment stopped on author request.
- CDC db551 official PDF was separately fetched by manual Chrome and read-only verified against the exact historical SHA-256; db351 figure browser display alone does not establish a matching new download. See SOURCE_ACCESS_UPDATE.md.

No original image, PDF/workbook, model weights, personal logins, patient data or git history included; no repository action, DOI or reviewer access claimed. Some external matching and other supplementary source-specific implementation remains missing. See implementation coverage and audit receipt.
