# Anonymous numerical verification companion — v1.0-peer-review

This is an **restricted peer-review** numerical verification package for the study *Joint axis and bar-label calibration for numerical transcription of public-health bar charts: paired temporal validation and cross-publisher transfer*. It contains no raw image, original reference values, individual predictions, model, core OCR/calibration implementation, private repository history, personal identifiers or account information.

## One-command verification
In a clean extraction directory, with Python 3.12-compatible NumPy 2.3.5 installed:

    python -m pip install -r requirements.txt
    python verify.py

Use a normal interpreter (not optimized mode) and an environment outside this directory. Run the verifier without network access after installing the dependency. Do not place logs, virtual environments or Git folders inside the clean verification directory. It verifies exact payload checksums, independently recomputes arm-level accuracy, MARE and paired whole-report bootstrap confidence intervals conditional on supplied report-level sufficient statistics, checks published precision subgroups, tolerance bands and newly-within counts, and cross-checks all seven source-level external aggregate rows. Source/prediction archive fingerprints are identifiers, not validation of unavailable bytes.

## Scope and data
Two separately evaluated, nonpooled NCHS series: 126 charts in 41 reports (1,326 disclosed positions/1,308 common returns) and 100 charts in 29 reports (1,002 disclosed positions/984 common returns). One withheld slot per series lies outside the disclosed denominator. Both primary 10% confidence intervals include zero; the 5% and MARE analyses are exploratory, and 1% is descriptive. All external results, including no improvement and deterioration, are retained. Unreturned positions are incorrect at every tolerance; MARE uses common matched nonzero references.

- aggregates/ contains frozen report-level sufficient statistics, aggregate arm and paired outcomes, six precision strata, cohort-level band/count and auxiliary summaries, and all seven external source-level aggregate rows. Report IDs identify public statistical reports, not persons; no bar-level labels, predicted values, exact individual errors or source content are redistributed.
- sources/ contains 337 screened NCHS figure provenance rows and official source URLs/hashes, 11 external release links, 219 recorded official external source-asset hashes, and 15 fingerprints of private frozen inputs. Hashes reflect previously archived bytes; external sites may have updated. A source/audit asset listing is not a guarantee of current availability or licence to reuse.
- verify.py recomputes aggregate statistics (not inference). For external sources and fixed-tolerance summaries it checks arithmetic, source-level consistency and published counts, not the original image annotation.
- CHECKSUMS.sha256 locks the package contents. This package is intended for restricted anonymous peer review. Its contents do not establish the repository's live deposit status, DOI registration or reviewer access. A reserved draft DOI is not a registered DOI; reviewer access must be separately created or confirmed and verified before sharing.

This archive is **not** the full original algorithm, exact empirical error curve, independent truth adjudication or a complete end-to-end reproduction. The core method, raw data and individual predictions are privately retained. The current aggregate package cannot on its own guarantee compliance with the target journal's code and data availability requirements. See DATA_AVAILABILITY.md, RIGHTS.md, SUBMISSION_CHECKLIST.md and ZENODO_METADATA.md. Review access requires author-approved arrangements. The MIT notice applies only to the original evaluation/verification script, not the data or underlying method.

