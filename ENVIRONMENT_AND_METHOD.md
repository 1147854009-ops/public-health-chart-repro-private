# Historical baseline notes (aggregate-only predecessor, retained for provenance)

For current included source modules and evidence status read README.md and IMPLEMENTATION_COVERAGE.csv. Do not treat predecessor access limits as a statement that no source code is included in this candidate.

# Environment and method boundary

## Reviewed executable
The safe verifier requires Python 3.12-compatible NumPy 2.3.5 only. It uses no network or OCR. Run from a clean extraction directory. No training, model weights or original images are included.

## Original experiment and sample replay
The later NCHS freeze record specifies Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, Pillow 13.0.0, tesserocr 2.13.0, ONNX Runtime 1.32.0, opencv-python-headless 5.1.0.95, rapidocr-onnxruntime 1.4.4, pyclipper 1.4.0 and Shapely 2.2.0. The environment listing contains Tesseract 5.5.0 and binary output 5.5.4; this distinction is retained rather than inventing a single verified prior version. The actual private one-chart replay used Windows/Python 3.12.14 and the same listed Python package versions; runtime Tesseract 5.5.4. It used no cached OCR result, no installation and no training. The original 13 author-code/resource file SHA-256 fingerprints matched their frozen record before execution. The current environment and archived default model weights are not automatically identical across all platforms.

Tesseract English traineddata was frozen with SHA-256 7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2. The current replay environment includes three RapidOCR bundled ONNX files: detection d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9, recognition 48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b and classification e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c. These are local current-package resource fingerprints only; an original frozen ONNX byte-level manifest has not been established. No model files are supplied or licensed by this package. The explanatory paper uses pretrained OCR, rather than fitting a new prediction model on target outcomes.

## Scientific parameters (documented, not a reimplementation)
Image: native publisher raster or direct publisher vector/PDF rendering (HSE 600 x 400 px). No redrawing values from reference tables. Same detected positions and OCR across arms; official table values used only for scoring. Orientation/vector category-axis bands determine matching independent of numerical accuracy, Hungarian minimum spatial assignment constrained to independently defined physical intervals. Missing predictions are incorrect; zero uses absolute error <=1e-9. Prespecified primary 10% and secondary 5%/common-position MARE, with descriptive 1%. Report/article/chapter pairing separate by source. MARE excludes unmatched and nonzero-only common matches.

Calibration: inference seed 13; tick/bar-end OCR groups weights 1/.75, heuristic confidence weights normalized, tick/bar-end residual scales 1.6/2.1 px; outlier floor .12, grouping max(2 px,.008L), maximum 1200 candidate pairs, orientation and spacing .075L constraints, residual support <=2.3, up to 4 weighted refinement iterations, >=3 groups and fit acceptance .15 objective gain for replacement; new fit without prior requires >=2 supported bar end groups and all supporting groups span >=.16L. For full exact implementation, tie resolution, dependency assets and preprocessing consult the frozen author code only if authorized. Current package does not reproduce that code.

Statistical verification: 10,000 paired percentile bootstrap draws, PCG64 seed 18471, original chart/report clusters and HSE/UKHSA edition-by-chapter clusters. Different synthetic safety experiments have different protocols; their saved aggregate evidence is separate and not pooled. Exact synthetic, all-source raw image reconstruction and full OCR metadata remain outside this reviewed package.

