# Rebuilding the experiment

Inference is self-contained. Retraining requires the original images and earlier models. This is a private evaluation build. No API key, original screenshots, exported datasets or Roboflow download URLs with tokens are bundled.

## Inputs

Use a clean working copy. Run the scripts from training with the kit root on PYTHONPATH. Use Python 3.12, the inference requirements, PyYAML, PyTorch 2.9.1 CPU, torchvision 0.24.1, Ultralytics 8.4.239 and ONNX 1.23.2. The measured environment used NumPy 2.3.5, OpenCV 5.1.0 and ONNX Runtime 1.32.0.

- Put the earlier COC_Layout_v3_English_YOLO11.zip in training as source.zip. Restore expanded.onnx from the V4.1 kit to training. The V4 Mixed warm start is included as mix09.pt, a state dictionary loaded in weights-only mode.
- Reuse the prepared and sources directories from the earlier V4.1 / Layout47 training workspace under training. The loader expects prepared/manifest.json and the corresponding padded NumPy images, sources/Pranjal with the original ZIP, and work4/townhalls.json one directory above training. The private capture archives and work4/paths.json are also required for speed.py and levelscore.py. Restore paths to match the current machine.
- Copy layout47_mixed.json and layout47_mixed.onnx from the Layout47 kit into training for the baseline. Copy townhall_levels.onnx and townhall_levels.json there for the optional level benchmark. Only load trusted local files.
- Obtain the four YOLO exports marked for fitting or evaluation in reports/sources.csv and place them in training/files with the indicated numeric filenames. explore.py uses the YOLO data.yaml, train, valid and test layout. Keep class order and version fixed. Run explore.py to regenerate any missing training counts. The 11.json file holds class metadata for the external evaluation.
- The earlier translated and mixed sets use the original splits. The 2.8 export keeps the published splits. Source 6.4 has incomplete labeling outside train. For this source we hashed the name before .rf., grouped variants together and took one variant from each of six groups for testing and four for validation. Source 11.1 supplies only external evaluation. Approximating a group by filename cannot guarantee independent villages.

## Commands in PowerShell

Run in order from the extracted root. Keep the input data untouched. Each new experiment needs fresh feature caches and an empty set of output checkpoints. The native-size heads start from the selected 640 head. Running choose.py again overwrites all three graphs with shared weights until native.py runs.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:YOLO_OFFLINE = "true"
$env:YOLO_AUTOINSTALL = "false"
Set-Location training
python building.py
python choose.py
python building.py 512
python building.py 576
python native.py
python tune.py
python bartrain.py
python cardscore.py
python overlap.py
python benchmark.py
python speed.py
python levelscore.py
```

Copy the resulting ONNX and JSON files together into a separate runtime folder to use the new models. The six building and card graph/metadata files are v5_640.onnx, v5_576.onnx, v5_512.onnx, building.json, strip.onnx and strip.json. Keep townhall_levels.onnx and its sidecar together. Exact weights, scores and timings can vary with software and hardware. The original private screenshots are needed for reproducing the manual field check.

## Method

The first five modules of the existing YOLO11s feature extractor stay frozen. A stride-eight convolutional head predicts four localization channels and 54 class scores. It starts from the earlier 47-label Mixed head. We used the source's annotated categories to mask losses on partially labeled frames. Positive cells have explicit supervision, with extra weight on the Town Hall and newly added categories. Feature caches are float16. Export folds the head's initial normalization into its 1 × 1 convolution. Inference uses float32. Checkpoint and score selection use validation F1 at IoU 0.50. The 640 head trained for 14 epochs. The two smaller profiles each received eight additional epochs with their own grids.

The card CNN learns portrait categories, background and horizontal position on a 640 × 64 strip. We used brightness, translation, resizing and blur augmentation over 28 epochs. The split with 11 images determined the checkpoint and cutoff. A color test suppresses grey spell cards. A separate vertical edge heuristic surfaces unclassified colored slots. It is excluded from the card recognition scores.
