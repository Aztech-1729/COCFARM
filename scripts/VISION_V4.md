# Local vision training

The bundled `farmbot/assets/coc_cards_v4.onnx` checks ambiguous troop and spell portraits. It was fit on local templates and augmented copies. A card still needs a template match, a visible active slot and a matching role. Seeing a spell in the bar does not provide a safe target for it.

The village detector uses a separate `coc_defenses.onnx` and its matching JSON policy. The scout can recheck a single weak Town Hall in a crop. The live battle loop uses one full-frame pass per scan. Keep the existing detector installed while evaluating candidates.

## Prepare a private dataset

1. Use an isolated Python environment. Install the training dependencies with `python -m pip install -e ".[training]"`. For GPU training, check that PyTorch can see the GPU. Training and ONNX export were smoke-tested with Ultralytics 8.4.239 on CPU.
2. Optionally enable **Save training screenshots** in the attack settings. This saves local scout examples and up to two live frames per battle. Screenshots can contain player and clan names. Keep the images, capture metadata and manifest private.
3. Set aside independent villages in `screens/holdout/` before preparing the other data. Pair each PNG with a manually reviewed YOLO text file of the same stem, using the original class order. Keep every frame from each held-out battle out of both training and validation.
4. From the repository root, run `python scripts/prepare_v4_dataset.py --out datasets/coc_v4_local`. It reads `screens/hard_examples/` and `screens/positive_examples/`. Use repeated `--extra-dir` options for other capture directories. Always use a fresh output directory.
5. Check the village groups and correct the draft labels in both splits. Remove false detections and add missed buildings. Each row contains the numeric class ID and normalized center x, center y, width and height. Only after reviewing a frame, set its entry in `manifest.json` to `"verified": true` and `"needs_review": false`. Only reviewed rows are copied into training. Keep the class order in `classes.txt`.

## Compare candidates

Run from the repository root, adjusting the batch size for available memory. The initial run may download the requested pretrained weights. Use `--device cpu` for CPU training.

```shell
python scripts/train_v4.py --data datasets/coc_v4_local/data.yaml --model yolo26s.pt --device 0 --imgsz 800 --batch 4 --epochs 100
```

Repeat on the same split with `yolo26n.pt`, `yolo11s.pt` or a trusted local checkpoint. Compare the exported ONNX files via each run's `benchmark_report.json` under `runs/coc_v4/`. The holdout uses live scan settings and one-to-one matches at IoU 0.5. Check results per class and measure latency on the deployment PC.

Training leaves the active model unchanged by default. A run with `--promote` requires at least 10 independently labelled holdout images and 5 examples each of Town Hall, Eagle, Inferno, Air Defense, Scattershot, Monolith and Air Sweeper. These are minimum checks. Use more villages and varied scenery for reliable estimates. The script checks class order, validation scores, missed Town Halls, duplicates, per-class precision and recall, and median and p95 scan times before publishing a new generation.

To regenerate the card checker independently, run `python scripts/train_cards_v4.py`. This writes a local override in the models directory. Remove just that override to return to the bundled checker.
