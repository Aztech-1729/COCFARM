# Rebuilding COCFARM Vision 5.1

The scanners and the COD scoring command work from the delivered models without training. Scripts in training capture the experiment. Rebuilding requires the earlier V5 training data, private frames, V4.1 backbone, the reference artwork and the original public archives. The kit omits private images, raw reference artwork, exported datasets and feature caches. Weight files in training are the starting V5 heads.

Use the Python versions and data paths from notices/V5-training.md for the V5 inputs. Put the earlier source.zip, expanded.onnx, prepared, sources, files and ../work4 inputs in their documented locations. Use the earlier V5 graphs and JSON files in training for baseline scoring, including townhall_levels.onnx. Restore refs from the V4.1 training workspace. Include the four TH19 references under refs/th19. Use the English archive for independent scoring. Training uses the original export names while scoring uses the translated name.

Get the original YOLOv11 ZIPs for [version 1](https://universe.roboflow.com/cod-lnrdx/clash-of-clans-vnd0y-laeh4/dataset/1) and [version 2](https://universe.roboflow.com/cod-lnrdx/clash-of-clans-vnd0y-laeh4/dataset/2) as files/13.1.zip and files/13.2.zip. Work on a copy. The paired data index is keyed by JPEG digest. Several thousand MB of memory-mapped feature caches are generated. Start with empty caches and run each command in a separate Python process.

From the kit root in PowerShell, after installing the training dependencies, run the following.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:YOLO_OFFLINE = "true"
$env:YOLO_AUTOINSTALL = "false"
Set-Location training
python precheck.py files/13.1.zip
python precheck.py files/13.2.zip
python pair.py
python crop51.py
python audit51.py
python learn_levels.py
python scorelevels51.py
python cache51.py
python train51.py
python select51.py
python native51.py cache 512
python native51.py train 512
python native51.py cache 576
python native51.py train 576
python smallselect.py
Copy-Item detail51.* upgrade/
Copy-Item ../levels.py upgrade/
python eval51.py b640 u640 b512 u512 b576 u576
```

Before native51.py train, restore the matching V5 n512_ and n576_ caches or regenerate them with the V5 kit's building.py at the matching width. Use the data from the original V5 experiment to regenerate them. The new models and metadata in upgrade belong together. Keep the original V5 baseline in training. Use a new directory for each experiment to avoid reusing previous selections. Timing and floating point results can vary by machine.

The source export gives partial annotations. Detector training uses only categories labeled in each COD image as background negatives. Labeled object cells are supervised across classes. The earlier V5 replay retains its own source masks. We excluded the single historical altar from the detection loss. The 640 profile starts at b14.pt. The 512 and 576 profiles start at n512_b08.pt and n576_b06.pt. The first five backbone modules and running normalization statistics stay frozen. We selected the checkpoint and operating point by mean F1 across two validation sets, weighting the original and new sets equally. The smaller profiles had two fine-tuning epochs each, the 640 profile had six.

The new detail model uses source-provided level tags and reference composites for additional levels. Only explicit level tags and non-target crops are used for real-image level classification. No labels were generated from test filenames. The validation score gives equal weight to Town Halls, Air Defenses and negative examples. The details option requires matching category and agreement across two of three crop sizes. Scores are uncalibrated. The three views of a crop are correlated.
