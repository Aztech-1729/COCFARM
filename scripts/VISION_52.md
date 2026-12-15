# V5.2 for COCFARM

This is a private evaluation build based on PR 54 at `80d169e`. Use the supplied copy in a separate directory to preserve local changes and farm settings. The detector and level classifier are the original V5.2 weights. This build changes the runtime, filtering, and planner integration. No new training or cloud inference is involved.

## Windows with DirectML

For the complete private archive, extract it and run `CHECK_VISION_52.cmd` in the source folder with Python 3.12 installed. It creates an isolated environment, installs dependencies, runs tests and saves `gpu-check.json`. It does not open an emulator. The manual steps below are equivalent.

Use a clean Python 3.12 environment. The CPU and DirectML packages provide the same Python module and should be installed in separate environments. From the source directory in PowerShell run

```powershell
py -3.12 -m venv .venv52
.\.venv52\Scripts\python.exe -m pip install -e ".[vision-dml,stream,dev]"
.\.venv52\Scripts\python.exe -m pytest -n 2 -q tests/test_vision52.py tests/test_tactical_onnx.py tests/test_live_spells.py tests/test_reward_deployment.py
.\.venv52\Scripts\python.exe -m scripts.benchmark_vision52 .\replay52 --require-dml --legacy --output gpu-check.json
.\.venv52\Scripts\farmbot.exe gui
```

The private source archive includes six game crops in `replay52` and the matching V3 files under `models`. For a patch-only installation supply a folder of raw game viewports and omit `--legacy` unless `models/coc_defenses.onnx` is installed. Use `.[vision,stream,dev]` for a CPU environment and remove `--require-dml`. Benchmarking and tests do not send inputs to a game.

The benchmark discards one warm-up pass per mode. It measures scan calls including model dispatch, decoding, level classification, filtering and any scout fallback. It excludes reading files, normalizing screenshots, capture latency, the army bar and taps. It deliberately runs both modes on the same images. A scout run on a battle image is a timing exercise. A live run has no prior scout in this benchmark. The full game sends the current battle's enemy level to the live scanner.

## Behavior

- A pre-deployment scout fuses four aligned views. A single current view drives each live scan. Both use the original 640 by 480 RGB input and V5.2 class order.
- V3 can supply one missing Town Hall on a scout if the location is unambiguous and does not substantially overlap another detection. Its other boxes are discarded. It never fills a missing hall in a successful V5.2 live scan. If the V5.2 runtime fails entirely, the existing legacy path can still run.
- DirectML is preferred when available. The small level model runs on CPU with three crops per Town Hall or Air Defense. It needs two matching confident crops for a level. Live checks preserve the scout level and never import old building positions.
- Per-level and global caps limit counts. They cannot prove a particular box is correct. Hero banner and altar aliases share one slot per identity. Scenery and low-confidence HUD matches can still occur.
- Army bar recognition, slot counts, troop tracking, frame age, spell selection and tap confirmation remain separate. A good building scan does not prove an available spell will fire.
- The logs show the main detector, provider, view count, elapsed time, enemy level and any V3 Town Hall fallback. The benchmark fails if `--require-dml` encounters CPU fallback. Check Windows Task Manager separately for adapter selection when multiple GPUs are installed.

## Overrides and rollback

`COCFARM_TACTICAL_MODEL=legacy` restores the previous detector. Auto mode respects `COCFARM_MODELS_DIR` and locally published generations. Set `COCFARM_TACTICAL_MODEL=v52` to prefer bundled weights even with those overrides. Explicit YOLO paths and YOLO tuning parameters still use the legacy decoder. `COCFARM_VISION_PROVIDER=cpu` forces the V5.2 detector to CPU. `COCFARM_DISABLE_ONNX=1` disables tactical scans. Restart after changing the runtime or replacing a model.

## Accuracy check

Run `python -m scripts.score_vision52 COC_Cod_1030_English_Boxes.zip` to reproduce the annotated test subset. This command uses the supplied V5.2 model, any local V3 scout fallback, no HUD exclusions, and all 47 labeled test images including seven white-background reference sheets. It bypasses the minimum game viewport size for a 173-pixel-tall sheet. Results include both the aggregate and the village subset. Only classes labeled on each image are scored, with greedy one-to-one matching at IoU 0.50. Missing labels can conceal false detections. This is a development regression check after filter tuning. It is not a held-out estimate of battle performance.

The original model kit was supplied for private testing. Preserve the source credits and license notices under `licenses/vision52`. Review source and redistribution terms before publishing the model or a packaged executable.

## Precision update

The original neural weights and per-mode thresholds stay in place. This update adds three checks.

- Weak mortar candidates use the existing level classifier in the same batch as the other crops. An Air Defense substitution requires a confirmed low Town Hall, excess mortars, an open Air Defense slot, two confident matching crops and a second Air Defense at that level. A confirmed TH6 allows up to three cannons, two mortars and two Air Defenses. See [TH6 game data](https://coc.tools/th6), [Cannon counts](https://clashofclans.fandom.com/wiki/Cannon) and [Mortar counts](https://clashofclans.fandom.com/wiki/Mortar).
- Calibration uses the median ratio of annotation dimensions to detector dimensions on training examples, with separate settings for wide and compact frames. The compact settings also use median center residuals. The original aiming point and level-classifier crops stay unchanged. In wide views, three or more matching Air Defense levels also allow a partial adjustment toward the median dimensions of the same sprite.
- A weak, unconfirmed defense in a new location can be rejected before count limits when the scout accounts for every slot of that class. Two distinct high-confidence structures must agree with their old positions and be separated by at least 10% of the viewport width. Missing levels, incomplete coverage or unmatched viewpoints disable that check. A surviving building never comes from a stale scout image. This can still reject a true building if the scout was confidently wrong.

To compare the two data formats, run the following from each version of the source, using the new audit script in both environments. It requires the original private datasets, which are separate from this build.

```powershell
.\.venv52\Scripts\python.exe -m scripts.audit_vision52 COC_Cod_1030_English_Boxes.zip COC_Layout_v3_English_YOLO11.zip > audit.json
```

This check uses single-view detections with no earlier scout, so the paired scout rule is covered by separate regression tests. The Layout report includes results across all 47 categories and a second view using classes explicitly present per image. COD contains sparse labels. Neither dataset provides a timed battle sequence. Every flagged box remains in the totals, including likely missing annotations.

Background reading includes [ByteTrack](https://arxiv.org/abs/2110.06864) on associating low-score detections with existing tracks, [multivariate confidence calibration](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w20/Kuppers_Multivariate_Confidence_Calibration_for_Object_Detection_CVPRW_2020_paper.pdf) on the role of image position and scale, and [annotation errors in object detection](https://link.springer.com/article/10.1007/s10462-026-11502-z). The implementation uses local heuristics and the existing models. It does not bundle a new tracker.
