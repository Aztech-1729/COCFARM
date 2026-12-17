# Attack goals and local vision upgrades

Choose **Home village → Attacking → Attack goal** in each farm. Existing setups stay on Farming. The same setting is available under `[attack]` in TOML.

| Value | Entry and finish |
| --- | --- |
| `farming` | Uses the existing placement, league and loot rules. |
| `balanced` | Plans an entry and uses role-based deployment. Keeps configured farming stops. |
| `max_stars` | Plans an entry and fights to the result with a safety timeout. Ignores early stops for storage, loot, stars and damage. |

Both tactical modes override league bonus farming. The search still uses your normal loot thresholds. War, ranked and Star Bonus battles retain their fight-to-the-end rules. Leave tactical scanning, tactical funneling, smart spells, tactical spells and hero abilities enabled for the full behavior. Use automatic spell selection for the whole army. A missing card template or disabled feature can limit the actions available.

The route planner ranks up to 24 approaches across trusted edges, using a geometric estimate of defense exposure, Sweeper orientation, density, support and cleanup distance. The score is useful for comparing routes within one base. It does not predict a win probability. Special openings such as hero walks and Earthquakes keep their own route. A selected corridor only narrows the available deployment points. Rejected drops can still retry elsewhere.

The bot tracks friendly groups using changes in the image, health bars and verified deployment locations. In tactical modes it checks both funnel targets during the existing wait, prioritizes visible cleanup targets away from engaged troops and delays automatic 4× while actions are pending. The Warden can activate early with a fresh observation of sustained injuries near multiple threats. The trigger assumes a protective ability. Equipment, individual troop identity and enemy targeting are inferred incompletely. A spell can stay unused if there is no confirmed target, a card cannot be verified, or frames are too old. Search the log for `held`, `Combat` and `Learner recorded`.

## Verify troop and spell timing

In Balanced and Max stars, supported live spells enter the queue on the page where they first appear. The bot checks for targets between troop batches and during wave pauses. With live spells queued, it sends at most eight taps per batch, even in the first wave. Held deployments also aim for at most eight troops per hold. If a slow batch interrupts tracking when a spell is due, the bot can take two extra looks 80 ms apart to confirm a visible group. The tracker watches the full measured base even when troops enter from one side. A delayed reward can join the queue while the bot watches hero health. After selecting a spell it checks the target again before tapping the field. If the spell remains selected, the next troop deployment waits for a confirmed switch. A partially visible purple header can trigger one extra swipe once the visible troops and hero actions are finished. It never identifies a spell by colour alone.

For an offline check, run the following from the repository root.

```shell
python -m pytest -q tests/test_combat_realtime.py tests/test_live_spells.py tests/test_combat_v2.py
```

The simulated battles cover refused and partial deployments, a stalled capture stream, scrolling past spent cards, Earthquake and Lightning in both orders, delayed rewards, and casting Rage or Freeze during 22-, 48- and 112-unit stacks. These tests use simulated inputs and cannot measure device latency or star rates. For a live check, inspect the troop counts before and after each wave. Look for a spell `confirmed at` message and a lower count on the next frame. A candidate or an unconfirmed tap alone does not establish that a charge was used.

## Bundled R8 models and optional overrides

The default V5.2 bundle includes the R8 building detector (`v5_640.onnx`) and R8 Town Hall reader (stored under the existing filename `hall_r6.onnx`). It retains `detail52.onnx` for building levels and the R7 locator for recovery. No extra model folder is needed.

A known scout level takes priority in live scans. Otherwise the reader can correct an initial TH11–13 level only if all five crops agree at 92% confidence or higher. Other known levels need four votes at 80% or higher. An unknown level needs three votes at 75% or higher.

To test optional model overrides, stop all farm processes, create `farmbot/assets/r8` beside the bundled assets, copy trusted exports there and restart. You can instead point the environment variable `COCFARM_R8_DIR` at a folder containing the files. For a packaged Windows build, use this variable or the assets directory under `_internal/farmbot`. Keep the original files in place for rollback.

| Optional file | Required format |
| --- | --- |
| `detail_r8.onnx` | RGB crops scaled to 0–1, float32 NCHW, dynamic batch of 32×32 images, 36 probabilities per crop. |
| `hall_r8.onnx` | Same crop format, OpenCV DNN compatible, batch of five. Used to resolve an uncertain Town Hall. |
| `labels.json` | JSON array specifying the crop class order. Include it to catch ordering mistakes. |
| `v5_640.onnx` | Optional replacement detector with the original images input [1,3,480,640], output [1,64,4800], class order, coordinates and names metadata. Omit it to keep the production detector. |

Both crop models must emit other, TH1 through TH19, then AD1 through AD16, in that order. Check the training export against `farmbot/assets/vision52.json`. A shape check alone cannot detect mislabeled outputs. Keep soft training labels out of the inference classes. The loader tests overrides at startup and falls back to the bundled models on initialization failure. Remove the override directory or unset the variable and restart to roll back. Check the log for the active paths and SHA-256 hashes.

## Compare versions before switching farms

Run the existing benchmark from the repository root with the same images and hardware. Keep overrides outside the default folder for the first run. This PowerShell example uses DirectML and requires both external reader files for the second run. The `--require-r8` flag checks for those explicit overrides.

```powershell
Remove-Item Env:COCFARM_R8_DIR -ErrorAction SilentlyContinue
python -m scripts.benchmark_vision52 datasets/coc_v4_local --repeat 10 --require-dml --output bundled.json
$env:COCFARM_R8_DIR = 'C:\models\r8'
python -m scripts.benchmark_vision52 datasets/coc_v4_local --repeat 10 --require-dml --require-r8 --output overrides.json
```

Review the recorded hashes, latency percentiles and missed or duplicate Town Halls and Air Defenses. The scanner benchmark measures observable detections. Ground-truth labels are needed for accuracy. These still images cannot measure spell use or attack outcomes.

For live evaluation, use matched batches across similar armies, enemy strengths and hero availability. Save a separate learner file for each experiment. The local learner retains the most recent 1,000 recorded outcomes. Read a farm's file beside its history with the following command.

```powershell
python -m scripts.combat_results .\star_learner.json
```

Compare the triple rate, damage and unused-spell episodes within each matching group. Up means the enemy Town Hall is higher. Unknown levels stay separate. A missing star read does not count as a zero-star loss. Historical farming records lack the new matchup key and appear as legacy. Track unread results separately when evaluating a farm. Start with one farm and collect at least 500 matched battles before drawing conclusions.
