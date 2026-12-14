# COCFARM Local Agent REST API

COCFARM exposes a full local HTTP REST API so any AI agent, script, or browser can inspect, configure, tune, and control every farm instance.

## Enabling & Connection Details

Enable **Dashboard in a browser** under **Advanced → App** (or set `[web] enabled = true` in `farmbot.toml`).

- **Base URL (local PC):** `http://127.0.0.1:8765` (port configurable via `web.port`)
- **Base URL (LAN, when `web.lan = true`):** `http://<your-lan-ip>:8765`
- **API Key:** `web.token` (auto-generated on startup if empty; shown and copyable in **Advanced → App**)
- **Interactive Docs:** `GET /docs?token=<key>`
- **OpenAPI 3.1 Spec:** `GET /openapi.json?token=<key>`

### Authentication

Every request must include `web.token` using any of:
1. Header: `X-API-Key: <token>`
2. Header: `Authorization: Bearer <token>`
3. Query parameter: `?token=<token>`

Requests without a valid token or with an unrecognized `Host` header receive `403`. Write/control endpoints require `web.api_control = true` (disabled by default, opt in under Advanced → App).

---

## Endpoints

### Discovery & Telemetry
- `GET /api/v1/info` — Version, URLs, farm IDs, and available 1-click presets.
- `GET /api/v1/status` — Live status, active account, mode, Town Hall, storage caps, today/7-day stats, and recent attacks.
- `GET /api/v1/village?farm=1` — Parsed `village.json` export, builders/lab, helpers (`Builder's Apprentice` & `Lab Assistant` recommendations), active timers, locked features, and upgrade advice.
- `GET /api/v1/attacks?farm=1&limit=50` — Attack history (`attacks.csv`).
- `GET /api/v1/logs?farm=1&lines=120` — Redacted global tail across all farms from `logs/farmbot.log`.

### Configuration & Presets
- `GET /api/v1/config?farm=1` — Full sanitized configuration JSON (secrets masked).
- `GET /api/v1/config/schema?farm=1` — Every setting path, kind, bounds, and current value.
- `PATCH /api/v1/config` (or `POST /api/v1/config`) — Validate and atomically save partial settings:
  ```json
  {
    "farm": 1,
    "changes": {
      "search.min_gold": 250000,
      "search.fast_search": true,
      "search.dead_min_total": 200000,
      "attack.smart_spells": true,
      "upgrade.enabled": true
    }
  }
  ```
- `POST /api/v1/config/preset` — Apply a curated 1-click preset (`max_farm`, `dead_base_barch`, `bob_rush`, `war_push`, `maintain_only`):
  ```json
  { "farm": 1, "preset": "max_farm" }
  ```
- `POST /api/v1/ai/command` — Natural-language setup (`{"farm": 1, "prompt": "min gold 250k and bob rush", "apply": true}`). Uses the built-in deterministic parser.

### Farm Control, Profiles, Strategies & TH Plans
- `POST /api/v1/control/{farm_id}/start` — Start farming.
- `POST /api/v1/control/{farm_id}/pause` — Pause after the current action.
- `POST /api/v1/control/{farm_id}/resume` — Resume farming.
- `POST /api/v1/control/{farm_id}/stop` — Stop gracefully.
- `POST /api/v1/control/{farm_id}/stop_now` — Stop immediately.
- `POST /api/v1/control/{farm_id}/mode` — Set `{"mode": "home" | "builder" | "auto"}`.
- `GET /api/v1/profiles?farm=1` / `POST /api/v1/profiles/select` — List or switch saved account profiles.
- `GET /api/v1/strategies?farm=1` / `POST /api/v1/strategies/apply` — List or apply built-in TH strategies and saved setups.
- `GET /api/v1/thplans?farm=1` / `PUT /api/v1/thplans/{level}` — Read or update per-Town-Hall upgrade plans (`{"only": [...], "research_only": [...]}`). Both arrays are required. Use exact pick names and send two empty arrays to clear a level.

## Write safety and training

Dashboard access and write control are separate settings. Existing installations should check their saved web.api_control value. Keep it off for monitoring. Use the X-API-Key or Authorization header in scripts. Browser links containing tokens should be treated as credentials. Keep LAN access off on untrusted networks.

A 504 from a queued UI operation means the callback was cancelled before it started. If the operation was already running, HTTP 202 returns an ID in details.id. Check GET /api/v1/operations?id=ID before retrying. A completed callback may still have an application-level error. Check the resulting state. The last 128 operation references are kept in memory.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /api/v1/learn?farm=1 | Read the farm learner |
| POST | /api/v1/learn/reset | Reset the selected learner |
| GET | /api/v1/autotrain | Check interpreter, CUDA, reviewed clusters and eligibility |
| POST | /api/v1/autotrain/run | Preview by default. Pass JSON booleans for dry_run, promote and force |
| POST | /api/v1/autotrain/rollback | Restore the previous validated model generation |

A training response with started=true only confirms submission. Check history for the result. Force skips the new-village count only. It cannot enable training on drafts or bypass CUDA, split checks or promotion checks. The status endpoint returns a cached training summary and may initially report refreshing=true.

## Optional components

Use a source checkout and Python 3.12. Install only the extras you need.

- Run `python -m pip install -e ".[vision,stream]"` for ONNX Runtime and PyAV. Place scrcpy and its matching scrcpy-server together on PATH. Without scrcpy, Android screenrecord can stream through FFmpeg on PATH or directly through PyAV. The Windows executable can use an external FFmpeg. When neither decoder is installed, or a fresh frame is unavailable, the bot uses ordinary ADB screenshots. The battle log identifies the active decoder and any stalls. Set `COCFARM_DISABLE_STREAM=1` to compare screenshot-only operation.
- The original model and policy live at models/coc_defenses.onnx and models/coc_defenses.json. Use COCFARM_MODELS_DIR for an alternate writable location. Both files must be present to promote. Training requires the scripts in the source checkout.
- Create a separate environment with `python -m venv .venv-train`. Install a CUDA-compatible PyTorch build and then `.venv-train/Scripts/python.exe -m pip install -e ".[training]"` on Windows. On Linux use .venv-train/bin/python. Set FARM_TRAIN_PYTHON to an absolute interpreter path if using another environment. The ordinary lock file does not provision GPU training.

## Dataset and recovery procedure

1. Enable **Save training screenshots** only if local capture is wanted. The app stores up to 200 hard and 120 positive examples per profile under screens. Captures can contain player information. Keep these files private.
2. From the project root run `python scripts/prepare_v4_dataset.py --out datasets/coc_v4_local`. Each preparation needs an empty destination to avoid overwriting reviewed labels. Preserve the previous folder before rebuilding.
3. Review the labels against the images. Set verified to true and needs_review to false on each reviewed manifest entry. Keep distinct villages in train and valid. The normal automatic threshold is 40 new reviewed clusters. Each job copies reviewed files to a unique verified folder and records image and label hashes in samples.json.
4. Use a separate screens/holdout folder with at least ten independent PNG screenshots for promotion. Inspect the benchmark report in runs/coc_v4. A candidate needs matching classes, compatible shapes, mAP50–95 of at least 0.25 and recall of at least 0.50. Neither score nor precision can regress. Missing Town Halls and duplicate counts cannot increase. Median inference time must stay within 1.5 times baseline. These are initial engineering thresholds and should be calibrated on representative hardware.
5. Promotion validates the previous and candidate ONNX/JSON pairs by CPU inference and swaps one active index. The original pair stays intact. Rollback checks the selected pair again. Keep generations while a reader may be using them. Old directories beyond the rollback history and run snapshots require manual disk-space management. If a crash leaves a .publishing file, confirm its recorded process has exited and no training or publication is active before removing the stale file.
