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
- `GET /api/v1/logs?farm=1&lines=120` — Redacted tail of `logs/farmbot.log`.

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
- `POST /api/v1/ai/command` — Natural-language setup (`{"farm": 1, "prompt": "min gold 250k and bob rush", "apply": true}`). Uses local Ollama when enabled, with a built-in deterministic parser fallback.

### Farm Control, Profiles, Strategies & TH Plans
- `POST /api/v1/control/{farm_id}/start` — Start farming.
- `POST /api/v1/control/{farm_id}/pause` — Pause after the current action.
- `POST /api/v1/control/{farm_id}/resume` — Resume farming.
- `POST /api/v1/control/{farm_id}/stop` — Stop gracefully.
- `POST /api/v1/control/{farm_id}/stop_now` — Stop immediately.
- `POST /api/v1/control/{farm_id}/mode` — Set `{"mode": "home" | "builder" | "auto"}`.
- `GET /api/v1/profiles?farm=1` / `POST /api/v1/profiles/select` — List or switch saved account profiles.
- `GET /api/v1/strategies?farm=1` / `POST /api/v1/strategies/apply` — List or apply built-in TH strategies and saved setups.
- `GET /api/v1/thplans?farm=1` / `PUT /api/v1/thplans/{level}` — Read or update per-Town-Hall upgrade plans (`{"only": [...], "research_only": [...]}`).
