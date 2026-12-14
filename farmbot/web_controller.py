"""Thread-safe controller bridging HTTP REST API requests and FarmbotWindow."""

from __future__ import annotations

import logging
import secrets
from concurrent.futures import Future
from copy import deepcopy
import re
import threading
from dataclasses import asdict, fields
from datetime import datetime
from typing import TYPE_CHECKING, Any

from farmbot import accounts, advice, form, gamedata, history, instances, logshare, presets, setups, strategies, thplans, townhall, upgradable
from farmbot.web import ApiError, json_flag

if TYPE_CHECKING:
    from farmbot.config import Config

log = logging.getLogger(__name__)

CALL_TIMEOUT = 8.0
SECRET_PATHS = {
    ("notify", "discord_webhook"),
    ("notify", "telegram_token"),
    ("web", "token"),
}


def _sanitize_config(cfg: Config) -> dict[str, Any]:
    data = asdict(cfg)
    for section, key in SECRET_PATHS:
        if section in data and key in data[section] and data[section][key]:
            data[section][key] = "(set)"
    return data


def _validate_plans(plans: object) -> None:
    from farmbot.tasks.row_names import PICKS

    if not isinstance(plans, dict):
        raise ApiError(400, "Expected a Town Hall plan object")
    for level, plan in plans.items():
        if str(level) not in {str(n) for n in thplans.LEVELS} or not isinstance(plan, dict) or set(plan) != set(thplans.KEYS):
            raise ApiError(400, "Each Town Hall plan requires only and research_only")
        for key, group in (("only", "buildings"), ("research_only", "research")):
            picks = plan[key]
            if not isinstance(picks, list) or any(not isinstance(p, str) or p not in PICKS[group] for p in picks):
                raise ApiError(400, f"{key} must be an array of valid names from {group}")


def _flatten_changes(raw: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested section dicts into dotted paths (``search.min_gold``)."""
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if isinstance(val, dict) and "." not in key and key not in ("upgrade.plans", "plans"):
            for sub_k, sub_v in val.items():
                if isinstance(sub_v, dict) and key == "attack" and sub_k == "deploy_lines":
                    out["attack.deploy_lines"] = sub_v
                else:
                    out[f"{key}.{sub_k}"] = sub_v
        else:
            out[key] = val
    return out


def _coerce_for_form(path: str, value: Any) -> Any:
    """Accept clean JSON types (bool, int, float, list, str) for ``form.validate``."""
    f = form.BY_PATH.get(path)
    if f is None:
        return value
    if f.kind == "percent" and isinstance(value, (int, float)):
        # Allow both 0.45 (fraction) if explicitly <= 1.0? No, form percent is 0..100:
        # keep numbers >= 1 as 0..100, and fractional < 1 only when path range starts >= 1?
        # Safer: treat numeric values directly as 0..100 percentages (documented in schema).
        return str(value)
    if f.kind in ("int", "instance", "float") and isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if f.kind == "amount" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(int(value))
    return value


def fallback_nl_command(prompt: str) -> tuple[dict[str, Any], str]:
    """Deterministic fallback parser when Ollama is disabled/unavailable."""
    low = prompt.lower()
    changes: dict[str, Any] = {}
    notes: list[str] = []

    def amount(pattern: str) -> str | None:
        m = re.search(pattern, low)
        return m.group(1).replace(",", "") if m else None

    for key, pat in (
        ("search.min_gold", r"(?:min\s*gold|gold)\s*(?:to|=|:)?\s*(\d[\d.,]*\s*[km]?)"),
        ("search.min_elixir", r"(?:min\s*elixir|elixir)\s*(?:to|=|:)?\s*(\d[\d.,]*\s*[km]?)"),
        ("search.min_dark", r"(?:min\s*dark|dark)\s*(?:to|=|:)?\s*(\d[\d.,]*\s*[km]?)"),
        ("search.min_total_loot", r"(?:total\s*loot|min\s*total)\s*(?:to|=|:)?\s*(\d[\d.,]*\s*[km]?)"),
    ):
        got = amount(pat)
        if got:
            changes[key] = got.replace(" ", "")
            notes.append(f"{key}={changes[key]}")

    for phrase, updates in (
        ("fast search", {"search.fast_search": True}),
        ("slow search", {"search.fast_search": False}),
        ("dead base", {"search.dead_base_only": True}),
        ("bob rush", {"builder.bob_rush": True, "builder.upgrade": True}),
        ("6th builder", {"builder.bob_rush": True, "builder.upgrade": True}),
        ("smart spells", {"attack.smart_spells": True}),
        ("tactical ai", {"attack.tactical_ai": True, "attack.tactical_funnel": True, "attack.tactical_spells": True}),
        ("tactical attack", {"attack.placement": "tactical", "attack.tactical_ai": True,
                             "attack.tactical_funnel": True, "attack.tactical_spells": True}),
        ("disable tactical", {"attack.tactical_ai": False, "attack.tactical_funnel": False,
                              "attack.tactical_spells": False}),
        ("auto mode", {"bot.mode": "auto"}),
        ("home mode", {"bot.mode": "home"}),
        ("builder mode", {"bot.mode": "builder"}),
        ("enable upgrades", {"upgrade.enabled": True}),
        ("disable upgrades", {"upgrade.enabled": False}),
        ("enable walls", {"walls.enabled": True}),
        ("disable walls", {"walls.enabled": False}),
        ("maintain only", {"search.maintain_only": True}),
    ):
        if phrase in low:
            changes.update(updates)
            notes.append(phrase)

    return changes, ("Parsed locally: " + ", ".join(notes)) if notes else "No matching settings recognized"


class WebController:
    """Thread-safe controller exposed to ``web.Dashboard``."""

    def __init__(self, hub):
        self.hub = hub
        self._operations = {}
        self._lock = threading.Lock()

    def operation(self, key):
        with self._lock:
            future = self._operations.get(key)
        if future is None:
            raise ApiError(404, "Unknown or expired operation")
        if not future.done():
            return {"state": "running"}
        return {"state": "failed" if future.exception() else "completed"}

    def _on_ui(self, fn):
        if threading.current_thread() is threading.main_thread():
            return fn()
        future = Future()

        def work() -> None:
            if not future.set_running_or_notify_cancel():
                return
            try:
                future.set_result(fn())
            except Exception as exc:
                future.set_exception(exc)

        self.hub.events.put(("call", work))
        try:
            return future.result(timeout=CALL_TIMEOUT)
        except TimeoutError as exc:
            if future.done():
                return future.result()
            if future.cancel():
                raise ApiError(504, "Timed out before execution, request cancelled") from exc
            key = secrets.token_hex(16)
            with self._lock:
                self._operations[key] = future
                if len(self._operations) > 128:
                    self._operations.pop(next(iter(self._operations)))
            raise ApiError(202, "Already running, check status before retrying", {"id": key}) from exc

    def _window(self, farm_id: int):
        win = self.hub.farm_windows().get(farm_id)
        if win is None:
            raise ApiError(404, f"Farm {farm_id} does not exist")
        return win

    def farm_ids(self) -> list[int]:
        return self._on_ui(lambda: sorted(self.hub.farm_windows()))

    def extra_status(self) -> dict[str, Any]:
        from farmbot import autotrain, learner, tactical_vision

        def read():
            out = {}
            for fid, win in sorted(self.hub.farm_windows().items()):
                v = win.current_village() if hasattr(win, "current_village") else None
                bot = getattr(win, "_active_bot", None)
                game = getattr(bot, "game", None)
                live_scan = getattr(game, "tactical_scan", None)
                scan = live_scan.to_dict() if live_scan is not None else getattr(win, "_last_tactical_scan", None)
                dev = getattr(game, "device", None)
                stream = dev.stream_stats() if callable(getattr(dev, "stream_stats", None)) else None
                sw_dirs = getattr(game, "sweeper_orientations", ()) or ()
                inf_modes = getattr(game, "inferno_modes", {}) or {}
                arm_pick = getattr(game, "learner_choice", None)
                bl_path = learner.learner_path(win.config)
                out[str(fid)] = {
                    "running": bool(win._running()),
                    "paused": bool(win.pause_event.is_set()) if win._running() else False,
                    "mode": win.config.bot.mode,
                    "account": win.config.profiles.active,
                    "town_hall": v.town_hall if v else None,
                    "builders": v.builders if v else None,
                    "storage": win.config.storage.of("home"),
                    "builder_storage": win.config.storage.of("builder"),
                    "last_tactical_scan": scan,
                    "stream": stream,
                    "combat_insights": {
                        "learner_arm": arm_pick,
                        "sweeper_angles": [
                            {"center": list(o.center), "angle_deg": o.angle_deg, "conf": o.confidence}
                            for o in sw_dirs
                        ],
                        "inferno_modes": {f"{k[0]},{k[1]}": val for k, val in inf_modes.items()},
                    },
                    "learner": learner.BattleLearner(bl_path).summary() if bl_path is not None else None,
                }
            return out

        return {"farm_details": self._on_ui(read), "tactical_onnx": tactical_vision.status_info(),
                "autotrain": autotrain.cached_readiness()}

    def get_autotrain(self) -> dict[str, Any]:
        from farmbot import autotrain

        return {"ok": True, "autotrain": autotrain.readiness()}

    def run_autotrain(self, body: dict[str, Any]) -> dict[str, Any]:
        from farmbot import autotrain

        return autotrain.run_cycle(
            dry_run=json_flag(body, "dry_run", True),
            promote=json_flag(body, "promote"),
            force=json_flag(body, "force"),
            imgsz=max(320, min(1280, int(body.get("imgsz") or 960))),
            epochs=max(1, min(200, int(body.get("epochs") or 40))),
            batch=max(1, min(64, int(body.get("batch") or 4))),
        )

    def rollback_autotrain(self) -> dict[str, Any]:
        from farmbot import autotrain

        return autotrain.rollback_model()

    def get_learner(self, farm_id: int) -> dict[str, Any]:
        from farmbot import learner

        def read():
            win = self._window(farm_id)
            path = learner.learner_path(win.config)
            return {"ok": True, "farm": farm_id, "learner": learner.BattleLearner(path).summary()}

        return self._on_ui(read)

    def reset_learner(self, farm_id: int) -> dict[str, Any]:
        from farmbot import learner

        def reset():
            win = self._window(farm_id)
            path = learner.learner_path(win.config)
            bl = learner.BattleLearner(path)
            bl.reset()
            return {"ok": True, "farm": farm_id, "message": f"Reset learned bandit stats for Farm {farm_id}"}

        return self._on_ui(reset)

    def get_config(self, farm_id: int) -> dict[str, Any]:
        def read():
            win = self._window(farm_id)
            return {
                "ok": True,
                "farm": farm_id,
                "account": win.config.profiles.active,
                "config_path": str(win.config_path),
                "config": _sanitize_config(win.config),
            }

        return self._on_ui(read)

    def get_schema(self, farm_id: int) -> dict[str, Any]:
        def read():
            win = self._window(farm_id)
            current = form.form_values(win.config)
            schema = []
            for f in form.FIELDS:
                if f.path.startswith(("notify.", "web.token")):
                    val = "(set)" if current.get(f.path) else ""
                else:
                    val = current.get(f.path)
                schema.append({
                    "path": f.path,
                    "kind": f.kind,
                    "low": f.low,
                    "high": f.high,
                    "current": val,
                })
            return {"ok": True, "farm": farm_id, "fields": schema}

        return self._on_ui(read)

    def patch_config(self, farm_id: int, raw_changes: dict[str, Any]) -> dict[str, Any]:
        return self._apply_settings(farm_id, _flatten_changes(raw_changes))

    def _apply_settings(self, farm_id: int, flat: dict[str, Any], strategy: strategies.Strategy | None = None) -> dict[str, Any]:
        if "upgrade.plans" in flat:
            _validate_plans(flat["upgrade.plans"])
        if not flat and strategy is None:
            raise ApiError(400, "No config changes provided")

        def apply():
            win = self._window(farm_id)
            unknown = [p for p in flat if p not in form.BY_PATH]
            if unknown:
                raise ApiError(400, f"Unknown setting path(s): {', '.join(unknown)}", {"unknown": unknown})
            current = win.collect()
            merged = dict(current)
            for path, val in flat.items():
                if form.BY_PATH[path].kind == "bool":
                    json_flag(flat, path)
                merged[path] = _coerce_for_form(path, val)
            _, errors = form.validate(merged)
            if errors:
                raise ApiError(400, "Validation failed", {"errors": errors})
            # Widget callbacks (including minimums_by_hand) and autosave must
            # operate on a private copy until persistence succeeds.
            live = win.config
            before = deepcopy(live)
            staged = deepcopy(before)
            win.config = staged
            try:
                if strategy is not None:
                    staged.attack = strategies.applied(staged.attack, strategy)
                for path in sorted(flat, key=lambda p: (p in ("bot.mode", "schedule.enabled"), p)):
                    win._set_value(path, merged[path])
                if callable(getattr(win, "_minimums_typed", None)) and any(
                    p in flat for p in ("search.min_gold", "search.min_elixir", "search.min_dark")
                ):
                    win._minimums_typed()
                if not win._autosave():
                    raise ApiError(400, "Failed to validate or save updated config")
            except Exception:
                changed = win.collect()
                for path, old in current.items():
                    if changed.get(path) != old:
                        win._set_value(path, old)
                raise
            finally:
                win.config = live
            # Preserve the references held by Bot, including section objects,
            # and leave unrelated runtime updates alone.
            for section in fields(live):
                old_section = getattr(before, section.name)
                new_section = getattr(staged, section.name)
                for item in fields(new_section):
                    value = getattr(new_section, item.name)
                    if value != getattr(old_section, item.name):
                        setattr(getattr(live, section.name), item.name, value)
            return {
                "ok": True,
                "farm": farm_id,
                "applied": sorted(flat),
                "message": f"Updated {len(flat)} setting(s) on Farm {farm_id}",
                "config": _sanitize_config(win.config),
            }

        return self._on_ui(apply)

    def apply_preset(self, farm_id: int, preset_id: str) -> dict[str, Any]:
        preset = presets.BY_ID.get(preset_id)
        if preset is None:
            raise ApiError(404, f"Unknown preset '{preset_id}'", {"available": list(presets.BY_ID)})
        res = self.patch_config(farm_id, dict(preset.changes))
        res["preset"] = preset.id
        res["message"] = f"Applied preset '{preset.name}' to Farm {farm_id}"
        return res

    def control(self, farm_id: int, action: str, body: dict[str, Any]) -> dict[str, Any]:
        if action == "mode":
            mode = body.get("mode")
            if mode not in ("home", "builder", "auto"):
                raise ApiError(400, "mode must be home, builder or auto")
            changes = {"bot.mode": mode}
            if mode == "auto" and self._on_ui(lambda: not self._window(farm_id).config.bot.stop_when_full):
                changes["bot.stop_when_full"] = ["gold", "elixir"]
            return {**self.patch_config(farm_id, changes), "mode": mode}

        def run():
            win = self._window(farm_id)
            if action == "start":
                win.start(show=False)
                return {"ok": True, "farm": farm_id, "action": "start", "message": f"Farm {farm_id} start triggered"}
            if action == "pause":
                if win._running() and not win.pause_event.is_set():
                    win.stop()
                return {"ok": True, "farm": farm_id, "action": "pause", "message": f"Farm {farm_id} pausing"}
            if action == "resume":
                if win._running() and win.pause_event.is_set():
                    win.start(show=False)
                return {"ok": True, "farm": farm_id, "action": "resume", "message": f"Farm {farm_id} resumed"}
            if action == "stop":
                win.stop_soon()
                return {"ok": True, "farm": farm_id, "action": "stop", "message": f"Farm {farm_id} stopping"}
            if action == "stop_now":
                win.stop_now()
                return {"ok": True, "farm": farm_id, "action": "stop_now", "message": f"Farm {farm_id} stopped now"}
            if action == "save":
                ok = win._autosave()
                return {"ok": ok, "farm": farm_id, "message": "Saved" if ok else "Validation error"}
            raise ApiError(404, f"Unknown control action '{action}'")

        return self._on_ui(run)

    def get_profiles(self, farm_id: int) -> dict[str, Any]:
        def read():
            win = self._window(farm_id)
            pdir = accounts.Profiles.beside(win.config_path).folder
            found = sorted(p.stem for p in pdir.glob("*.toml")) if pdir.is_dir() else []
            return {
                "ok": True,
                "farm": farm_id,
                "active": win.config.profiles.active,
                "default": win.config.profiles.default,
                "switch_list": list(win.config.profiles.switch_list),
                "profiles": found,
            }

        return self._on_ui(read)

    def select_profile(self, farm_id: int, profile: str) -> dict[str, Any]:
        if not profile.strip():
            raise ApiError(400, "profile is required")

        def run():
            win = self._window(farm_id)
            if win._running():
                raise ApiError(409, "Cannot switch profile while farm is running; stop it first")
            if profile not in accounts.Profiles.beside(win.config_path).names():
                raise ApiError(404, "Unknown profile")
            win._pick_profile(profile)
            return {"ok": True, "farm": farm_id, "active": win.config.profiles.active}

        return self._on_ui(run)

    def get_village(self, farm_id: int) -> dict[str, Any]:
        def read():
            win = self._window(farm_id)
            vpath = win.village_file(win.config.profiles.active or None)
            v = win.current_village()
            if v is None:
                return {"ok": True, "farm": farm_id, "village": None, "message": "No village export cached yet"}
            now_ts = datetime.now().timestamp()
            up_path = upgradable.path_for(vpath)
            rec = advice.recommend(v, up_path, now_ts)
            tips = [
                {"title": t.title, "why": t.why, "picks": list(t.picks), "research": list(t.research)}
                for t in rec.tips
            ]
            app_target = townhall.apprentice_job(v, now_ts, helper=townhall.BUILDERS_APPRENTICE)
            lab_target = townhall.apprentice_job(
                v, now_ts, ids={*gamedata.TROOPS, *gamedata.SPELLS}, helper=townhall.LAB_ASSISTANT,
            )
            return {
                "ok": True,
                "farm": farm_id,
                "account": win.config.profiles.active,
                "town_hall": v.town_hall,
                "read_on": v.read_on,
                "builders": v.builders,
                "builder_base_builders": v.builder_base_builders,
                "locked": townhall.locked(v),
                "finishing": {str(k): list(times) for k, times in v.finishing.items()},
                "builder_finishing": {k: list(times) for k, times in v.builder_finishing.items()},
                "helpers": {str(k): list(val) for k, val in v.helpers.items()},
                "recommended_apprentice_target": app_target,
                "recommended_lab_assistant_target": lab_target,
                "advice": tips,
                "advice_note": rec.note,
                "storage": win.config.storage.of("home"),
                "builder_storage": win.config.storage.of("builder"),
            }

        return self._on_ui(read)

    def get_strategies(self, farm_id: int) -> dict[str, Any]:
        def read():
            win = self._window(farm_id)
            saved = setups.load_all(win._setups_file())
            builtin = [
                {"name": s.name, "kind": s.kind, "levels": [s.levels.start, s.levels.stop - 1],
                 "army": s.army, "how": s.how, "settings": dict(s.settings)}
                for s in strategies.STRATEGIES
            ]
            return {"ok": True, "farm": farm_id, "builtin": builtin, "saved": saved}

        return self._on_ui(read)

    def apply_strategy(self, farm_id: int, name: str) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise ApiError(400, "Strategy or setup name is required")
        builtin = strategies.named(name)
        if builtin is not None:
            changes = {f"attack.{k}": v for k, v in builtin.settings.items() if f"attack.{k}" in form.BY_PATH}
            res = self._apply_settings(farm_id, changes, builtin)
            res["applied"] = sorted(f"attack.{k}" for k in builtin.settings)
            res["strategy"] = builtin.name
            res["message"] = f"Applied strategy '{builtin.name}' to Farm {farm_id}"
            return res

        def load_saved():
            win = self._window(farm_id)
            return setups.load_all(win._setups_file()).get(name)

        data = self._on_ui(load_saved)
        if data is None:
            raise ApiError(404, f"Strategy or saved setup '{name}' not found")
        changes = {f"attack.{k}": v for k, v in data.items() if f"attack.{k}" in form.BY_PATH}
        res = self.patch_config(farm_id, changes)
        res["setup"] = name
        res["message"] = f"Loaded saved setup '{name}' on Farm {farm_id}"
        return res

    def get_thplans(self, farm_id: int) -> dict[str, Any]:
        def read():
            win = self._window(farm_id)
            return {"ok": True, "farm": farm_id, "plans": thplans.clean(win.config.upgrade.plans)}

        return self._on_ui(read)

    def set_thplan(self, farm_id: int, level: int, only: list, research_only: list) -> dict[str, Any]:
        if level not in thplans.LEVELS:
            raise ApiError(400, f"Town Hall level must be between 1 and {max(thplans.LEVELS)}")

        def update():
            win = self._window(farm_id)
            _validate_plans({str(level): {"only": only, "research_only": research_only}})
            plans = thplans.with_plan(win.config.upgrade.plans, level, only, research_only)
            self.patch_config(farm_id, {"upgrade.plans": plans})
            return {"ok": True, "farm": farm_id, "level": level, "plans": thplans.clean(win.config.upgrade.plans)}

        return self._on_ui(update)

    def get_attacks(self, farm_id: int, limit: int) -> dict[str, Any]:
        def read():
            win = self._window(farm_id)
            path = instances.resolve(win.config, win.config.bot.history) if win.config.bot.history else None
            rows = history.read_all(path) if path else []
            recent = [
                {
                    "time": r.time.isoformat(),
                    "account": r.account,
                    "target": asdict(r.target),
                    "gained": asdict(r.gained) if r.gained else None,
                    "searches": r.searches,
                    "stars": r.stars,
                    "damage": r.damage,
                }
                for r in reversed(rows[-limit:])
            ]
            return {"ok": True, "farm": farm_id, "count": len(rows), "recent": recent}

        return self._on_ui(read)

    def get_logs(self, farm_id: int, lines: int) -> dict[str, Any]:
        def read_cfg():
            win = self._window(farm_id)
            return accounts.Profiles.beside(win.config_path).names()

        names = self._on_ui(read_cfg)
        path = logshare.log_file()
        if path is None or not path.is_file():
            return {"ok": True, "scope": "global", "lines": []}
        raw = path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
        scrubbed = logshare.scrub("\n".join(raw), names=names).splitlines()
        return {"ok": True, "scope": "global", "lines": scrubbed}

    def ai_command(self, farm_id: int, prompt: str, apply_changes: bool) -> dict[str, Any]:
        prompt = prompt.strip()
        if not prompt:
            raise ApiError(400, "prompt is required")
        changes, note = fallback_nl_command(prompt)
        applied_res = None
        if apply_changes and changes:
            applied_res = self.patch_config(farm_id, changes)
        return {
            "ok": True,
            "engine": "local",
            "changes": changes,
            "note": note,
            "refused": [],
            "applied": bool(applied_res),
            "result": applied_res,
        }
