"""Closed-loop battle self-learning: contextual UCB1 bandit, failure diagnostics,
and automatic hard-example screenshot collection for offline ONNX retraining.
"""

from __future__ import annotations

import json
import hashlib
from uuid import uuid4
import logging
import math
import threading
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from farmbot import starlog
from farmbot.geometry import Point

if TYPE_CHECKING:
    from farmbot.config import Config
    from farmbot.tactical_vision import DefenseScan

log = logging.getLogger(__name__)

LEARNER_FILE = "star_learner.json"
HARD_EXAMPLES_DIR = Path("screens/hard_examples")
MAX_HARD_EXAMPLES = 200

TACTICAL_ARMS: dict[str, dict[str, float | int]] = {
    "balanced_th": {
        "th_weight_mult": 1.0,
        "sweeper_mult": 1.0,
        "rage_lead": 0.45,
        "rage_gap_mult": 1.0,
        "freeze_bias": 1.0,
        "funnel_extra": 0,
    },
    "th_rush": {
        "th_weight_mult": 1.45,
        "sweeper_mult": 0.90,
        "rage_lead": 0.48,
        "rage_gap_mult": 0.92,
        "freeze_bias": 1.05,
        "funnel_extra": 0,
    },
    "anti_sweeper_flank": {
        "th_weight_mult": 0.95,
        "sweeper_mult": 1.65,
        "rage_lead": 0.40,
        "rage_gap_mult": 1.0,
        "freeze_bias": 1.0,
        "funnel_extra": 1,
    },
    "heavy_core_freeze": {
        "th_weight_mult": 1.15,
        "sweeper_mult": 1.10,
        "rage_lead": 0.52,
        "rage_gap_mult": 0.85,
        "freeze_bias": 1.30,
        "funnel_extra": 0,
    },
}

_LOCK = threading.Lock()


def learner_path(cfg: Config) -> Path | None:
    """Path to persistent ``star_learner.json`` beside ``bot.history``."""
    history = getattr(cfg.bot, "history", "")
    if not history:
        return None
    from farmbot import instances

    return instances.resolve(cfg, history).with_name(LEARNER_FILE)


def archetype_key(
    scan: DefenseScan | None,
    edges: dict[str, list[Point]] | None,
    center: Point | None,
    kind: str | None,
    width: int,
    *,
    town_hall: int | None = None,
) -> str:
    """Bucket scanned base layout into a compact contextual archetype key."""
    if town_hall is not None and town_hall > 0:
        th_tier = "th14+" if town_hall >= 14 else ("th11_13" if town_hall >= 11 else "th_low")
    elif scan is not None and scan.of("monolith", "scattershot", "firespitter"):
        th_tier = "th14+"
    elif scan is not None and scan.of("eagle", "inferno", "xbow"):
        th_tier = "th11_13"
    else:
        th_tier = "th_low"

    outline = [p for pts in (edges or {}).values() for p in pts]
    fp = starlog.footprint(outline, width) or "std"
    ads = list(scan.air_defenses) if scan is not None else []
    ad_lay = starlog.ad_layout(ads, center, outline) or "mixed"
    army_k = kind if kind in ("air", "ground") else "mixed"
    return f"{th_tier}|{fp}|{ad_lay}|{army_k}"


def compute_reward(
    *,
    stars: int | None,
    damage: int | None,
    taken: float | None,
    failures: list[str] | tuple[str, ...] = (),
    objective: str = "farming",
) -> float:
    """Normalized battle outcome score in `[0.0, 1.0]` combining stars, damage, and loot."""
    eff_taken = max(0.0, min(1.0, float(taken))) if taken is not None else None
    if objective == "max_stars":
        # A triple always wins. Keep diagnostic failures out of the outcome score.
        if stars == 3:
            return 1.0
        return round(.28 * (stars or 0) + .14 * (damage or 0) / 100, 4)
    if objective == "balanced":
        return round(.45 * (stars or 0) / 3 + .25 * (damage or 0) / 100 + .30 * (eff_taken or 0.), 4)
    if stars == 3:
        dmg_s = 1.0
        loot_s = eff_taken if eff_taken is not None else 1.0
        base = 0.52 + 0.30 * dmg_s + 0.18 * loot_s
    elif stars is not None:
        star_s = max(0, min(3, int(stars))) / 3.0
        if damage is not None:
            dmg_s = max(0.0, min(1.0, float(damage) / 100.0))
        elif eff_taken is not None:
            dmg_s = eff_taken
        else:
            dmg_s = star_s
        loot_s = eff_taken if eff_taken is not None else dmg_s
        base = 0.52 * star_s + 0.30 * dmg_s + 0.18 * loot_s
    elif eff_taken is not None:
        dmg_s = max(0.0, min(1.0, float(damage) / 100.0)) if damage is not None else eff_taken
        base = 0.65 * eff_taken + 0.35 * dmg_s
    elif damage is not None:
        base = max(0.0, min(1.0, float(damage) / 100.0))
    else:
        base = 0.45
    penalties = sum(0.06 for f in failures if f != "red_line_refused")
    return round(max(0.0, min(1.0, base - penalties)), 4)


class BattleLearner:
    """Thread-safe persistent UCB1 + decayed-mean bandit tuning tactical variants per archetype."""

    def __init__(self, file_path: Path | None) -> None:
        self.path = file_path
        self._data = self._load()

    def _empty(self) -> dict[str, Any]:
        return {"version": 1, "archetypes": {}, "history": [], "anomalies": 0}

    def _load(self) -> dict[str, Any]:
        if self.path is None or not self.path.is_file():
            return self._empty()
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("archetypes"), dict):
                return {**self._empty(), **loaded}
        except Exception:
            pass
        return self._empty()

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.path)
        except Exception as exc:
            log.debug("Could not persist learner state: %s", exc)

    def _refresh(self) -> None:
        # The UI, active bot and reset endpoint may hold different instances.
        # Call only inside the same lock as the subsequent read or write.
        if self.path is not None:
            self._data = self._load()

    def select_arm(self, arch: str, *, explore_c: float = 0.35) -> tuple[str, dict[str, float | int]]:
        """Select highest UCB1 tactical variant for ``arch`` (explores each arm once first)."""
        with _LOCK:
            self._refresh()
            bucket = self._data["archetypes"].setdefault(arch, {})
            total = sum(int(stats.get("n", 0)) for stats in bucket.values())
            for arm_name, arm_cfg in TACTICAL_ARMS.items():
                if int(bucket.get(arm_name, {}).get("n", 0)) == 0:
                    return arm_name, dict(arm_cfg)

            best_arm = "balanced_th"
            best_ucb = -1.0
            ln_total = math.log(max(total, 1))
            for arm_name in TACTICAL_ARMS:
                stats = bucket.get(arm_name, {})
                n = max(1, int(stats.get("n", 1)))
                mean_r = float(stats.get("mean_reward", 0.5))
                ucb = mean_r + explore_c * math.sqrt(ln_total / n)
                if ucb > best_ucb:
                    best_ucb = ucb
                    best_arm = arm_name
            return best_arm, dict(TACTICAL_ARMS[best_arm])

    def record_outcome(
        self,
        arch: str,
        arm: str,
        *,
        stars: int | None = None,
        damage: int | None = None,
        taken: float | None = None,
        failures: list[str] | tuple[str, ...] = (),
        sweepers_hit: int = 0,
    ) -> float | None:
        """Update arm statistics and persist recent compact episode telemetry.

        Skips empty episodes where ``stars``, ``damage``, and ``taken`` are all ``None`` so
        aborted/unobserved runs never dilute real UCB1 reward estimates.
        """
        if stars is None and damage is None and taken is None:
            return None
        if stars == 3 and damage is None:
            damage = 100
        if arm not in TACTICAL_ARMS:
            arm = "balanced_th"
        objective = arch.split("|", 1)[0]
        if objective == "max_stars" and stars is None:
            return None
        reward = compute_reward(stars=stars, damage=damage, taken=taken, failures=failures,
                                objective=objective)
        with _LOCK:
            self._refresh()
            bucket = self._data["archetypes"].setdefault(arch, {})
            stats = bucket.setdefault(arm, {"n": 0, "mean_reward": 0.0, "stars_sum": 0, "failures": {}})
            n = int(stats["n"]) + 1
            alpha = max(0.18, 1.0 / n)
            prev = float(stats["mean_reward"])
            stats["n"] = n
            stats["mean_reward"] = round(prev + alpha * (reward - prev), 4)
            stats["stars_sum"] = int(stats.get("stars_sum", 0)) + int(stars or 0)
            stats["last_reward"] = reward
            fmap = stats.setdefault("failures", {})
            for tag in failures:
                fmap[tag] = int(fmap.get(tag, 0)) + 1
            if failures:
                self._data["anomalies"] = int(self._data.get("anomalies", 0)) + len(failures)

            hist = self._data.setdefault("history", [])
            hist.append({
                "time": datetime.now().isoformat(timespec="seconds"),
                "archetype": arch,
                "arm": arm,
                "reward": reward,
                "stars": stars,
                "damage": damage,
                "taken": round(taken, 3) if taken is not None else None,
                "failures": list(failures),
                "sweepers_hit": sweepers_hit,
            })
            self._data["history"] = hist[-1000:]
            self._save()
        return reward

    def summary(self) -> dict[str, Any]:
        """Structured read-only view for Web UI and `/api/v1/learn`."""
        with _LOCK:
            self._refresh()
            arch_out: dict[str, Any] = {}
            for arch, arms in self._data.get("archetypes", {}).items():
                best_arm = max(
                    arms.items(),
                    key=lambda kv: float(kv[1].get("mean_reward", 0.0)),
                    default=("balanced_th", {}),
                )[0]
                arch_out[arch] = {"best_arm": best_arm, "arms": arms}
            return {
                "path": str(self.path) if self.path else None,
                "total_episodes": sum(
                    int(st.get("n", 0))
                    for arms in self._data.get("archetypes", {}).values()
                    for st in arms.values()
                ),
                "archetypes": arch_out,
                "recent": list(self._data.get("history", [])[-20:]),
                "hard_examples_count": count_hard_examples(),
            }

    def sanitize(self) -> int:
        """Drop empty null-outcome episodes from history and recompute clean arm stats."""
        with _LOCK:
            self._refresh()
            raw_hist = list(self._data.get("history", []))
            kept = [
                h for h in raw_hist
                if not (h.get("stars") is None and h.get("damage") is None and h.get("taken") is None)
            ]
            removed = len(raw_hist) - len(kept)
            archetypes: dict[str, dict[str, Any]] = {}
            anomalies = 0
            for ep in kept:
                arch = str(ep.get("archetype") or "")
                arm = str(ep.get("arm") or "balanced_th")
                if not arch:
                    continue
                if arm not in TACTICAL_ARMS:
                    arm = "balanced_th"
                stars = ep.get("stars")
                damage = 100 if stars == 3 and ep.get("damage") is None else ep.get("damage")
                taken = ep.get("taken")
                failures = list(ep.get("failures") or [])
                reward = compute_reward(stars=stars, damage=damage, taken=taken, failures=failures,
                                        objective=arch.split("|", 1)[0])
                ep["damage"] = damage
                ep["reward"] = reward
                bucket = archetypes.setdefault(arch, {})
                stats = bucket.setdefault(arm, {"n": 0, "mean_reward": 0.0, "stars_sum": 0, "failures": {}})
                n = int(stats["n"]) + 1
                alpha = max(0.18, 1.0 / n)
                prev = float(stats["mean_reward"])
                stats["n"] = n
                stats["mean_reward"] = round(prev + alpha * (reward - prev), 4)
                stats["stars_sum"] = int(stats.get("stars_sum", 0)) + int(stars or 0)
                stats["last_reward"] = reward
                fmap = stats.setdefault("failures", {})
                for tag in failures:
                    fmap[tag] = int(fmap.get(tag, 0)) + 1
                anomalies += len(failures)
            self._data = {"version": 1, "archetypes": archetypes, "history": kept[-1000:], "anomalies": anomalies}
            self._save()
            return removed

    def reset(self) -> None:
        with _LOCK:
            self._data = self._empty()
            self._save()


def diagnose_battle(
    game: Any,
    *,
    taken: float | None = None,
    stars: int | None = None,
    damage: int | None = None,
) -> list[str]:
    """Infer structured failure / anomaly tags from battle state and result."""
    tags: list[str] = []
    scan = getattr(game, "tactical_scan", None)
    if scan is not None:
        counts = scan.counts
        total = len(scan.detections)
        if total >= 14 and counts.get("townhall", 0) + counts.get("th13", 0) == 0:
            tags.append("no_th_detected")
        if counts.get("ad", 0) > 4:
            tags.append("ad_duplicate_anomaly")
        if counts.get("eagle", 0) > 1:
            tags.append("eagle_duplicate_anomaly")
        for raw_tag in getattr(scan, "raw_anomalies", ()) or ():
            if raw_tag not in tags:
                tags.append(raw_tag)
    if getattr(game, "deploy_failed", None):
        tags.append("deploy_refused")
    if getattr(game, "unspent_spells_end", 0) >= 2:
        tags.append("spells_unused")
    if getattr(game, "sweeper_headwind_flag", False):
        tags.append("sweeper_headwind")
    if stars is not None and stars == 0 and (damage is not None and damage < 35):
        tags.append("low_damage_abort")
    elif taken is not None and taken < 0.25 and (stars or 0) == 0:
        tags.append("low_loot_taken")
    return tags


def capture_owner(cfg):
    key = (str(getattr(cfg, "home", "")), str(cfg.bot.history), cfg.profiles.active)
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]


_CAPTURE_LOCK = threading.Lock()


def save_example(folder, image, payload, limit):
    if limit < 1:
        return None
    with _CAPTURE_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{uuid4().hex}.png"
        meta = path.with_suffix(".json")
        staged = path.with_suffix(".tmp.png")
        try:
            if not cv2.imwrite(str(staged), image):
                return None
            meta.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
            if not path.exists():
                meta.unlink(missing_ok=True)
        for old in sorted(folder.glob("*.png"), key=lambda p: p.stat().st_mtime_ns)[:-limit]:
            old.unlink(missing_ok=True)
            old.with_suffix(".json").unlink(missing_ok=True)
        return path


def count_hard_examples(out_dir: Path | None = None) -> int:
    out_dir = out_dir or HARD_EXAMPLES_DIR
    if not out_dir.is_dir():
        return 0
    return sum(1 for p in out_dir.rglob("*.png"))


def maybe_capture_hard_example(
    screen: np.ndarray | None,
    scan: DefenseScan | None,
    reasons: list[str] | tuple[str, ...],
    *,
    stars: int | None = None,
    damage: int | None = None,
    out_dir: Path | None = None,
    battle_id: str | None = None,
    scene: str = "scout",
) -> Path | None:
    """Save a hard-example screenshot + metadata JSON when vision anomalies or poor outcomes occur."""
    if screen is None or getattr(screen, "size", 0) == 0 or not reasons:
        return None
    try:
        payload = {
            "reasons": list(reasons),
            "battle_id": battle_id,
            "scene": scene,
            "stars": stars,
            "damage": damage,
            "detections": scan.to_dict() if scan is not None else None,
        }
        return save_example(out_dir or HARD_EXAMPLES_DIR, screen, payload, MAX_HARD_EXAMPLES)
    except Exception as exc:
        log.debug("Hard-example capture skipped: %s", exc)
        return None
