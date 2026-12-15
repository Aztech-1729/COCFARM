"""Verified Clash of Clans building counts, caps, and max levels through Town Hall 19.

Used by ``tactical_vision.py`` post-processing to drop physically impossible duplicate
detections (e.g. ``2 townhall``, ``2 clancastle``, ``6 ad``, ``5 inferno``) while keeping
the highest-confidence detections for every valid TH1-TH19 village layout.

Sources (Clash of Clans Fandom Wiki / Supercell TH18 Nov 2025 & TH19 Nov 2026 updates):
- TH19 ("Clash of Titans", Nov 16 2026) adds a 5th Air Defense, Firecracker Tower
  (merging Scattershots + Archer Towers), Spiky Tower, Guardian Shrine, and Town Hall troops.
- TH17-TH18 merge Eagle Artillery into the Town Hall / Guardians, introduce Giga Bomb (1),
  Firespitters (2), Multi-Gear Tower, and Super Wizard Tower merges.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from farmbot.tactical_vision import Detection

MAX_TOWN_HALL = 19

# Absolute maximum simultaneous count across all official Home Village Town Halls (TH1-TH19).
# Unmerged limits are kept for Cannon (7), Archer Tower (8), and Wizard Tower (6) so TH10-TH18
# villages are never under-counted.
GLOBAL_MAX_COUNTS: dict[str, int] = {
    "army_camp": 4,
    "hero_hall": 1,
    "laboratory": 1,
    "blacksmith": 1,
    "townhall": 1,
    "th13": 1,
    "clancastle": 1,
    "eagle": 1,
    "monolith": 1,
    "dark_storage": 1,
    "giga_bomb": 1,
    "airsweeper": 2,
    "bombtower": 2,
    "scattershot": 2,
    "spell_tower": 2,
    "firespitter": 2,
    "inferno": 3,
    "xbow": 4,
    "mortar": 4,
    "gold_storage": 4,
    "elixir_storage": 4,
    "ad": 5,  # 4 at TH9-TH18, 5th unlocked at TH19
    "heropad": 6,  # 4 classic altars pre-TH17; 6 heroes total at TH17-TH19
    "wizztower": 6,  # 5 at TH10-TH17; 6 unmerged at TH18
    "cannon": 7,  # unmerged TH10-TH16 (merged into Ricochet/Multi-Gear by TH17+)
    "archertower": 8,  # unmerged TH11-TH16 (merged into Multi-Archer/Multi-Gear/Firecracker)
    "collector": 17,  # 7 Gold Mines + 7 Elixir Collectors + 3 Dark Elixir Drills
}

# Tighter per-label caps for TH1-TH18 villages (e.g. 5th Air Defense only exists at TH19).
TH_PRE19_MAX_COUNTS: dict[str, int] = {
    **GLOBAL_MAX_COUNTS,
    "ad": 4,
}

# Confidence required to keep a rare TH19-only extra slot when explicit TH level is unknown.
TH19_EXTRA_AD_CONF = 0.86
TH17_PLUS_MARKERS = frozenset({"firespitter", "giga_bomb", "multi_gear_tower", "revenge_tower"})

# Reference max building/hero levels verified through TH19 (for analytics & future upgrades).
TH19_MAX_LEVELS: dict[str, int] = {
    "townhall": 19,
    "clancastle": 15,
    "ad": 17,
    "inferno": 12,
    "xbow": 14,
    "wizztower": 17,
    "mortar": 18,
    "gold_storage": 20,
    "elixir_storage": 20,
    "gold_mine": 18,
    "elixir_collector": 18,
    "dark_elixir_drill": 12,
    "firecracker_tower": 2,
    "barbarian_king": 115,
    "archer_queen": 115,
    "minion_prince": 100,
    "grand_warden": 90,
    "royal_champion": 60,
    "dragon_duke": 30,
}

# Equivalent labels that share a single real-world village quota.
SHARED_QUOTA_GROUPS: tuple[tuple[str, ...], ...] = (
    ("townhall", "th13"),
)


# Apply only to a confirmed enemy level. A missing reading is not a low Town Hall.
UNLOCK = {
    "ad": 4, "airsweeper": 6, "hidden_tesla": 7, "bombtower": 8,
    "xbow": 9, "inferno": 10, "eagle": 11, "scattershot": 13,
    "monolith": 15, "spell_tower": 15, "ricochet_cannon": 16,
    "multi_archer_tower": 16, "firespitter": 17, "giga_bomb": 17,
    "multi_gear_tower": 17, "super_wizard_tower": 17, "revenge_tower": 18,
}


def max_count_for(label: str, town_hall: int | None = None) -> int | None:
    """Return official max building count for ``label`` (or ``None`` if uncapped)."""
    if town_hall is not None and 1 <= town_hall <= MAX_TOWN_HALL:
        if town_hall < UNLOCK.get(label, 1) or (label == "eagle" and town_hall >= 17):
            return 0
        if label == "mortar" and town_hall <= 7:
            return (0, 0, 0, 1, 1, 1, 2, 3)[town_hall]
        if label == "cannon" and town_hall <= 8:
            return (0, 2, 2, 2, 2, 3, 3, 5, 5)[town_hall]
        if label == "inferno" and town_hall <= 11:
            return 2
        if label == "ad" and town_hall < 9:
            return 1 + (town_hall >= 6) + (town_hall >= 7)
        if label == "airsweeper" and town_hall < 9:
            return 1
    if town_hall is not None and 1 <= town_hall <= 18:
        return TH_PRE19_MAX_COUNTS.get(label)
    return GLOBAL_MAX_COUNTS.get(label)


def cap_detections_with_anomalies(
    detections: tuple[Detection, ...] | list[Detection],
    *,
    town_hall: int | None = None,
) -> tuple[tuple[Detection, ...], tuple[str, ...]]:
    """Cap duplicate detections and also report raw pre-cap duplicate anomaly tags."""
    ordered = sorted(detections, key=lambda d: -d.confidence)
    has_th17_plus = any(d.label in TH17_PLUS_MARKERS for d in ordered)
    counts: dict[str, int] = {}
    group_counts: dict[tuple[str, ...], int] = {}
    kept: list[Detection] = []
    anomalies: set[str] = set()
    label_to_group = {lbl: grp for grp in SHARED_QUOTA_GROUPS for lbl in grp}

    for det in ordered:
        lbl = det.label
        grp = label_to_group.get(lbl)
        if grp is not None:
            grp_cap = min((max_count_for(x, town_hall) or 999) for x in grp)
            if group_counts.get(grp, 0) >= grp_cap:
                if "townhall" in grp:
                    anomalies.add("th_duplicate_anomaly")
                continue
            group_counts[grp] = group_counts.get(grp, 0) + 1
            counts[lbl] = counts.get(lbl, 0) + 1
            kept.append(det)
            continue

        cap = max_count_for(lbl, town_hall)
        if cap is not None:
            if cap == 0:
                anomalies.add(f"{lbl}_level_anomaly")
                continue
            seen = counts.get(lbl, 0)
            if seen >= cap:
                if lbl in ("ad", "eagle", "inferno", "clancastle"):
                    anomalies.add(f"{lbl}_duplicate_anomaly")
                continue
            # When TH is unknown, require TH17+ markers and high confidence for the TH19-only 5th AD.
            if lbl == "ad" and town_hall is None and seen >= 4 and not (has_th17_plus and det.confidence >= TH19_EXTRA_AD_CONF):
                anomalies.add("ad_duplicate_anomaly")
                continue
        counts[lbl] = counts.get(lbl, 0) + 1
        kept.append(det)
    return tuple(kept), tuple(sorted(anomalies))


def cap_detections(
    detections: tuple[Detection, ...] | list[Detection],
    *,
    town_hall: int | None = None,
) -> tuple[Detection, ...]:
    """Drop physically impossible duplicate detections, keeping highest-confidence boxes."""
    kept, _ = cap_detections_with_anomalies(detections, town_hall=town_hall)
    return kept
