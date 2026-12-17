"""Summarize measured battle outcomes by goal, army and Town Hall matchup."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def report(history):
    groups = defaultdict(list)
    for row in history:
        parts = row["archetype"].split("|")
        if len(parts) == 7 and parts[0] in {"max_stars", "balanced"}:
            goal, tier, _, _, kind, army, gap = parts
        else:
            goal, tier, kind, army, gap = "legacy", parts[0], parts[-1], "unknown", "unknown"
        groups[goal, tier, kind, army, gap].append(row)
    for key, rows in sorted(groups.items()):
        stars = [r["stars"] for r in rows if r.get("stars") is not None]
        damage = [r["damage"] for r in rows if r.get("damage") is not None]
        yield (
            *key,
            len(rows),
            len(stars),
            stars.count(3),
            round(100 * stars.count(3) / len(stars), 2) if stars else None,
            round(mean(damage), 2) if damage else None,
            sum("spells_unused" in r.get("failures", []) for r in rows),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("learner", type=Path, help="Farm's star_learner.json")
    args = parser.parse_args()
    data = json.loads(args.learner.read_text(encoding="utf-8"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "goal",
            "enemy_tier",
            "army_kind",
            "units",
            "matchup",
            "episodes",
            "stars_read",
            "triples",
            "triple_pct",
            "mean_damage_pct",
            "unused_spells_episodes",
        )
    )
    writer.writerows(report(data["history"]))
