"""Attack rating (AR) from a weapon row and player stats.

Model (Souls-style, UNVERIFIED in game beyond the Saw Cleaver check):
  curve(stat)  = piecewise interpolation of CalcCorrectGraph growth_percent over
                 stat_breakpoints (exponent per segment; 0 below first breakpoint,
                 100 at/above the last breakpoint). Stat is capped at 99.
  term         = base_damage * (scaling / 100) * (curve(stat) / 100)   per stat
  bonus_exact  = sum of terms for the stats that feed that damage type
  bonus        = floor(bonus_exact)          (rounding: floor, per the in-game integer)
  total        = base + bonus

Stat -> damage type (ELEMENT_STATS): physical uses strength, skill, bloodtinge; magic, fire
and lightning use arcane. Arcane NOT counted for physical: that is inferred from the Saw
Cleaver ground truth (+4), not confirmed. Adjust ELEMENT_STATS only with evidence.

Curves: data/ar_curves.json (made by tools/export_ar_curves.py). The curve id for a row is
row["curve_id"] if present, else curves["weapon_curve"][str(row["row"])].
"""
import json
import math
from pathlib import Path

CURVES_PATH = Path(__file__).resolve().parents[2] / "data" / "ar_curves.json"

ELEMENTS = ("physical", "magic", "fire", "lightning")
ELEMENT_STATS = {
    "physical": ("strength", "skill", "bloodtinge"),
    "magic": ("arcane",),
    "fire": ("arcane",),
    "lightning": ("arcane",),
}
# weapon row field -> player stat name
SCALING_FIELDS = {
    "strength": "scaling_strength",
    "skill": "scaling_skill",
    "bloodtinge": "scaling_bloodtinge",
    "arcane": "scaling_arcane",
}
STAT_CAP = 99


def load_curves(path=CURVES_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def curve_value(curve, stat):
    """Growth percent (0..100) of a curve row at a stat value."""
    xs, ys, adj = curve["stat_breakpoints"], curve["growth_percent"], curve["adjust_exponent"]
    s = min(float(stat), STAT_CAP)
    if s <= xs[0]:
        return ys[0]
    if s >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= s <= xs[i + 1]:
            t = (s - xs[i]) / (xs[i + 1] - xs[i])
            t = t ** adj[i + 1]
            return ys[i] + (ys[i + 1] - ys[i]) * t
    return ys[-1]


def curve_id(row, curves):
    if row.get("curve_id") is not None:
        return int(row["curve_id"])
    return int(curves["weapon_curve"][str(row["row"])])


def bonus_exact(row, stats, curves, element):
    """Unrounded bonus for one damage type."""
    base = float(row.get(element) or 0)
    if base == 0:
        return 0.0
    curve = curves["curves"][str(curve_id(row, curves))]
    total = 0.0
    for stat in ELEMENT_STATS[element]:
        scaling = float(row.get(SCALING_FIELDS[stat]) or 0)
        if scaling == 0:
            continue
        total += base * (scaling / 100.0) * (curve_value(curve, stats.get(stat, 0)) / 100.0)
    return total


def attack_rating(row, stats, curves):
    """{"physical": {"base","bonus","total"}, "magic": ..., "fire": ..., "lightning": ...}

    base = weapon base damage for that type (row field), bonus = floor(exact bonus),
    total = base + bonus. Stats: {"strength","skill","bloodtinge","arcane"} (GET /stats names).
    """
    out = {}
    for el in ELEMENTS:
        base = int(row.get(el) or 0)
        bonus = int(math.floor(bonus_exact(row, stats, curves, el) + 1e-9))
        out[el] = {"base": base, "bonus": bonus, "total": base + bonus}
    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import argparse
    ap = argparse.ArgumentParser(description="AR for an item_params row id at given stats")
    ap.add_argument("row_id")
    ap.add_argument("--str", type=int, default=0, dest="strength")
    ap.add_argument("--skl", type=int, default=0, dest="skill")
    ap.add_argument("--bt", type=int, default=0, dest="bloodtinge")
    ap.add_argument("--arc", type=int, default=0, dest="arcane")
    a = ap.parse_args()
    items = json.loads((CURVES_PATH.parent / "item_params.json").read_text(encoding="utf-8"))["items"]
    row = items[a.row_id]
    stats = {"strength": a.strength, "skill": a.skill, "bloodtinge": a.bloodtinge, "arcane": a.arcane}
    print(json.dumps(attack_rating(row, stats, load_curves()), indent=1))


def bonus_split(row, stats, curves, base, stat_set):
    """Unrounded bonus of one menu line with base `base` from the given stats only (Blood ATK = Bloodtinge, etc.)."""
    curve = curves["curves"][str(curve_id(row, curves))]
    total = 0.0
    for stat in stat_set:
        sc = float(row.get(SCALING_FIELDS[stat]) or 0)
        if sc:
            total += base * (sc / 100.0) * (curve_value(curve, stats.get(stat, 0)) / 100.0)
    return total
