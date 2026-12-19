"""Stat scaling number -> letter grade (E/D/C/B/A/S) for Bloodborne weapons.

Source: the game's own param MenuValueTableParam (gameparam.parambnd.dcx), rows 100-106:
    row 100: value 110 -> TextID 11051 "S"   (CompareType 1)
    row 101: value  85 -> TextID 11052 "A"   (CompareType 1)
    row 102: value  65 -> TextID 11053 "B"   (CompareType 1)
    row 103: value  55 -> TextID 11054 "C"   (CompareType 1)
    row 104: value  30 -> TextID 11055 "D"   (CompareType 1)
    row 105: value   1 -> TextID 11056 "E"   (CompareType 1)
    row 106: value   0 -> TextID 11050 "-"   (CompareType 2, fallback)
Letter texts resolved from msg/engus/menu.msgbnd.dcx (FMG entries 11050-11056).
Interpretation: a scaling value grades as the first threshold it meets (value >= threshold).
CompareType semantics are not documented in soulstruct (enum is "TODO"); the ">=" reading is
inferred from the table shape (E's threshold is 1, so a strict ">" would never grade 1 as E).
Verified against in-game screen / Fextralife pairs: 19 E, 20 E, 33 D, 40 D, 43 D, 45 D, 60 C.
Boundaries 1/30/55/65/85/110 are not yet verified in game.
"""

# (minimum scaling value, letter), highest first.
THRESHOLDS = [(110, "S"), (85, "A"), (65, "B"), (55, "C"), (30, "D"), (1, "E")]


def letter(n):
    """Return the scaling letter for scaling number n; "-" when there is no grade (0, or below 1)."""
    for minimum, grade in THRESHOLDS:
        if n >= minimum:
            return grade
    return "-"
