"""Fuzzy lamp/map names (tools_api.resolve_name), offline: python3 models/common/test_tools_names.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools_api import fix_item, resolve_name  # noqa: E402

LAMPS = ['1st Floor Sickroom', 'Abandoned Old Workshop', 'Advent Plaza', 'Altar of Despair', "Amygdala's Chamber",
         'Byrgenwerth', 'Cathedral Ward', 'Central Yharnam', 'Church of the Good Chalice', 'Forbidden Grave',
         'Forbidden Woods', 'Forsaken Castle Cainhurst', 'Grand Cathedral', 'Graveyard of the Darkbeast', 'Great Bridge',
         'Hemwick Charnel Lane', "Hunter's Dream", 'Hypogean Gaol', 'Lecture Building', 'Lecture Building 2nd Floor',
         "Logarius' Seat", 'Lumenflower Gardens', "Mergo's Loft: Base", "Mergo's Loft: Middle", 'Moonside Lake',
         'Nightmare Frontier', 'Nightmare of Mensis', 'Old Yharnam', 'Tomb of Oedon', 'Upper Cathedral Ward',
         "Vileblood Queen's Chamber", "Wet Nurse's Lunarium", "Witch's Abode", "Yahar'gul Chapel",
         "Yahar'gul, Unseen Village", '[DLC] Astral Clocktower', '[DLC] Coast', '[DLC] Fishing Hamlet',
         "[DLC] Hunter's Nightmare", '[DLC] Lighthouse Hut', '[DLC] Lumenwood Garden', '[DLC] Nightmare Church',
         '[DLC] Nightmare Grand Cathedral', '[DLC] Research Hall', '[DLC] Underground Corpse Pile']

RESOLVES = {
    "First Floor Sick Room": "1st Floor Sickroom",
    "first floor sickroom": "1st Floor Sickroom",
    "Great Bridge, Lamp": "Great Bridge",
    "the great bridge lamp": "Great Bridge",
    "Cainhurst": "Forsaken Castle Cainhurst",
    "Castle Cainhurst": "Forsaken Castle Cainhurst",
    "Hunters Dream": "Hunter's Dream",
    "hunter's dream": "Hunter's Dream",
    "Cathedral Ward": "Cathedral Ward",           # exact beats "Upper Cathedral Ward"
    "Lecture Building": "Lecture Building",       # exact beats "... 2nd Floor"
    "lecture building second floor": "Lecture Building 2nd Floor",
    "Fishing Hamlet": "[DLC] Fishing Hamlet",
    "Astral Clock Tower": "[DLC] Astral Clocktower",
    "Mergos Loft Base": "Mergo's Loft: Base",
    "Iosefka's clinic sickroom": None,            # not a lamp: must not guess
    "Byrgenwerth": "Byrgenwerth",
    "Hemwick": "Hemwick Charnel Lane",
    "Old Yarnam": "Old Yharnam",
}
AMBIGUOUS = ["Yahargul", "Forbidden", "Mergo's Loft", "First"]


def test_resolves():
    bad = {q: resolve_name(q, LAMPS) for q, want in RESOLVES.items() if resolve_name(q, LAMPS)[0] != want}
    assert not bad, bad


def test_ambiguous_gives_choices():
    for q in AMBIGUOUS:
        exact, close = resolve_name(q, LAMPS)
        assert exact is None and close and len(close) <= 3, (q, exact, close)
    assert set(resolve_name("Yahargul", LAMPS)[1]) == {"Yahar'gul Chapel", "Yahar'gul, Unseen Village"}



ITEM_CASES = {"Amygdala Arm": "Amygdalan Arm", "ludwigs holy blade": "Ludwig's Holy Blade", "Kirk hammer": "Kirkhammer",
              "blood vials": "Blood Vial", "Moonlight sword": "Holy Moonlight Sword", "Saw Cleaver": "Saw Cleaver",
              "zzz banana": None}


def test_item_names():
    bad = {q: fix_item(q) for q, want in ITEM_CASES.items() if fix_item(q)[0] != want}
    assert not bad, bad


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
