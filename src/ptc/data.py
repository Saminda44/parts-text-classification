"""A synthetic parts list whose descriptions are as messy as real ones.

Each part has a true *stocking type*:

* service  - replaced on a schedule (filters, plugs, oil seals at service)
* wear     - wears out with use (brake pads, chains, clutch plates)
* crash    - replaced after a fall or accident (levers, mirrors, fenders, indicators)
* cosmetic - bought for appearance, usually colour-specific (covers, decals, emblems)
* engine   - internal parts replaced at overhaul (pistons, valves, gaskets)

What makes it hard, on purpose:

* shared nouns: a COVER is cosmetic on the body (SIDE COVER, RED) but engine on the
  crankcase; a GASKET is engine in the cylinder head, service at an oil change; a PLATE
  is wear in the clutch, cosmetic as a number plate bracket trim,
* the catalogue section often decides the type, not the words,
* abbreviations (BRK, LVR, GSKT), dropped letters and colour codes,
* generic fasteners (BOLT, WASHER) that take the type of the assembly they sit in.

The truth labels are only used to build a small "hand-checked" gold set for evaluation;
training never sees them.
"""

from __future__ import annotations

import random

import pandas as pd

TYPES = ["service", "wear", "crash", "cosmetic", "engine"]

# (noun, possible qualifiers, section) -> type. Several nouns appear under more than one type.
TEMPLATES = {
    "service": [
        ("FILTER, OIL", ["", " ELEMENT"], "ENGINE OIL"),
        ("ELEMENT, AIR CLEANER", ["", " ASSY"], "INTAKE"),
        ("PLUG, SPARK", ["", " (NGK)"], "ELECTRICAL"),
        ("GASKET, DRAIN PLUG", [""], "ENGINE OIL"),
        ("SEAL, OIL", [" (FRONT FORK)", ""], "FRONT FORK"),
        ("O-RING", [" (FILTER COVER)", ""], "ENGINE OIL"),
        ("HOSE, FUEL", ["", " 1"], "FUEL"),
    ],
    "wear": [
        ("PAD, BRAKE", [" KIT", ""], "FRONT BRAKE"),
        ("SHOE, BRAKE", [" KIT", ""], "REAR BRAKE"),
        ("CHAIN, DRIVE", ["", " (428H)"], "DRIVE"),
        ("SPROCKET, DRIVEN", ["", " (41T)"], "DRIVE"),
        ("PLATE, FRICTION", [" 1", " 2", ""], "CLUTCH"),
        ("BEARING", ["", " (6302)"], "FRONT WHEEL"),
        ("CABLE, CLUTCH", ["", " ASSY"], "HANDLEBAR"),
        ("BELT, V", [""], "TRANSMISSION"),
    ],
    "crash": [
        ("LEVER, BRAKE", ["", " 1"], "HANDLEBAR"),
        ("LEVER, CLUTCH", [""], "HANDLEBAR"),
        ("MIRROR, REAR VIEW", [" LH", " RH"], "HANDLEBAR"),
        ("FENDER, FRONT", ["", " 1"], "FENDER"),
        ("FLASHER LIGHT ASSY", [" FRONT", " REAR"], "ELECTRICAL"),
        ("FOOTREST", [" LH", " RH", ""], "STAND"),
        ("COVER, SIDE", [" LH", " RH"], "BODY"),  # body cover: crash when plain
        ("BOLT, FLANGE", [" (8X25)", ""], "HANDLEBAR"),
    ],
    "cosmetic": [
        ("COVER, SIDE", [" LH (RED)", " RH (BLK)", " (BLU)"], "BODY"),
        ("EMBLEM", ["", " 1"], "FUEL TANK"),
        ("GRAPHIC", [" 1", " 2"], "BODY"),
        ("COVER, HEADLIGHT", [" (MAT GRY)", " (WHT)"], "HEADLIGHT"),
        ("PLATE, NUMBER", [" BRACKET (BLK)", ""], "FENDER"),
        ("PANEL, FRONT", [" (RED)", " (BLK)"], "BODY"),
    ],
    "engine": [
        ("PISTON", ["", " (STD)", " (0.25 OS)"], "CRANKSHAFT & PISTON"),
        ("RING SET, PISTON", ["", " (STD)"], "CRANKSHAFT & PISTON"),
        ("VALVE, INTAKE", [""], "CYLINDER HEAD"),
        ("GASKET, CYLINDER HEAD", ["", " 1"], "CYLINDER HEAD"),
        ("COVER, CRANKCASE", [" 1", " 2"], "CRANKCASE COVER"),
        ("CAMSHAFT", ["", " 1"], "CAMSHAFT & CHAIN"),
        ("BOLT, FLANGE", [" (6X30)", ""], "CYLINDER HEAD"),
        ("PLATE, CLUTCH", [""], "CLUTCH"),  # pressure plate: overhaul part, not wear
    ],
}
ABBREV = {
    "BRAKE": "BRK",
    "LEVER": "LVR",
    "GASKET": "GSKT",
    "CYLINDER": "CYL",
    "CLUTCH": "CLT",
    "FRONT": "FRT",
    "COVER": "CVR",
    "BEARING": "BRG",
    "FILTER": "FLTR",
    "SPROCKET": "SPRKT",
}


def _mess(text: str, rng: random.Random) -> str:
    words = text.split()
    out = []
    for w in words:
        core = w.strip(",")
        if core in ABBREV and rng.random() < 0.25:
            w = w.replace(core, ABBREV[core])
        elif len(core) > 5 and rng.random() < 0.04:  # a dropped letter
            i = rng.randrange(1, len(core) - 1)
            w = w.replace(core, core[:i] + core[i + 1 :])
        out.append(w)
    return " ".join(out)


def generate(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Parts list: part number, description, catalogue section, true type."""
    rng = random.Random(seed)
    weights = {"service": 0.18, "wear": 0.24, "crash": 0.2, "cosmetic": 0.16, "engine": 0.22}
    rows = []
    for i in range(n):
        t = rng.choices(TYPES, weights=[weights[k] for k in TYPES])[0]
        noun, quals, section = rng.choice(TEMPLATES[t])
        desc = _mess(noun + rng.choice(quals), rng)
        rows.append(
            {
                "Material": f"Q{i:05d}-{rng.randint(10000, 99999)}-00",
                "Material_description": desc,
                "section": section,
                "true_type": t,
            }
        )
    return pd.DataFrame(rows)
