"""Turn known facts into a short note, and reject notes that claim more than was visible."""
from __future__ import annotations

import random
import re

from .spec import CANT_TELL

_BASE = {
    "walking": ["Walks {at}", "Moves on all fours {at}", "Crosses the ground {at}"],
    "running": ["Runs {at}", "Moves fast on all fours {at}"],
    "climbing": ["Climbs {at}", "Pulls up hand over hand {at}"],
    "hanging": ["Hangs by the arms {at}", "Swings from a handhold {at}"],
    "resting": ["Sits still {at}", "Rests {at}", "Sits and looks around {at}"],
    "sleeping": ["Lies down and does not move {at}", "Sleeps {at}"],
    "eating": ["Brings food to the mouth {at}", "Sits and eats {at}"],
    "drinking": ["Leans down and drinks {at}"],
    "handling_object": ["Turns an object over in the hands {at}", "Picks at an object {at}"],
    "grooming": ["Picks through the hair of {who} {at}", "Grooms {who} {at}"],
    "playing": ["Wrestles loosely with {who} {at}", "Plays with {who} {at}"],
    "aggression": ["Lunges at {who} {at}", "Charges {who} with hair raised {at}"],
    "rocking": ["Sits and rocks back and forth {at}", "Rocks the upper body in a steady rhythm {at}"],
    "hair_plucking": ["Pulls out its own hair {at}", "Plucks at the hair on one arm {at}"],
}
# For the chimp on the other side of a two-chimp behavior.
_RECEIVING = {
    "aggression": ["Backs away and crouches as {who} charges {at}", "Cowers while {who} lunges at it {at}"],
    "resting": ["Sits still while {who} grooms it {at}"],
    "sleeping": ["Lies still while {who} grooms it {at}"],
}
_DETAIL = {
    "limping": ["keeping weight off the {limb}", "limping on the {limb}"],
    "hunched": ["with a hunched back", "with the head low and shoulders rounded"],
    "slow": ["moving slowly", "with slow, heavy movements"],
}
# Words that state a cause or feeling. A camera cannot see these.
_GUESS = re.compile(
    r"\b(sick|ill|pain|hurt|injur\w*|sad|happy|depress\w*|lonely|bored|stress\w*|anxious|because|probably|disease|fever)\b",
    re.I,
)


def make_note(behavior: str, location: str, rng: random.Random, partner: str | None = None,
              details: list[str] | tuple = (), limb: str = "left hand", visibility: str = "clear", receiving: bool = False) -> str:
    if behavior == CANT_TELL:
        return rng.choice([
            "Too hidden to tell what it is doing.",
            "Only part of the body is in view, so the behavior is unclear.",
            "Out of clear view.",
        ])
    text = rng.choice(_RECEIVING[behavior] if receiving and behavior in _RECEIVING else _BASE[behavior]).format(at=f"at the {location}", who=partner or "another chimp")
    for d in details:
        text += ", " + rng.choice(_DETAIL[d]).format(limb=limb)
    if visibility == "partial":
        text += ", partly hidden"
    return text + "."


def note_problems(note: str, *, details: list[str] | tuple = (), known_ids: set[str] = frozenset(),
                  near: list[str] | tuple = ()) -> list[str]:
    """Reasons to reject a note. An empty list means it is fine."""
    out = []
    if _GUESS.search(note):
        out.append("states a cause or feeling")
    if re.search(r"\b(limp\w*|weight off)\b", note, re.I) and "limping" not in details:
        out.append("mentions a limp that is not in the facts")
    if re.search(r"\bhunch\w*\b", note, re.I) and "hunched" not in details:
        out.append("mentions a hunch that is not in the facts")
    for cid in known_ids:
        if re.search(rf"\b{re.escape(cid)}\b", note) and cid not in near:
            out.append(f"mentions {cid}, who is not nearby")
    if len(note.split()) > 35:
        out.append("is too long")
    return out
