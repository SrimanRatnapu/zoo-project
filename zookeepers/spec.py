"""The one list of behaviors, details and record fields. Everything else imports it."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime

CANT_TELL = "cant_tell"

# group -> behaviors
GROUPS: dict[str, tuple[str, ...]] = {
    "moving": ("walking", "running", "climbing", "hanging"),
    "still": ("resting", "sleeping"),
    "food_objects": ("eating", "drinking", "handling_object"),
    "social": ("grooming", "playing", "aggression"),
    "concern": ("rocking", "hair_plucking"),
}
BEHAVIORS: tuple[str, ...] = tuple(b for g in GROUPS.values() for b in g)
LABELS: tuple[str, ...] = BEHAVIORS + (CANT_TELL,)

# Extra signs that can accompany a behavior.
DETAILS: tuple[str, ...] = ("limping", "hunched", "slow")
MOVING_ONLY = {"limping"}

VISIBILITY = ("clear", "partial", "hidden")


@dataclass
class Record:
    """One answer about one chimp in one short clip."""

    chimp_id: str
    camera_id: str
    start: str  # ISO local time
    end: str
    behavior: str
    visibility: str
    note: str
    location: str = ""
    near: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    clip: str = ""
    model_version: str = "sim"

    def validate(self) -> "Record":
        if self.behavior not in LABELS:
            raise ValueError(f"unknown behavior {self.behavior!r}")
        if self.visibility not in VISIBILITY:
            raise ValueError(f"unknown visibility {self.visibility!r}")
        if bad := set(self.details) - set(DETAILS):
            raise ValueError(f"unknown details {sorted(bad)}")
        if MOVING_ONLY & set(self.details) and self.behavior not in GROUPS["moving"]:
            raise ValueError("limping needs a moving behavior")
        if self.visibility == "hidden" and self.behavior != CANT_TELL:
            raise ValueError("a hidden chimp must be labeled cant_tell")
        if self.chimp_id in self.near:
            raise ValueError("a chimp cannot be near itself")
        if datetime.fromisoformat(self.end) <= datetime.fromisoformat(self.start):
            raise ValueError("end must be after start")
        if not self.note.strip():
            raise ValueError("note is empty")
        return self

    def to_dict(self) -> dict:
        return asdict(self)


# The part the small model must produce. The tracker supplies the rest.
MODEL_FIELDS = ("behavior", "details", "visibility", "note")

PROMPT = (
    "You are watching a fixed zoo camera. Describe only the chimpanzee in the marked box.\n"
    f"behavior: one of {', '.join(LABELS)}.\n"
    f"details: any of {', '.join(DETAILS)}, or an empty list.\n"
    f"visibility: one of {', '.join(VISIBILITY)}.\n"
    "note: one short sentence about what can be seen. Do not guess at causes.\n"
    "If you cannot tell what the chimpanzee is doing, answer cant_tell.\n"
    'Reply with JSON only, with one behavior, like this: {"behavior": "...", "details": [], "visibility": "...", "note": "..."}'
)
