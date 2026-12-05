"""Conservative evidence routing from the CAD exporter names."""

from enum import StrEnum
import re
import unicodedata


class ComponentFamily(StrEnum):
    BOLT_OR_SCREW = "bolt_or_screw"
    NUT = "nut"
    WASHER = "washer"
    COVER_PLATE = "cover_plate"
    ENCLOSURE = "enclosure"
    UNKNOWN = "unknown"


TERMS = {
    ComponentFamily.BOLT_OR_SCREW: {"bolt", "bolts", "screw", "screws"},
    ComponentFamily.NUT: {"nut", "nuts"},
    ComponentFamily.WASHER: {"washer", "washers"},
    ComponentFamily.COVER_PLATE: {"cover", "covers"},
    ComponentFamily.ENCLOSURE: {"box", "enclosure", "enclosures"},
}


def classify_name(name: str) -> ComponentFamily:
    normalized = unicodedata.normalize("NFKC", name).casefold()
    tokens = set(re.findall(r"[a-z]+", normalized))
    matched = [family for family, terms in TERMS.items() if tokens & terms]
    return matched[0] if len(matched) == 1 else ComponentFamily.UNKNOWN
