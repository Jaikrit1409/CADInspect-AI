"""Strict validation of model observations. Physical labels are separate."""

from dataclasses import dataclass
import json
import math


STATUSES = ("PRESENT", "ABSENT", "UNCERTAIN")
TEXT_FIELDS = ("visible_evidence", "expected_shape", "observed_shape")
BOOL_FIELDS = ("occlusion", "image_quality_limitation", "repeated_component_ambiguity", "manual_review")


@dataclass(frozen=True)
class AIObservation:
    component_id: str
    status: str
    visible_evidence: str
    expected_shape: str
    observed_shape: str
    occlusion: bool
    image_quality_limitation: bool
    repeated_component_ambiguity: bool
    manual_review: bool
    self_reported_confidence: float | None = None


def response_schema(identifier):
    properties = {"component_id": {"type": "string", "enum": [identifier]},
                  "status": {"type": "string", "enum": list(STATUSES)}}
    properties.update((field, {"type": "string"}) for field in TEXT_FIELDS)
    properties.update((field, {"type": "boolean"}) for field in BOOL_FIELDS)
    return {"type": "object", "properties": {
        **properties, "self_reported_confidence": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
    }, "required": list(properties), "additionalProperties": False}


def parse_observation(text, identifier):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate response field {key}")
            result[key] = value
        return result

    try:
        value = json.loads(text, object_pairs_hook=unique)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Invalid model JSON: {error}") from error
    required = set(response_schema(identifier)["required"])
    if (not isinstance(value, dict) or required - value.keys()
            or value.keys() - required - {"self_reported_confidence"}):
        raise ValueError("Missing or unexpected model response fields")
    if value["component_id"] != identifier or value["status"] not in STATUSES:
        raise ValueError("Model response has the wrong component identifier or status")
    if any(type(value[field]) is not bool for field in BOOL_FIELDS):
        raise ValueError("Limitation and review flags must be booleans")
    if any(not isinstance(value[field], str) or not value[field].strip() or len(value[field]) > 1000
           for field in TEXT_FIELDS):
        raise ValueError("Evidence descriptions must be nonempty short strings")
    confidence = value.get("self_reported_confidence")
    if confidence is not None and (type(confidence) not in (int, float)
                                   or not 0 <= confidence <= 1 or not math.isfinite(confidence)):
        raise ValueError("Invalid self-reported confidence")
    return AIObservation(**value)
