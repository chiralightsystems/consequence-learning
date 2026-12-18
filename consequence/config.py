"""Configuration files are strict UTF-8 JSON objects."""
from __future__ import annotations

import json
import math
from pathlib import Path


def _number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite value in JSON: {value}")
    return number


def _object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate key in JSON: {key}")
        result[key] = value
    return result


def load_json_object(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"),
                       object_pairs_hook=_object, parse_constant=_number, parse_float=_number)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value
