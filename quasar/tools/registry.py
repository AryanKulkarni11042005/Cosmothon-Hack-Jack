"""Tool registry, OpenAI JSON schemas, dispatcher, and Qwen3.5 XML tool-call helpers."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from .catalog import catalog
from .identify import identify
from .scope_calc import scope_calc
from .sky_now import sky_now

TOOLS: dict[str, Callable[..., dict]] = {
    "sky_now": sky_now,
    "scope_calc": scope_calc,
    "catalog": catalog,
    "identify": identify,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "sky_now",
            "description": "Compute visible planets, Moon phase, twilight status, bright stars, and deep-sky targets for an observer location and time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lat": {"type": "number", "description": "Observer latitude in degrees (-90 to 90)."},
                    "lon": {"type": "number", "description": "Observer longitude in degrees (-180 to 180)."},
                    "datetime": {"type": "string", "description": "Optional ISO-8601 timestamp (defaults to now UTC)."},
                },
                "required": ["lat", "lon"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scope_calc",
            "description": "Compute telescope focal ratio, Dawes limit, limiting magnitude, magnification, true FOV, exit pupil, and 500-rule exposure time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "aperture_mm": {"type": "number", "description": "Aperture diameter in mm."},
                    "focal_length_mm": {"type": "number", "description": "Telescope or lens focal length in mm."},
                    "eyepiece_mm": {"type": "number", "description": "Optional eyepiece focal length in mm."},
                    "eyepiece_afov_deg": {"type": "number", "description": "Optional eyepiece apparent FOV in degrees (default 52)."},
                    "barlow": {"type": "number", "description": "Optional Barlow multiplier (default 1.0)."},
                    "sensor_focal_mm": {"type": "number", "description": "Optional camera lens focal length in mm for 500-rule."},
                    "crop_factor": {"type": "number", "description": "Camera crop factor (default 1.0)."},
                },
                "required": ["aperture_mm", "focal_length_mm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "catalog",
            "description": "Look up facts and coordinates for a Messier/NGC object, bright star, or Solar System planet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Object name or ID, e.g. 'M42', 'Sirius', 'Jupiter', 'NGC1976'."}
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "identify",
            "description": "Point & Ask: identify bright planets, Moon, stars, and Messier objects near a sky altitude and azimuth.",
            "parameters": {
                "type": "object",
                "properties": {
                    "alt_deg": {"type": "number", "description": "Altitude above horizon in degrees (0-90)."},
                    "az_deg": {"type": "number", "description": "Compass azimuth in degrees (0=N, 90=E, 180=S, 270=W)."},
                    "lat": {"type": "number", "description": "Observer latitude in degrees."},
                    "lon": {"type": "number", "description": "Observer longitude in degrees."},
                    "datetime": {"type": "string", "description": "Optional ISO-8601 timestamp."},
                    "radius_deg": {"type": "number", "description": "Search cone radius in degrees (default 15)."},
                },
                "required": ["alt_deg", "az_deg", "lat", "lon"],
            },
        },
    },
]

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNC_RE = re.compile(r"<function=([A-Za-z0-9_]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def _coerce_scalar(val: str) -> Any:
    s = val.strip()
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() == "null":
        return None
    try:
        if "." not in s and "e" not in s.lower():
            return int(s)
        return float(s)
    except ValueError:
        pass
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    return s


def format_xml_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Format a tool invocation in Qwen3.5's native XML tool-call syntax."""
    lines = ["<tool_call>", f"<function={name}>"]
    for k, v in arguments.items():
        if v is None:
            continue
        lines.append(f"<parameter={k}>")
        lines.append(json.dumps(v) if isinstance(v, (dict, list)) else str(v))
        lines.append("</parameter>")
    lines.extend(["</function>", "</tool_call>"])
    return "\n".join(lines)


def parse_xml_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse `<tool_call><function=...>...</function></tool_call>` or JSON-in-`<tool_call>` blocks."""
    calls: list[dict[str, Any]] = []
    for block in _TOOL_CALL_RE.findall(text or ""):
        fm = _FUNC_RE.search(block)
        if fm:
            fname = fm.group(1)
            args = {pm.group(1): _coerce_scalar(pm.group(2)) for pm in _PARAM_RE.finditer(fm.group(2))}
            calls.append({"name": fname, "arguments": args})
            continue
        try:
            obj = json.loads(block)
            if isinstance(obj, dict) and "name" in obj:
                calls.append({"name": obj["name"], "arguments": obj.get("arguments") or {}})
        except json.JSONDecodeError:
            continue
    return calls


def execute_tool(name: str, arguments: dict[str, Any] | str) -> dict:
    if name not in TOOLS:
        return {"error": f"unknown tool {name!r}"}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            return {"error": f"invalid JSON arguments for {name}: {exc}"}
    if not isinstance(arguments, dict):
        return {"error": f"arguments for {name} must be an object"}
    try:
        return TOOLS[name](**arguments)
    except TypeError as exc:
        return {"error": f"invalid arguments for {name}: {exc}"}
