# Quasar Contracts (`Qwen/Qwen3.5-2B`)

Fixed schemas shared by `quasar/tools/`, `quasar/rag/`, `quasar/sft/`, `quasar/eval/`, `quasar/backend/`, and `frontend/`.

---

## 1. Retrieval Interface (`quasar/rag/retriever.py`)

```python
retrieve(query: str, k: int = 5) -> list[dict]
```

Each returned chunk dict contains:
```json
{
  "chunk_id": "wikipedia-3db2991a3bd1f2ca#0",
  "doc_id": "wikipedia-3db2991a3bd1f2ca",
  "source": "wikipedia",
  "title": "Orion Nebula",
  "url": "https://en.wikipedia.org/wiki/Orion_Nebula",
  "license": "CC BY-SA 4.0",
  "attribution": "Wikipedia contributors...",
  "reading_level": "intermediate",
  "topic_bucket": "stars",
  "text": "...",
  "score": 0.8124
}
```

---

## 2. Deterministic Astronomy Tools (`quasar/tools/`)

All tools return JSON-serializable `dict` objects and never raise on bad user inputs (return `{"error": "..."}` or `{"found": false, ...}`).

### 2.1 `sky_now`
Compute visible planets, Moon phase, twilight status, brightest visible stars, and bright Messier/NGC targets for an observer.

**Input:**
```json
{
  "lat": 18.5204,
  "lon": 73.8567,
  "datetime": "2026-12-09T20:00:00+05:30"
}
```
- `datetime` is optional (ISO-8601 string; defaults to current UTC time).

**Output:**
```json
{
  "datetime_utc": "2026-12-09T14:30:00Z",
  "observer": {"lat": 18.5204, "lon": 73.8567},
  "sun": {"alt_deg": -24.1, "az_deg": 251.3, "is_daylight": false, "twilight_phase": "astronomical_night"},
  "moon": {"phase_name": "New Moon", "illumination_pct": 1.2, "alt_deg": -10.5, "az_deg": 244.0, "visible": false},
  "planets": [
    {"name": "Jupiter", "alt_deg": 42.3, "az_deg": 112.1, "direction": "ESE", "visible": true}
  ],
  "bright_stars": [
    {"name": "Sirius", "bayer": "Alp", "con": "CMa", "mag": -1.44, "alt_deg": 28.4, "az_deg": 124.0, "direction": "SE"}
  ],
  "deep_sky_highlights": [
    {"name": "NGC1976", "messier": "M42", "common_names": "Great Orion Nebula", "type": "HII", "mag": 4.0, "alt_deg": 35.1, "az_deg": 108.4, "direction": "ESE"}
  ]
}
```

### 2.2 `scope_calc`
Compute optical and astrophotography metrics from telescope / eyepiece / camera parameters.

**Input:**
```json
{
  "aperture_mm": 200,
  "focal_length_mm": 1200,
  "eyepiece_mm": 25,
  "eyepiece_afov_deg": 52.0,
  "barlow": 1.0,
  "sensor_focal_mm": 50.0,
  "crop_factor": 1.5
}
```
- Required: `aperture_mm > 0`, `focal_length_mm > 0`.
- Optional: `eyepiece_mm` (for visual metrics), `eyepiece_afov_deg` (default `52.0`), `barlow` (default `1.0`), `sensor_focal_mm` (defaults to `focal_length_mm * barlow` for 500-rule if omitted), `crop_factor` (default `1.0`).

**Output:**
```json
{
  "aperture_mm": 200.0,
  "focal_length_mm": 1200.0,
  "focal_ratio": 6.0,
  "dawes_limit_arcsec": 0.58,
  "light_gathering_vs_eye": 816.3,
  "limiting_magnitude": 13.28,
  "min_useful_magnification": 28.6,
  "max_useful_magnification": 400.0,
  "magnification": 48.0,
  "true_fov_deg": 1.08,
  "exit_pupil_mm": 4.17,
  "rule_500_max_exposure_s": 6.67
}
```
Formulas:
- `dawes_limit_arcsec = 116 / aperture_mm`
- `light_gathering_vs_eye = (aperture_mm / 7.0) ** 2` (7 mm dark-adapted pupil)
- `limiting_magnitude = 6.0 + 5 * log10(aperture_mm / 7.0)`
- `max_useful_magnification = 2.0 * aperture_mm`, `min_useful_magnification = aperture_mm / 7.0`
- `magnification = (focal_length_mm * barlow) / eyepiece_mm`
- `true_fov_deg = eyepiece_afov_deg / magnification`
- `exit_pupil_mm = aperture_mm / magnification`
- `rule_500_max_exposure_s = 500.0 / (effective_focal_mm * crop_factor)`

### 2.3 `catalog`
Look up a planet, bright star (`bright_stars.csv`), or deep-sky object (`deep_sky.csv`).

**Input:**
```json
{"name": "M42"}
```
**Output:**
```json
{
  "found": true,
  "query": "M42",
  "kind": "deep_sky",
  "canonical_name": "NGC1976",
  "messier": "M42",
  "common_names": "Great Orion Nebula, Orion Nebula",
  "object_type": "HII",
  "constellation": "Ori",
  "ra_hms": "05:35:16.48",
  "dec_dms": "-05:23:22.8",
  "ra_deg": 83.8187,
  "dec_deg": -5.3897,
  "magnitude": 4.0,
  "mag_band": "V",
  "maj_axis_arcmin": 90.0,
  "min_axis_arcmin": 60.0,
  "distance_pc": null,
  "notes": null,
  "matches": []
}
```
- `M101` resolves to `NGC5457` (prefers non-`Dup` canonical entry over OpenNGC's `M102` duplicate row).
- `M102` returns `found: true, kind: "ambiguous"` explaining the OpenNGC `Dup` cross-reference to `M101` (Pinwheel Galaxy) / historical NGC 5866 ambiguity.

### 2.4 `identify`
Point & Ask: identify the closest bright planets, Moon, bright stars, and Messier objects near a sky pointing `(alt_deg, az_deg)` (also accepts `alt`, `az`).

**Input:**
```json
{
  "alt_deg": 35.0,
  "az_deg": 120.0,
  "lat": 18.5204,
  "lon": 73.8567,
  "datetime": "2026-12-09T20:00:00+05:30",
  "radius_deg": 15.0,
  "limit": 5
}
```
**Output:**
```json
{
  "pointing": {"alt_deg": 35.0, "az_deg": 120.0, "direction": "ESE", "lat": 18.5204, "lon": 73.8567, "datetime_utc": "2026-12-09T14:30:00Z"},
  "best_match": {
    "name": "Sirius",
    "kind": "star",
    "angular_separation_deg": 3.42,
    "alt_deg": 32.1,
    "az_deg": 122.4,
    "magnitude": -1.44,
    "constellation": "CMa"
  },
  "matches": []
}
```

---

## 3. Qwen3.5 Tool-Call Format (Training + `llama-server --jinja --reasoning off`)

Used consistently across `sft_v1`, `eval/`, and `backend/`:
```xml
<tool_call>
<function=catalog>
<parameter=name>
M42
</parameter>
</function>
</tool_call>
```
And OpenAI-compatible JSON tool schemas are supplied to `llama-server` so `--jinja --reasoning off` parses both formats cleanly.

---

## 4. Backend HTTP / SSE API (`quasar/backend/`)

- `GET /api/health` → `{"status": "ok", "model": "...", "rag_chunks": 120000, "llm_reachable": true}`
- `POST /api/chat`
  - Request:
    ```json
    {
      "messages": [{"role": "user", "content": "What is the Orion Nebula?"}],
      "location": {"lat": 18.52, "lon": 73.85},
      "use_rag": true,
      "use_tools": true
    }
    ```
  - SSE events (`text/event-stream`):
    - `event: status` → `{"stage": "retrieving" | "tool_call" | "generating", "detail": "..."}`
    - `event: tool_result` → `{"tool": "catalog", "args": {...}, "result": {...}}`
    - `event: sources` → `{"sources": [...]}`
    - `event: token` → `{"text": "..."}`
    - `event: done` → `{"answer": "...", "sources": [...], "tool_calls": [...], "claims": [{"text": "...", "grounded": true, "badge": "verified" | "caution"}]}`
    - `event: error` → `{"message": "..."}`
- `POST /api/identify`
  - Request: `{"alt_deg": 35.0, "az_deg": 120.0, "lat": 18.52, "lon": 73.85, "datetime": null, "explain": true}`
  - Response: `{"identification": {...}, "explanation": "...", "sources": [...]}`
