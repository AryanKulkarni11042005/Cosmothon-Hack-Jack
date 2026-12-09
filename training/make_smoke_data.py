"""Build the SMOKE SFT set (CONTRACTS.md §8): ~50 conversations in the exact sft_v1 format.

Smoke data exercises the training code paths; it is never used for a real run or mixed into sft_v1.
Every input is real, nothing is invented:
  grounded_qa / idk / multi_turn  passages from release v1 corpus_clean.jsonl (beginner Wikipedia/NASA docs);
                                  answers are extracted from the passage text, not written by a model
  general_chat                    smol-smoltalk rows from release v1 (first user/assistant turn)
  catalog                         real rows of deep_sky.csv (OpenNGC) and bright_stars.csv (HYG)
  scope_calc                      CONTRACTS.md §5 formulas
  sky_now / identify              computed with Skyfield + de421 by a small prototype here (NOT the tools_v1
                                  implementation, which the tools team builds)
Every system message carries "Current local time: ..." (random dates across 2026, real time zones incl. DST) and,
for about half the records, "User location: ...". Sky questions without a known location ask for it (CONTRACTS v1.1).

Run from astro-data/ with its environment (needs pandas, skyfield, transformers for the render check):
  uv run python ../training/make_smoke_data.py
Writes astro-data/data/sft/smoke/sft_smoke.jsonl and sft_smoke.report.json.
"""
from __future__ import annotations

import csv
import json
import math
import random
import re
import sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "astro-data" / "data"
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(REPO / "astro-data"))
from sft_checks import Decontaminator, load_tools_v1, normalize, system_message, validate_record  # noqa: E402
from src.common.ngrams import normalize as astro_normalize  # noqa: E402

SEED = 42
OUT = DATA / "sft" / "smoke" / "sft_smoke.jsonl"
GEN = "smoke: template-built from release v1 data; not teacher output"
GEN_TOOL = GEN + "; sky_now/identify outputs computed by a skyfield prototype, not the tools_v1 implementation"
PASSAGE_CHARS = 600  # ~150 tokens per passage so k=3 grounded examples fit a 2048-token smoke run
rng = random.Random(SEED)

assert normalize("Hello, World! 13-grams") == astro_normalize("Hello, World! 13-grams"), "normalize drifted"


# ----------------------------------------------------------------------------- helpers
def passage(text: str, limit: int = PASSAGE_CHARS) -> str:
    t = re.sub(r"\s+", " ", re.sub(r"^=+.*?=+\s*$", " ", text, flags=re.M)).strip()
    if len(t) <= limit:
        return t
    cut = t[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[: end + 1] if end > limit // 2 else cut.rsplit(" ", 1)[0]


def sentences(text: str, n: int) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n]).strip()


# Real coordinates and IANA time zones (offsets come out right for each date, daylight saving included)
PLACES = [("Pune", 18.52, 73.86, "Asia/Kolkata"), ("London", 51.51, -0.13, "Europe/London"),
          ("New York", 40.71, -74.01, "America/New_York"), ("Sydney", -33.87, 151.21, "Australia/Sydney"),
          ("Bengaluru", 12.97, 77.59, "Asia/Kolkata"), ("Nairobi", -1.29, 36.82, "Africa/Nairobi"),
          ("Sao Paulo", -23.55, -46.63, "America/Sao_Paulo"), ("Tokyo", 35.68, 139.69, "Asia/Tokyo")]


def iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def random_local(tz: str, hour_lo: int, hour_hi: int) -> datetime:
    day = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
    return datetime(day.year, day.month, day.day, rng.randint(hour_lo, hour_hi), rng.choice([0, 15, 30, 45]),
                    tzinfo=ZoneInfo(tz))


def sys_msg(passages=None, now=None, place=None, with_location=None) -> dict:
    """System message per CONTRACTS v1.1 §3. Non-sky records: random place/time, location line half the time."""
    place = place or rng.choice(PLACES)
    now = now or random_local(place[3], 7, 23)
    if with_location is None:
        with_location = rng.random() < 0.5
    return system_message(iso(now), (place[0], place[1], place[2]) if with_location else None, passages)


def call(tool_name: str, **args) -> dict:
    return {"type": "function", "function": {"name": tool_name, "arguments": args}}


def tool_msg(name: str, out: dict) -> dict:
    return {"role": "tool", "name": name, "content": json.dumps(out, separators=(",", ":"))}


# ----------------------------------------------------------------------------- corpus passages
def load_docs():
    keep = {"planets_moons", "stars", "galaxies", "observing_sky", "telescopes_equipment", "astrophotography",
            "sun", "exoplanets", "missions_spacecraft", "cosmology"}
    docs = []
    with open(DATA / "processed" / "corpus_clean.jsonl", encoding="utf-8") as f:
        for line in f:
            if '"reading_level": "beginner"' not in line:
                continue
            r = json.loads(line)
            if r["source"] in ("wikipedia", "nasa") and r.get("title") and r["topic_bucket"] in keep \
                    and r["n_tokens"] >= 150 and not r["title"].lower().startswith("list of"):
                title = r["title"].replace("NASA Science | ", "").strip()
                docs.append({"id": r["id"], "source": r["source"], "title": title, "bucket": r["topic_bucket"],
                             "text": passage(r["text"])})
    rng.shuffle(docs)
    return docs


QUESTIONS = ["What is {t}?", "Can you explain {t} in simple terms?", "Tell me about {t}.", "What should I know about {t}?"]


def grounded(docs, i, k=3):
    d, others = docs[i], [x for j, x in enumerate(docs) if j != i]
    distract = rng.sample(others, k - 1)
    ps = [(d["source"], d["title"], d["text"])] + [(x["source"], x["title"], x["text"]) for x in distract]
    order = list(range(k)); rng.shuffle(order)
    ps = [ps[o] for o in order]
    n = order.index(0) + 1  # citation number of the answer passage
    ans = sentences(d["text"], 2)
    return d, distract, ps, n, ans


# ----------------------------------------------------------------------------- sky prototype (skyfield)
class Sky:
    PLANETS = {"Mercury": "mercury", "Venus": "venus", "Mars": "mars", "Jupiter": "jupiter barycenter",
               "Saturn": "saturn barycenter", "Uranus": "uranus barycenter", "Neptune": "neptune barycenter"}
    DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

    def __init__(self):
        from skyfield.api import Loader
        load = Loader(str(DATA / "raw" / "skyfield"))
        self.eph = load("de421.bsp")
        self.ts = load.timescale(builtin=True)
        with open(DATA / "processed" / "bright_stars.csv", encoding="utf-8") as f:
            self.stars = [r for r in csv.DictReader(f) if r["name"] and float(r["mag"]) <= 1.5]

    def _dir(self, az):
        return self.DIRS[int((az + 11.25) // 22.5) % 16]

    def _altaz(self, loc, t, body):
        alt, az, _ = loc.at(t).observe(body).apparent().altaz()
        return float(round(float(alt.degrees), 1)), float(round(float(az.degrees), 1))

    def _setup(self, lat, lon, dt_local: datetime):
        from skyfield.api import wgs84
        t = self.ts.from_datetime(dt_local.astimezone(timezone.utc))
        return t, self.eph["earth"] + wgs84.latlon(lat, lon)

    def _planet_mag(self, loc, t, key):
        from skyfield.magnitudelib import planetary_magnitude
        try:
            return round(float(planetary_magnitude(loc.at(t).observe(self.eph[key]))), 1)
        except ValueError:  # skyfield has no magnitude model for this geometry; report it as unknown
            return None

    def sky_now(self, lat, lon, dt_local):
        from skyfield import almanac
        from skyfield.api import Star
        t, loc = self._setup(lat, lon, dt_local)
        sun_alt, _ = self._altaz(loc, t, self.eph["sun"])
        dark = sun_alt < -12
        m_alt, m_az = self._altaz(loc, t, self.eph["moon"])
        phase = almanac.moon_phase(self.eph, t).degrees
        names = ["new moon", "waxing crescent", "first quarter", "waxing gibbous", "full moon", "waning gibbous",
                 "last quarter", "waning crescent"]
        illum = self.eph["earth"].at(t).observe(self.eph["moon"]).apparent().fraction_illuminated(self.eph["sun"])
        planets = []
        for name, key in self.PLANETS.items():
            alt, az = self._altaz(loc, t, self.eph[key])
            if alt <= 0:
                continue
            mag = self._planet_mag(loc, t, key)
            vis = alt > 5 and (mag is not None and mag <= 4.5) and (dark or (sun_alt < -6 and mag < 0))  # easy naked-eye only
            planets.append({"name": name, "alt_deg": alt, "az_deg": az, "direction": self._dir(az), "mag": mag,
                            "visible": bool(vis)})
        stars = []
        for s in self.stars:
            alt, az = self._altaz(loc, t, Star(ra_hours=float(s["ra_hours"]), dec_degrees=float(s["dec_deg"])))
            if alt > 10:
                stars.append({"name": s["name"], "alt_deg": alt, "az_deg": az, "mag": round(float(s["mag"]), 2)})
        stars.sort(key=lambda x: x["mag"])
        return {"datetime": dt_local.isoformat(), "location": {"lat": lat, "lon": lon},
                "sun": {"alt_deg": sun_alt, "is_up": sun_alt > 0}, "is_dark": dark,
                "moon": {"phase_name": names[int(((phase + 22.5) % 360) // 45)],
                         "illumination_pct": round(float(illum) * 100), "alt_deg": m_alt, "az_deg": m_az,
                         "is_up": m_alt > 0},
                "planets": planets, "bright_stars": stars[:5]}

    def altaz_radec(self, ra_deg, dec_deg, lat, lon, dt_local):
        from skyfield.api import Star
        t, loc = self._setup(lat, lon, dt_local)
        return self._altaz(loc, t, Star(ra_hours=ra_deg / 15, dec_degrees=dec_deg))

    def identify(self, alt_deg, az_deg, lat, lon, dt_local):
        from skyfield.api import Star
        t, loc = self._setup(lat, lon, dt_local)
        cands = [("Moon", "moon", self.eph["moon"], -12.0)]
        cands += [(n, "planet", self.eph[k], self._planet_mag(loc, t, k)) for n, k in self.PLANETS.items()]
        cands += [(s["name"], "star", Star(ra_hours=float(s["ra_hours"]), dec_degrees=float(s["dec_deg"])),
                   float(s["mag"])) for s in self.stars]
        out = []
        for name, typ, body, mag in cands:
            a, z = self._altaz(loc, t, body)
            if a <= 0:
                continue
            sep = math.degrees(math.acos(max(-1.0, min(1.0,
                  math.sin(math.radians(a)) * math.sin(math.radians(alt_deg)) +
                  math.cos(math.radians(a)) * math.cos(math.radians(alt_deg)) * math.cos(math.radians(z - az_deg))))))
            if sep <= 10:
                out.append({"name": name, "type": typ, "alt_deg": a, "az_deg": z, "separation_deg": round(sep, 1),
                            "mag": None if mag is None else round(mag, 1)})
        out.sort(key=lambda x: x["separation_deg"])
        return {"datetime": dt_local.isoformat(), "matches": out[:5]}


def height_words(alt):
    return "low" if alt < 25 else "about halfway up" if alt < 55 else "high"


DIR_WORDS = {"N": "north", "NNE": "north-northeast", "NE": "northeast", "ENE": "east-northeast", "E": "east",
             "ESE": "east-southeast", "SE": "southeast", "SSE": "south-southeast", "S": "south",
             "SSW": "south-southwest", "SW": "southwest", "WSW": "west-southwest", "W": "west",
             "WNW": "west-northwest", "NW": "northwest", "NNW": "north-northwest"}


def dir_words(d):
    return DIR_WORDS[d]


def sky_answer(out, place, when="at that time"):
    vis = [p for p in out["planets"] if p["visible"]]
    lines = [f"- **{p['name']}**: {height_words(p['alt_deg'])} in the {dir_words(p['direction'])} "
             f"(about {round(p['alt_deg'])}° above the horizon)." for p in vis]
    if not out["is_dark"]:
        head = f"The sky in {place} isn't fully dark {when} (the Sun is only {abs(out['sun']['alt_deg']):.0f}° below the horizon)"
        head += ", but these planets should be visible:" if vis else ", and no planets will be easy to see."
    else:
        head = f"Here's what you can see in {place} {when}:" if vis else f"No bright planets are up in {place} {when}."
    moon = out["moon"]
    tail = (f"The Moon is up ({moon['phase_name']}, {moon['illumination_pct']}% lit)." if moon["is_up"]
            else f"The Moon is below the horizon, so it won't brighten the sky.")
    return "\n".join([head, *lines, "", tail]) if lines else head + " " + tail


# ----------------------------------------------------------------------------- scope_calc / catalog
def scope_calc(aperture_mm, focal_length_mm, eyepiece_mm=None, crop_factor=1.0):
    mag = focal_length_mm / eyepiece_mm if eyepiece_mm else None
    return {"magnification": round(mag, 1) if mag else None,
            "true_fov_deg": round(50 / mag, 2) if mag else None,
            "exit_pupil_mm": round(aperture_mm / mag, 2) if mag else None,
            "focal_ratio": round(focal_length_mm / aperture_mm, 1),
            "max_useful_magnification": round(2 * aperture_mm),
            "limiting_magnitude": round(7.7 + 5 * math.log10(aperture_mm / 10), 1),
            "dawes_limit_arcsec": round(116 / aperture_mm, 2),
            "rule_500_exposure_s": round(500 / (focal_length_mm * crop_factor), 2)}


def hms_to_deg(s, hours):
    sign = -1 if s.strip().startswith("-") else 1
    a, b, c = (abs(float(x)) for x in s.strip().lstrip("+-").split(":"))
    return round(sign * (a + b / 60 + c / 3600) * (15 if hours else 1), 4)


def catalog_lookup(name):
    q = name.replace(" ", "").upper()
    with open(DATA / "processed" / "deep_sky.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if q in (r["name"].upper(), r["messier"].upper()):
                return {"found": True, "name": r["name"], "messier": r["messier"] or None,
                        "common_names": [c for c in r["common_names"].split(",") if c],
                        "type": r["type"], "constellation": r["constellation"],
                        "ra_deg": hms_to_deg(r["ra_hms"], True), "dec_deg": hms_to_deg(r["dec_dms"], False),
                        "mag": float(r["mag"]) if r["mag"] else None, "mag_band": r["mag_band"] or None,
                        "size_arcmin": [float(r["maj_axis_arcmin"] or 0), float(r["min_axis_arcmin"] or 0)],
                        "source": "OpenNGC"}
    with open(DATA / "processed" / "bright_stars.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["name"] and r["name"].replace(" ", "").upper() == q:
                return {"found": True, "name": r["name"], "type": "star", "constellation": r["con"],
                        "ra_deg": round(float(r["ra_deg"]), 4), "dec_deg": round(float(r["dec_deg"]), 4),
                        "mag": float(r["mag"]), "spectral_type": r["spect"],
                        "distance_ly": round(float(r["dist_pc"]) * 3.2616) if r["dist_pc"] else None,
                        "source": "HYG"}
    return {"found": False, "name": name}


# ----------------------------------------------------------------------------- build
def main():
    tools = load_tools_v1(str(REPO / "contracts" / "tools_v1.json"))
    decon = Decontaminator(str(DATA / "eval_locked" / "eval_fingerprints.json"))
    docs = load_docs()
    sky = Sky()
    recs = []

    def add(typ, messages, source=None, note=""):
        recs.append({"id": f"smoke-{len(recs) + 1:04d}", "type": typ, "messages": messages, "source": source,
                     "meta": {"generator": GEN_TOOL if typ == "tool_call" else GEN, "smoke": True,
                              "decontam_pass": None, "note": note}})

    # grounded Q&A (16) + multi-turn (2) + idk (5)
    used = 0
    for i in range(16):
        d, distract, ps, n, ans = grounded(docs, used); used += 1
        add("grounded_qa", [sys_msg(ps), {"role": "user", "content": rng.choice(QUESTIONS).format(t=d["title"])},
                            {"role": "assistant", "content": f"{ans} [{n}]"}],
            {"doc_ids": [d["id"]] + [x["id"] for x in distract], "chunk_ids": None})
    for i in range(2):
        d, distract, ps, n, ans = grounded(docs, used); used += 1
        add("multi_turn", [sys_msg(ps), {"role": "user", "content": QUESTIONS[0].format(t=d["title"])},
                           {"role": "assistant", "content": f"{ans} [{n}]"},
                           {"role": "user", "content": "Can you say that in one sentence?"},
                           {"role": "assistant", "content": f"{sentences(d['text'], 1)} [{n}]"}],
            {"doc_ids": [d["id"]] + [x["id"] for x in distract], "chunk_ids": None})
    n_idk = 0
    while n_idk < 5:
        target = docs[used]; used += 1
        ctx = rng.sample(docs[used:used + 200], 3)
        if any(target["title"].lower() in c["text"].lower() for c in ctx):
            continue
        add("idk", [sys_msg([(c["source"], c["title"], c["text"]) for c in ctx]),
                    {"role": "user", "content": QUESTIONS[0].format(t=target["title"])},
                    {"role": "assistant", "content": f"I'm not sure. The passages I have don't cover {target['title']}, "
                                                     "so I can't answer that reliably."}],
            {"doc_ids": [c["id"] for c in ctx], "chunk_ids": None}, note=f"question about {target['id']}, not in context")
        n_idk += 1

    # general chat (10): shortest-answer smol-smoltalk rows among a seeded sample
    with open(DATA / "processed" / "general_chat.jsonl", encoding="utf-8") as f:
        chats = [json.loads(line) for line in f]
    rng.shuffle(chats)
    picked = 0
    for c in chats:
        u = next((m["content"] for m in c["messages"] if m["role"] == "user"), None)
        a = next((m["content"] for m in c["messages"] if m["role"] == "assistant"), None)
        if u and a and len(u) + len(a) < 1800:
            add("general_chat", [sys_msg(), {"role": "user", "content": u}, {"role": "assistant", "content": a}],
                note=f"smol-smoltalk {c['id']}")
            picked += 1
        if picked == 10:
            break

    # scope_calc (6)
    for ap, fl, ep, crop, q, kind in [
        (100, 760, 15.2, None, "I have a 100 mm telescope with a 760 mm focal length and a 15.2 mm eyepiece. What magnification do I get?", "mag"),
        (130, 650, 25, None, "My scope is 130 mm aperture, 650 mm focal length. With a 25 mm eyepiece, how wide is the view?", "fov"),
        (200, 1200, 10, None, "200 mm Dobsonian, 1200 mm focal length, 10 mm eyepiece: is that too much magnification?", "max"),
        (80, 400, None, None, "What's the faintest star I could see with an 80 mm refractor (400 mm focal length)?", "lim"),
        (90, 50, None, 1.5, "I want to photograph the Milky Way with a 50 mm lens on a crop-sensor camera (crop 1.5). How long can I expose before stars trail?", "500"),
        (150, 750, 6, None, "With a 150 mm f/5 reflector and a 6 mm eyepiece, what's the exit pupil?", "exit")]:
        args = {"aperture_mm": ap, "focal_length_mm": fl}
        if ep: args["eyepiece_mm"] = ep
        if crop: args["crop_factor"] = crop
        o = scope_calc(ap, fl, ep, crop or 1.0)
        ans = {"mag": f"That gives you {o['magnification']}x magnification (760 ÷ 15.2), with a true field of view of about {o['true_fov_deg']}°, roughly two full Moons wide.".replace("760 ÷ 15.2", f"{fl} ÷ {ep}"),
               "fov": f"You'd get {o['magnification']}x and a true field of view of about {o['true_fov_deg']}°. That's wide enough to fit the whole Pleiades cluster.",
               "max": f"That's {o['magnification']}x. Your scope's maximum useful magnification is about {o['max_useful_magnification']}x, so you're within the limit, but on most nights the air is steady enough only for around 150–250x.",
               "lim": f"Under a dark sky, an 80 mm scope reaches stars of about magnitude {o['limiting_magnitude']}, which is roughly 250 times fainter than the faintest stars you can see with your eyes.",
               "500": f"Using the 500 rule, about {o['rule_500_exposure_s']} seconds (500 ÷ (50 × 1.5)). Go a little shorter if you want perfectly sharp stars.",
               "exit": f"The exit pupil is {o['exit_pupil_mm']} mm at {o['magnification']}x. Under about 1 mm the view gets dim and blurry, so this is fine for planets and the Moon."}[kind]
        add("tool_call", [sys_msg(), {"role": "user", "content": q},
                          {"role": "assistant", "content": "", "tool_calls": [call("scope_calc", **args)]},
                          tool_msg("scope_calc", o), {"role": "assistant", "content": ans}])

    # catalog (5): real rows
    for name, q in [("M31", "Tell me about M31."), ("M42", "What kind of object is M42?"),
                    ("M45", "Where is M45 in the sky?"), ("M13", "How bright is M13?"),
                    ("Betelgeuse", "How far away is Betelgeuse?")]:
        o = catalog_lookup(name)
        if not o["found"]:
            raise RuntimeError(f"catalog smoke object {name} not found in release v1 catalogs")
        if o["type"] == "star":
            ans = f"Betelgeuse is a red supergiant star in Orion (spectral type {o['spectral_type']}), about {o['distance_ly']:,} light-years away. It shines at magnitude {o['mag']}, one of the brightest stars in the sky."
        else:
            nm = o["common_names"][0] if o["common_names"] else o["name"]
            ans = (f"{name} is {nm}, in the constellation {o['constellation']}. It has magnitude {o['mag']}"
                   + (", so you can see it without a telescope from a dark site." if o["mag"] and o["mag"] < 6 else ", so you'll want binoculars or a telescope."))
        add("tool_call", [sys_msg(), {"role": "user", "content": q},
                          {"role": "assistant", "content": "", "tool_calls": [call("catalog", name=name)]},
                          tool_msg("catalog", o), {"role": "assistant", "content": ans}])

    # ---- sky questions (CONTRACTS v1.1): dates across all of 2026, evening/night times, the location from the
    # system line, named by the user, or asked for when unknown. Positions are computed for that exact time.
    def tonight(place, hour):
        """Random 2026 date; 'now' earlier that evening; the requested time is hour:00 the same day."""
        tz, day = ZoneInfo(place[3]), date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        now = datetime(day.year, day.month, day.day, rng.randint(16, hour - 1), rng.choice([0, 10, 25, 40, 55]), tzinfo=tz)
        return now, datetime(day.year, day.month, day.day, hour, 0, tzinfo=tz)

    def night_now(place):
        tz, day = ZoneInfo(place[3]), date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        return datetime(day.year, day.month, day.day, rng.choice([20, 21, 22, 23, 0, 1, 2]), rng.choice([0, 15, 30, 45]), tzinfo=tz)

    def hour_words(h):
        return f"{h - 12} pm" if h > 12 else ("midnight" if h == 0 else f"{h} am")

    sky_places = rng.sample(PLACES, len(PLACES))
    # sky_now (5): 2 with the location line, 2 where the user names a major city, 1 "right now" with the line
    for i, place in enumerate(sky_places[:5]):
        if i < 4:
            hour = rng.choice([19, 20, 21, 22, 23])
            now, when = tonight(place, hour)
            with_line = i < 2
            q = (f"What planets can I see tonight at {hour_words(hour)}?" if with_line
                 else f"I'm in {place[0]}. What planets can I see tonight at {hour_words(hour)}?")
            args, phrase = dict(lat=place[1], lon=place[2], datetime=iso(when)), f"at {hour_words(hour)} tonight"
        else:
            now = when = night_now(place)
            with_line, q = True, "What's up in the sky right now?"
            args, phrase = dict(lat=place[1], lon=place[2]), "right now"
        o = sky.sky_now(place[1], place[2], when)
        add("tool_call", [sys_msg(now=now, place=place, with_location=with_line), {"role": "user", "content": q},
                          {"role": "assistant", "content": "", "tool_calls": [call("sky_now", **args)]},
                          tool_msg("sky_now", o), {"role": "assistant", "content": sky_answer(o, place[0], phrase)}],
            note="location from the system line" if with_line else "location named by the user (major city)")

    # no location known (2): ask for it, then call; one reply gives coordinates, one a city
    for j, place in enumerate(sky_places[5:7]):
        now = night_now(place)
        reply = (f"I'm at {abs(place[1])}° {'N' if place[1] >= 0 else 'S'}, {abs(place[2])}° {'E' if place[2] >= 0 else 'W'}."
                 if j == 0 else f"{place[0]}.")
        o = sky.sky_now(place[1], place[2], now)
        add("multi_turn", [sys_msg(now=now, place=place, with_location=False),
                           {"role": "user", "content": "Which planets can I see right now?"},
                           {"role": "assistant", "content": "I need your location to work that out. Which city are you in, "
                                                            "or what are your latitude and longitude?"},
                           {"role": "user", "content": reply},
                           {"role": "assistant", "content": "", "tool_calls": [call("sky_now", lat=place[1], lon=place[2])]},
                           tool_msg("sky_now", o),
                           # coordinates only -> don't name a city the user never mentioned
                           {"role": "assistant", "content": sky_answer(o, "your area" if j == 0 else place[0], "right now")}],
            note="no location known: ask for it, don't guess")

    # identify (2): location line present; point near the brightest planet above 10 degrees at that moment
    for place in sky_places[:2]:
        for _ in range(200):
            now = night_now(place)
            s = sky.sky_now(place[1], place[2], now)
            tgt = min((p for p in s["planets"] if p["alt_deg"] > 10 and p["mag"] is not None and p["mag"] < 2),
                      key=lambda p: p["mag"], default=None)
            if tgt:
                break
        else:
            raise RuntimeError(f"no bright planet above 10 degrees found for {place[0]} in 200 tries")
        alt, az = round(tgt["alt_deg"] + 1.5, 1), round((tgt["az_deg"] - 2.0) % 360, 1)
        o = sky.identify(alt, az, place[1], place[2], now)
        best = o["matches"][0]
        add("tool_call", [sys_msg(now=now, place=place, with_location=True),
                          {"role": "user", "content": f"What's that bright dot I'm pointing at? My phone says altitude {alt}°, azimuth {az}°."},
                          {"role": "assistant", "content": "", "tool_calls": [call("identify", alt_deg=alt, az_deg=az, lat=place[1], lon=place[2])]},
                          tool_msg("identify", o),
                          {"role": "assistant", "content": f"That's most likely **{best['name']}**, just {best['separation_deg']}° from where you're pointing. It's {height_words(best['alt_deg'])} in the {dir_words(sky._dir(best['az_deg']))}."}])

    # two calls in one turn (1): catalog + sky_now; location line present; a 2026 date when M42 is up at 10 pm
    place = PLACES[0]
    o1 = catalog_lookup("M42")
    for _ in range(400):
        now, when = tonight(place, 22)
        m42_alt, m42_az = sky.altaz_radec(o1["ra_deg"], o1["dec_deg"], place[1], place[2], when)
        if m42_alt > 15:
            break
    else:
        raise RuntimeError("M42 never above 15 degrees at 10 pm in 400 sampled dates")
    o2 = sky.sky_now(place[1], place[2], when)
    add("tool_call", [sys_msg(now=now, place=place, with_location=True),
                      {"role": "user", "content": "Is the Orion Nebula up tonight at 10 pm, and what is it?"},
                      {"role": "assistant", "content": "", "tool_calls": [call("catalog", name="M42"),
                                                                           call("sky_now", lat=place[1], lon=place[2], datetime=iso(when))]},
                      tool_msg("catalog", o1), tool_msg("sky_now", o2),
                      {"role": "assistant", "content": f"The Orion Nebula (M42) is a cloud of gas and dust where stars are forming, in the constellation Orion, at magnitude {o1['mag']}. At 10 pm tonight the sky is {'dark' if o2['is_dark'] else 'not fully dark'} and M42 is {height_words(m42_alt)} in the {dir_words(sky._dir(m42_az))} (about {round(m42_alt)}° up). Look just below Orion's Belt for a small fuzzy patch."}],
        note="two tool calls in one turn (CONTRACTS Q5)")

    # checks: contract, decontamination, render
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    report = {"n": len(recs), "by_type": {}, "decontam_hits": {}, "violations": {}, "tokens": {}}
    for r in recs:
        h = decon.record_hits(r)
        r["meta"]["decontam_pass"] = h == 0
        if h:
            report["decontam_hits"][r["id"]] = h
        v = validate_record(r, smoke=True)
        if v:
            report["violations"][r["id"]] = v
        txt = tok.apply_chat_template(r["messages"], tools=tools, tokenize=False)
        report["tokens"][r["id"]] = len(tok(txt, add_special_tokens=False)["input_ids"])
        report["by_type"][r["type"]] = report["by_type"].get(r["type"], 0) + 1
    clean = [r for r in recs if r["meta"]["decontam_pass"] and r["id"] not in report["violations"]]
    t = sorted(report["tokens"].values())
    report["with_location_line"] = sum("\nUser location: " in r["messages"][0]["content"] for r in recs)
    report["months_covered"] = sorted({r["messages"][0]["content"].split("Current local time: ")[1][5:7] for r in recs})
    report.update(kept=len(clean), tokens_min=t[0], tokens_p50=t[len(t) // 2], tokens_max=t[-1],
                  over_1024=sum(x > 1024 for x in t), over_2048=sum(x > 2048 for x in t))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT.with_suffix(".report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "tokens"}, indent=2))
    print(f"wrote {len(clean)} records -> {OUT}")


if __name__ == "__main__":
    main()
