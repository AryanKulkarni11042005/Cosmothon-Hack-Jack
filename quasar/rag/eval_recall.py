"""Recall@5 benchmark on 50 hand-written beginner & amateur astronomy questions (isolated from v1_eval)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from ..config import RAG_DIR
from .retriever import Retriever

# 50 hand-written benchmark queries covering planets, stars, galaxies, cosmology, missions, telescopes, sky & astrophotography.
RECALL_QUESTIONS: list[dict] = [
    {"q": "Why does Mars appear red?", "terms": ["iron oxide", "rust", "mars", "dust"]},
    {"q": "What causes Jupiter's Great Red Spot?", "terms": ["storm", "anticyclone", "jupiter"]},
    {"q": "What are Saturn's rings mostly made of?", "terms": ["ice", "rock", "saturn", "ring"]},
    {"q": "Why does Venus have a runaway greenhouse effect?", "terms": ["carbon dioxide", "venus", "greenhouse"]},
    {"q": "What is the Kuiper Belt?", "terms": ["kuiper", "neptune", "icy", "pluto"]},
    {"q": "Why does the Moon show phases from Earth?", "terms": ["sunlight", "orbit", "phase", "moon"]},
    {"q": "What is a lunar eclipse vs a solar eclipse?", "terms": ["shadow", "eclipse", "moon", "earth"]},
    {"q": "What powers the Sun's energy in its core?", "terms": ["nuclear fusion", "hydrogen", "helium"]},
    {"q": "What are sunspots and why do they look dark?", "terms": ["magnetic", "sunspot", "cooler"]},
    {"q": "What causes an aurora like the Northern Lights?", "terms": ["solar wind", "magnetic field", "aurora"]},
    {"q": "What is a main sequence star?", "terms": ["hydrogen", "core", "hertzsprung", "main sequence"]},
    {"q": "How does a white dwarf form?", "terms": ["low-mass", "planetary nebula", "white dwarf", "red giant"]},
    {"q": "What is a supernova explosion?", "terms": ["supernova", "core collapse", "star"]},
    {"q": "What is a neutron star or pulsar?", "terms": ["neutron star", "pulsar", "rapidly rotating"]},
    {"q": "What is the event horizon of a black hole?", "terms": ["event horizon", "escape", "black hole", "light"]},
    {"q": "What type of galaxy is the Milky Way?", "terms": ["spiral", "milky way", "barred"]},
    {"q": "How far away is the Andromeda Galaxy and will it collide with the Milky Way?", "terms": ["andromeda", "m31", "milky way"]},
    {"q": "What is a quasar?", "terms": ["active galactic", "supermassive black hole", "quasar"]},
    {"q": "What is the Great Orion Nebula M42?", "terms": ["orion nebula", "m42", "star-forming", "star formation"]},
    {"q": "What is the Crab Nebula M1?", "terms": ["crab nebula", "supernova remnant", "1054", "pulsar"]},
    {"q": "What is redshift in cosmology?", "terms": ["redshift", "doppler", "wavelength", "expanding"]},
    {"q": "What is the Cosmic Microwave Background?", "terms": ["cosmic microwave background", "cmb", "big bang", "recombination"]},
    {"q": "What evidence points to dark matter in galaxies?", "terms": ["rotation curve", "dark matter", "gravity"]},
    {"q": "What is dark energy doing to the expansion of the universe?", "terms": ["accelerating", "dark energy", "expansion"]},
    {"q": "How does the transit method find exoplanets?", "terms": ["transit", "brightness", "dip", "exoplanet"]},
    {"q": "What is the habitable zone around a star?", "terms": ["liquid water", "habitable zone", "goldilocks"]},
    {"q": "What was the Kepler space telescope's main mission?", "terms": ["kepler", "exoplanet", "transit"]},
    {"q": "What makes Europa an astrobiology target?", "terms": ["europa", "subsurface ocean", "ice"]},
    {"q": "What did the Voyager 1 spacecraft achieve?", "terms": ["voyager", "interstellar", "outer planets"]},
    {"q": "What instruments does the James Webb Space Telescope use?", "terms": ["infrared", "jwst", "james webb", "mirror"]},
    {"q": "How does the Cassini mission study Saturn?", "terms": ["cassini", "saturn", "titan", "huygens"]},
    {"q": "What is the difference between a refractor and a reflector telescope?", "terms": ["lens", "mirror", "refractor", "reflector"]},
    {"q": "What is a Dobsonian telescope?", "terms": ["dobsonian", "altazimuth", "newtonian", "aperture"]},
    {"q": "Why does telescope aperture matter more than magnification?", "terms": ["light-gathering", "aperture", "resolution", "magnification"]},
    {"q": "What is chromatic aberration in refracting telescopes?", "terms": ["chromatic aberration", "color fringing", "lens", "wavelength"]},
    {"q": "What is an equatorial mount used for?", "terms": ["polar axis", "earth's rotation", "equatorial mount", "tracking"]},
    {"q": "What does the Bortle scale measure?", "terms": ["bortle", "light pollution", "sky darkness"]},
    {"q": "Why is Polaris always near due north?", "terms": ["north celestial pole", "polaris", "earth's axis"]},
    {"q": "What causes meteor showers like the Perseids?", "terms": ["comet", "debris", "perseids", "swift-tuttle"]},
    {"q": "What is astronomical seeing vs transparency?", "terms": ["atmospheric turbulence", "seeing", "twinkling"]},
    {"q": "What is planetary opposition?", "terms": ["opposition", "sun", "earth", "brightest"]},
    {"q": "How do you use an averted vision technique at the eyepiece?", "terms": ["averted vision", "rods", "faint"]},
    {"q": "What is the 500 rule in astrophotography?", "terms": ["star trails", "exposure", "focal length", "500"]},
    {"q": "Why do astrophotographers take dark frames and flat frames?", "terms": ["dark frames", "flat frames", "noise", "vignetting", "calibration"]},
    {"q": "What is image stacking in deep-sky astrophotography?", "terms": ["signal-to-noise", "stacking", "frames", "noise"]},
    {"q": "Why does a tracking star tracker help long-exposure photography?", "terms": ["tracking", "earth's rotation", "long exposure", "star trails"]},
    {"q": "What did Galileo discover with his telescope in 1610?", "terms": ["galileo", "jupiter", "moons", "venus"]},
    {"q": "What are Kepler's laws of planetary motion?", "terms": ["ellipse", "elliptical", "kepler", "period"]},
    {"q": "What is a Cepheid variable star used for?", "terms": ["distance", "period-luminosity", "cepheid"]},
    {"q": "What is a gravitational wave?", "terms": ["spacetime", "ligo", "gravitational wave", "merging"]},
]


def evaluate_recall(retriever: Retriever, k: int = 5) -> dict:
    hits = 0
    details = []
    for item in RECALL_QUESTIONS:
        res = retriever.retrieve(item["q"], k=k)
        joined = " ".join((r.get("title") or "") + " " + r.get("text", "") for r in res).lower()
        matched = any(re.search(r"\b" + re.escape(term), joined) for term in item["terms"])
        hits += int(matched)
        details.append({"q": item["q"], "hit": matched, "top_titles": [r.get("title") or r["chunk_id"] for r in res[:3]]})
    return {
        "k": k,
        "total_questions": len(RECALL_QUESTIONS),
        "hits": hits,
        "recall_at_k": round(hits / len(RECALL_QUESTIONS), 4),
        "misses": [d for d in details if not d["hit"]],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rag-dir", type=Path, default=RAG_DIR)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    ret = Retriever(args.rag_dir)
    res = evaluate_recall(ret, k=args.k)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
