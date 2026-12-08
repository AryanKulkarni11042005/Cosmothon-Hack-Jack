"""Astronomy vocabulary used for (a) ORBIT keyword-density filtering and (b) EDA topic buckets.

Keep terms lowercase; matching is on word boundaries. Multi-word terms are allowed.
"""
from __future__ import annotations

import re
from functools import lru_cache

BUCKETS: dict[str, list[str]] = {
    "planets_moons": ["planet", "planets", "planetary", "mercury", "venus", "mars", "martian", "jupiter", "jovian",
                      "saturn", "uranus", "neptune", "pluto", "dwarf planet", "moon", "moons", "lunar", "europa",
                      "titan", "enceladus", "io", "ganymede", "callisto", "phobos", "asteroid", "asteroids", "comet",
                      "comets", "meteor", "meteorite", "kuiper belt", "oort cloud", "ring system"],
    "sun": ["sun", "solar", "sunspot", "sunspots", "solar flare", "corona", "coronal", "solar wind", "heliosphere",
            "chromosphere", "photosphere", "eclipse", "eclipses", "aurora", "auroras"],
    "stars": ["star", "stars", "stellar", "supernova", "supernovae", "white dwarf", "neutron star", "pulsar", "red giant",
              "main sequence", "binary star", "variable star", "magnitude", "luminosity", "protostar", "nova"],
    "galaxies": ["galaxy", "galaxies", "galactic", "milky way", "andromeda", "spiral galaxy", "elliptical galaxy",
                 "quasar", "quasars", "active galactic nucleus", "agn", "galaxy cluster", "black hole", "black holes",
                 "supermassive"],
    "cosmology": ["cosmology", "cosmological", "big bang", "dark matter", "dark energy", "cosmic microwave background",
                  "cmb", "redshift", "hubble constant", "inflation", "universe", "expansion of the universe"],
    "exoplanets": ["exoplanet", "exoplanets", "extrasolar", "habitable zone", "transit", "hot jupiter",
                   "super-earth", "radial velocity", "trappist", "kepler-", "tess"],
    "missions_spacecraft": ["spacecraft", "mission", "probe", "rover", "orbiter", "lander", "launch", "voyager",
                            "cassini", "juno", "perseverance", "curiosity", "apollo", "artemis", "iss",
                            "international space station", "nasa", "esa", "isro", "jaxa", "satellite"],
    "telescopes_equipment": ["telescope", "telescopes", "refractor", "reflector", "dobsonian", "eyepiece", "eyepieces",
                             "aperture", "focal length", "mount", "equatorial mount", "binoculars", "observatory",
                             "hubble space telescope", "james webb", "jwst", "spectrograph", "objective lens"],
    "observing_sky": ["night sky", "naked eye", "naked-eye", "stargazing", "constellation", "constellations",
                      "visible tonight", "tonight", "skywatching", "light pollution", "dark sky", "meteor shower",
                      "conjunction", "opposition", "planisphere", "star chart", "bortle", "zenith", "horizon",
                      "rising", "culminat"],
    "astrophotography": ["astrophotography", "astrophotographer", "exposure", "stacking", "dslr", "tracking mount",
                         "long exposure", "image processing", "light frames", "dark frames", "flat frames",
                         "deep-sky imaging", "astro camera", "guiding"],
    "history": ["galileo", "copernicus", "kepler's", "ptolemy", "newton", "tycho brahe", "herschel", "hubble's",
                "ancient astronomers", "history of astronomy", "astrolabe", "observatory was founded",
                "first discovered", "century"],
}

# Terms that are strongly astronomical on their own (used for density). Excludes very generic words
# ("mission", "launch", "century", "mount", "exposure", "horizon", "rising", "transit", "inflation", "io", "nova").
_GENERIC = {"mission", "launch", "century", "mount", "exposure", "horizon", "rising", "transit", "inflation", "io",
            "nova", "probe", "satellite", "tonight", "newton", "stacking", "guiding", "culminat", "aperture",
            "magnitude", "luminosity", "first discovered", "image processing", "opposition", "conjunction", "mars",
            "mercury", "sun", "star", "stars", "moon", "universe", "agn", "esa", "iss", "tess", "kepler-", "corona"}
DENSITY_TERMS = sorted({t for ts in BUCKETS.values() for t in ts} - _GENERIC
                       | {"astronomy", "astronomer", "astronomers", "astronomical", "astrophysics", "astrophysical",
                          "celestial", "orbit", "orbits", "orbital", "light-year", "light-years", "nebula", "nebulae",
                          "cosmic", "interstellar", "solar system", "gravitational", "spacecraft", "astronaut",
                          "astronauts"})


def _compile(terms: list[str]) -> re.Pattern:
    alts = sorted((re.escape(t) for t in terms), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(alts) + r")", re.IGNORECASE)


@lru_cache(maxsize=None)
def density_pattern() -> re.Pattern:
    return _compile(DENSITY_TERMS)


@lru_cache(maxsize=None)
def bucket_patterns() -> dict[str, re.Pattern]:
    return {b: _compile(ts) for b, ts in BUCKETS.items()}


_WORD = re.compile(r"\w+")


def keyword_density(text: str) -> float:
    """Astronomy-term hits per 100 words."""
    n_words = len(_WORD.findall(text))
    if n_words == 0:
        return 0.0
    return 100.0 * len(density_pattern().findall(text)) / n_words


def bucket_hits(text: str) -> dict[str, int]:
    return {b: len(p.findall(text)) for b, p in bucket_patterns().items()}
