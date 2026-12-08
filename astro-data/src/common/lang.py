"""Language ID with fastText lid.176 (falls back to langdetect only if fasttext cannot be imported).

The backend actually used is reported by `backend()` so it can be recorded in the data card.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"


@lru_cache(maxsize=1)
def _model(model_dir: str):
    import fasttext  # noqa: F401  (ImportError propagates to backend())
    p = Path(model_dir) / "lid.176.bin"
    if not p.exists():
        import requests
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        with requests.get(LID_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        tmp.replace(p)
    import fasttext
    return fasttext.load_model(str(p))


def backend(model_dir: str) -> str:
    try:
        _model(model_dir)
        return "fasttext-lid.176"
    except ImportError:
        return "langdetect"


def detect(text: str, model_dir: str) -> tuple[str, float]:
    """Return (lang, confidence) for the first ~2000 chars, newlines removed."""
    snippet = " ".join(text[:2000].split())
    if not snippet:
        return ("und", 0.0)
    if backend(model_dir) == "fasttext-lid.176":
        m = _model(model_dir)
        # Call the C++ binding directly: fasttext's Python wrapper breaks under numpy>=2 (np.array copy=False).
        preds = m.f.predict(snippet + "\n", 1, 0.0, "strict")
        prob, label = preds[0]
        return (label.replace("__label__", ""), float(prob))
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 0
    best = detect_langs(snippet)[0]
    return (best.lang, float(best.prob))
