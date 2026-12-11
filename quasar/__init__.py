"""Quasar: offline beginner astronomy assistant (Qwen/Qwen3.5-2B + FAISS RAG + Skyfield tools)."""

import os
import sys

# macOS: torch, faiss-cpu and scikit-learn each ship their own libomp.dylib. With more than one OpenMP runtime in the
# process, the first FAISS/torch call segfaults (exit 139). One OpenMP thread avoids it; set before those libraries load.
# An explicit OMP_NUM_THREADS from the environment still wins.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "0.1.0"
