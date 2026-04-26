"""Shared InsightFace (ArcFace) engine.

We centralize model loading so the web app and CLI don't re-download/reload
models repeatedly.

This backend generally gives better accuracy than legacy dlib/face_recognition,
especially in varied lighting/angles.
"""

from __future__ import annotations

from typing import Optional, Tuple


_FACE_APP = None


def insightface_available() -> bool:
    """Return True if InsightFace can be imported in the current environment."""
    try:
        from insightface.app import FaceAnalysis  # type: ignore

        return FaceAnalysis is not None
    except Exception:
        return False


def get_face_app(det_size: Tuple[int, int] = (640, 640)):
    """Get a singleton FaceAnalysis instance."""
    global _FACE_APP
    if _FACE_APP is not None:
        return _FACE_APP

    try:
        from insightface.app import FaceAnalysis  # type: ignore
    except Exception as e:
        raise ImportError(
            "InsightFace backend requires 'insightface' and 'onnxruntime'. "
            "On very new Python versions, wheels may not be available yet. "
            "If installation fails, use the default OpenCV YuNet+SFace backend (no extra deps) "
            "and download models via: python scripts/download_models.py"
        ) from e

    # Force CPU provider by default (works on most machines)
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=det_size)

    _FACE_APP = app
    return _FACE_APP
