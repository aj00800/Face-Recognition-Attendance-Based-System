"""OpenCV YuNet + SFace backend (no extra ML deps).

This backend is designed for easy installation on new Python versions (e.g., 3.14)
where some third-party face-recognition packages may not ship wheels yet.

It uses:
- Face detection: cv2.FaceDetectorYN (YuNet)
- Face recognition embeddings: cv2.FaceRecognizerSF (SFace)

Both are part of modern OpenCV builds.

Model files (ONNX) are downloaded on demand into ./models/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MODELS_DIR = _PROJECT_ROOT / "models"

_YUNET_NAME = "face_detection_yunet_2023mar.onnx"
_SFACE_NAME = "face_recognition_sface_2021dec.onnx"

_YUNET_PATH = _MODELS_DIR / _YUNET_NAME
_SFACE_PATH = _MODELS_DIR / _SFACE_NAME

# OpenCV Zoo stores models via Git LFS. Prefer GitHub's "media" endpoints to download
# the actual binary content (not the small LFS pointer files).
_YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/"
    + _YUNET_NAME
)
_SFACE_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/"
    + _SFACE_NAME
)

_DETECTOR = None
_RECOGNIZER = None


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        import urllib.request

        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.replace(dest)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass


def _is_git_lfs_pointer(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(200)
        return b"git-lfs.github.com/spec/v1" in head
    except Exception:
        return False


def ensure_models(*, allow_download: bool = True) -> Tuple[Path, Path]:
    """Ensure YuNet + SFace model files exist locally."""
    need_yunet = (not _YUNET_PATH.exists()) or _is_git_lfs_pointer(_YUNET_PATH)
    need_sface = (not _SFACE_PATH.exists()) or _is_git_lfs_pointer(_SFACE_PATH)

    missing = [p for p, needed in ((_YUNET_PATH, need_yunet), (_SFACE_PATH, need_sface)) if needed]
    if not missing:
        return _YUNET_PATH, _SFACE_PATH

    if not allow_download:
        raise FileNotFoundError(
            "Missing OpenCV face model(s): "
            + ", ".join(str(p) for p in missing)
            + ". Run: python scripts/download_models.py"
        )

    errors = []
    if need_yunet:
        try:
            _download_file(_YUNET_URL, _YUNET_PATH)
        except Exception as e:
            errors.append(f"Failed downloading YuNet model: {e}")

    if need_sface:
        try:
            _download_file(_SFACE_URL, _SFACE_PATH)
        except Exception as e:
            errors.append(f"Failed downloading SFace model: {e}")

    if errors or not _YUNET_PATH.exists() or not _SFACE_PATH.exists():
        raise RuntimeError(
            "Could not obtain required OpenCV models. "
            "Try running: python scripts/download_models.py\n" + "\n".join(errors)
        )

    return _YUNET_PATH, _SFACE_PATH


def get_detector(
    *,
    det_size: Tuple[int, int] = (320, 320),
    score_threshold: float = 0.6,
    nms_threshold: float = 0.3,
    top_k: int = 5000,
):
    """Get a singleton YuNet FaceDetectorYN instance."""
    global _DETECTOR

    ensure_models()

    if _DETECTOR is not None:
        return _DETECTOR

    import cv2

    _DETECTOR = cv2.FaceDetectorYN.create(
        str(_YUNET_PATH),
        "",
        det_size,
        score_threshold,
        nms_threshold,
        top_k,
    )

    return _DETECTOR


def create_detector(
    *,
    det_size: Tuple[int, int] = (320, 320),
    score_threshold: float = 0.6,
    nms_threshold: float = 0.3,
    top_k: int = 5000,
):
    """Create a NEW (non-singleton) YuNet FaceDetectorYN instance.

    Use this when you need a detector with different parameters
    (e.g. for multi-scale detection passes).
    """
    ensure_models()
    import cv2

    return cv2.FaceDetectorYN.create(
        str(_YUNET_PATH),
        "",
        det_size,
        score_threshold,
        nms_threshold,
        top_k,
    )


def get_recognizer():
    """Get a singleton SFace FaceRecognizerSF instance."""
    global _RECOGNIZER

    ensure_models()

    if _RECOGNIZER is not None:
        return _RECOGNIZER

    import cv2

    _RECOGNIZER = cv2.FaceRecognizerSF.create(str(_SFACE_PATH), "")
    return _RECOGNIZER


def opencv_sface_available() -> bool:
    """Return True if OpenCV provides the YuNet + SFace APIs."""
    try:
        import cv2

        return bool(hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF"))
    except Exception:
        return False
