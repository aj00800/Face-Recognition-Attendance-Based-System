"""Download OpenCV YuNet + SFace ONNX models into ./models.

Usage:
  python scripts/download_models.py
"""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    import sys

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from opencv_sface_engine import ensure_models

    yunet, sface = ensure_models(allow_download=True)
    print(f"✓ YuNet model: {yunet}")
    print(f"✓ SFace model: {sface}")


if __name__ == "__main__":
    main()
