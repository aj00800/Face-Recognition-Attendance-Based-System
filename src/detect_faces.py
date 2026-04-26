"""Face Detection Module.

Backends:
- auto: prefer InsightFace if available, otherwise OpenCV YuNet
- insightface: InsightFace FaceAnalysis
- opencv_sface: OpenCV FaceDetectorYN (YuNet)
- opencv_haar: OpenCV Haar Cascade (fast, lower accuracy)

Improvements over baseline:
- CLAHE preprocessing for better contrast in classroom lighting
- Multi-scale detection (1.0x, 1.5x, 2.0x) always enabled
- Lower score/size thresholds to catch small/far faces
- IoU-based NMS merging across all scales
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional

from insightface_engine import get_face_app, insightface_available
from opencv_sface_engine import (
    get_detector as get_yunet_detector,
    create_detector as create_yunet_detector,
    opencv_sface_available,
)


def _apply_clahe(image_bgr: np.ndarray) -> np.ndarray:
    """Apply CLAHE (Contrast-Limited Adaptive Histogram Equalization).

    Dramatically improves face detection in shadowed/low-light regions
    common in classroom photos.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def _iou_tlbr(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Compute IoU between two boxes in (top, right, bottom, left) format."""
    at, ar, ab, al = a
    bt, br, bb, bl = b
    ix1, iy1 = max(al, bl), max(at, bt)
    ix2, iy2 = min(ar, br), min(ab, bb)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ar - al) * max(0, ab - at)
    area_b = max(0, br - bl) * max(0, bb - bt)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def _merge_boxes(
    existing: List[Tuple[int, int, int, int]],
    new_boxes: List[Tuple[int, int, int, int]],
    iou_threshold: float = 0.3,
) -> List[Tuple[int, int, int, int]]:
    """Merge new_boxes into existing, skipping duplicates by IoU."""
    merged = list(existing)
    for box in new_boxes:
        if all(_iou_tlbr(box, e) < iou_threshold for e in merged):
            merged.append(box)
    return merged


class FaceDetector:
    """
    Face detection class supporting multiple detection methods.
    """
    
    def __init__(
        self,
        method: str = "auto",
        min_face_size: int = 20,
        det_size: Tuple[int, int] = (640, 640),
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        use_clahe: bool = True,
        multi_scale: bool = True,
    ):
        """
        Initialize face detector.
        
        Args:
            method: "auto" (recommended), "insightface", "opencv_sface", or "opencv_haar".
            min_face_size: Minimum face size in pixels to consider valid
            det_size: YuNet network input size. Larger can help small faces but is slower.
            score_threshold: YuNet score threshold
            nms_threshold: YuNet NMS threshold
            top_k: YuNet top_k candidates
            use_clahe: Whether to apply CLAHE preprocessing (improves low-light detection)
            multi_scale: Whether to run multi-scale detection (improves small face detection)
        """
        self.method = method
        self.min_face_size = min_face_size
        self.det_size = det_size
        self.use_clahe = use_clahe
        self.multi_scale = multi_scale

        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k

        requested = (method or "auto").strip().lower()
        if requested == "auto":
            if insightface_available():
                self._backend = "insightface"
            elif opencv_sface_available():
                self._backend = "opencv_sface"
            else:
                self._backend = "opencv_haar"
        elif requested in {"insightface", "opencv_sface", "opencv_haar"}:
            self._backend = requested
        else:
            raise ValueError(f"Unknown detection backend: {method}")

        self._app = None
        self._yunet = None

        if self._backend == "insightface":
            self._app = get_face_app(det_size=(640, 640))
        elif self._backend == "opencv_sface":
            self._yunet = get_yunet_detector(
                det_size=det_size,
                score_threshold=score_threshold,
                nms_threshold=nms_threshold,
                top_k=top_k,
            )

        print(f"✓ Face detector initialized (backend: {self._backend})")
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in an image.
        
        Args:
            image: Input image (RGB format)
            
        Returns:
            List of face locations as (top, right, bottom, left) tuples
        """
        if self._backend == "insightface":
            return self._detect_insightface(image)

        if self._backend == "opencv_sface":
            return self._detect_opencv_sface(image)

        # Fallback
        return self.detect_faces_opencv(image)

    def _detect_insightface(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using InsightFace."""
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if self.use_clahe:
            image_bgr = _apply_clahe(image_bgr)

        faces = self._app.get(image_bgr) if self._app is not None else []

        valid_faces: List[Tuple[int, int, int, int]] = []
        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            width = x2 - x1
            height = y2 - y1
            if width >= self.min_face_size and height >= self.min_face_size:
                valid_faces.append((y1, x2, y2, x1))
        return valid_faces

    def _detect_opencv_sface(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using OpenCV YuNet with multi-scale detection and CLAHE."""
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        h, w = image_bgr.shape[:2]

        # Apply CLAHE for better contrast
        if self.use_clahe:
            image_enhanced = _apply_clahe(image_bgr)
        else:
            image_enhanced = image_bgr

        detector = self._yunet
        if detector is None:
            detector = get_yunet_detector(
                det_size=self.det_size,
                score_threshold=self.score_threshold,
                nms_threshold=self.nms_threshold,
                top_k=self.top_k,
            )
            self._yunet = detector

        def extract_boxes(
            faces_arr_local,
            *,
            scale_back: float = 1.0,
            min_size_override: Optional[int] = None,
        ) -> List[Tuple[int, int, int, int]]:
            """Extract bounding boxes from YuNet detection results."""
            out: List[Tuple[int, int, int, int]] = []
            if faces_arr_local is None:
                return out
            min_sz = min_size_override if min_size_override is not None else self.min_face_size
            for face in faces_arr_local:
                # YuNet face format: [x, y, w, h, ... landmarks ..., score]
                x, y, bw, bh = face[:4]
                x1 = float(x)
                y1 = float(y)
                x2 = float(x + bw)
                y2 = float(y + bh)

                # scale back to original coords if we detected on a scaled image
                if scale_back != 1.0:
                    x1 /= scale_back
                    y1 /= scale_back
                    x2 /= scale_back
                    y2 /= scale_back

                xi1 = int(max(0, round(x1)))
                yi1 = int(max(0, round(y1)))
                xi2 = int(min(w, int(round(x2))))
                yi2 = int(min(h, int(round(y2))))

                if (xi2 - xi1) >= min_sz and (yi2 - yi1) >= min_sz:
                    out.append((yi1, xi2, yi2, xi1))
            return out

        # ── Pass 1: detect on original resolution (both raw and enhanced) ──
        detector.setInputSize((w, h))
        faces_raw = detector.detect(image_bgr)
        faces_arr_raw = faces_raw[1] if isinstance(faces_raw, tuple) and len(faces_raw) > 1 else None
        valid_faces = extract_boxes(faces_arr_raw)

        # Also detect on CLAHE-enhanced image and merge
        if self.use_clahe:
            faces_enh = detector.detect(image_enhanced)
            faces_arr_enh = faces_enh[1] if isinstance(faces_enh, tuple) and len(faces_enh) > 1 else None
            extra_enh = extract_boxes(faces_arr_enh)
            valid_faces = _merge_boxes(valid_faces, extra_enh)

        # ── Pass 2 & 3: multi-scale upscale for small/far faces ──
        if self.multi_scale:
            for scale in [1.5, 2.0]:
                try:
                    sw, sh = int(round(w * scale)), int(round(h * scale))
                    if sw > 6000 or sh > 6000:
                        continue

                    up_raw = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)

                    # Create a fresh detector for this scale (different input size)
                    scale_det = create_yunet_detector(
                        det_size=self.det_size,
                        score_threshold=self.score_threshold,
                        nms_threshold=self.nms_threshold,
                        top_k=self.top_k,
                    )
                    scale_det.setInputSize((sw, sh))

                    # Detect on upscaled raw
                    faces2 = scale_det.detect(up_raw)
                    faces2_arr = faces2[1] if isinstance(faces2, tuple) and len(faces2) > 1 else None
                    extra = extract_boxes(faces2_arr, scale_back=scale)
                    valid_faces = _merge_boxes(valid_faces, extra)

                    # Detect on upscaled CLAHE-enhanced
                    if self.use_clahe:
                        up_enh = cv2.resize(image_enhanced, (sw, sh), interpolation=cv2.INTER_LINEAR)
                        faces3 = scale_det.detect(up_enh)
                        faces3_arr = faces3[1] if isinstance(faces3, tuple) and len(faces3) > 1 else None
                        extra_enh2 = extract_boxes(faces3_arr, scale_back=scale)
                        valid_faces = _merge_boxes(valid_faces, extra_enh2)

                except Exception:
                    pass

        # ── Pass 4: extra-permissive pass with lower score threshold ──
        try:
            permissive_det = create_yunet_detector(
                det_size=self.det_size,
                score_threshold=0.4,
                nms_threshold=0.3,
                top_k=self.top_k,
            )
            permissive_det.setInputSize((w, h))
            faces_p = permissive_det.detect(image_enhanced if self.use_clahe else image_bgr)
            faces_p_arr = faces_p[1] if isinstance(faces_p, tuple) and len(faces_p) > 1 else None
            extra_permissive = extract_boxes(faces_p_arr, min_size_override=15)
            valid_faces = _merge_boxes(valid_faces, extra_permissive)
        except Exception:
            pass

        return valid_faces
    
    def detect_and_crop_faces(self, image: np.ndarray) -> List[Tuple[np.ndarray, Tuple]]:
        """
        Detect faces and return cropped face images.
        
        Args:
            image: Input image (RGB format)
            
        Returns:
            List of tuples: (cropped_face_image, face_location)
        """
        face_locations = self.detect_faces(image)
        
        cropped_faces = []
        for face_location in face_locations:
            top, right, bottom, left = face_location
            
            # Crop face from image
            face_image = image[top:bottom, left:right]
            cropped_faces.append((face_image, face_location))
        
        return cropped_faces
    
    def detect_faces_opencv(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Alternative face detection using OpenCV's Haar Cascades (faster but less accurate).
        
        Args:
            image: Input image (RGB format)
            
        Returns:
            List of face locations as (top, right, bottom, left) tuples
        """
        # Convert to grayscale for Haar Cascade
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply CLAHE on grayscale for better detection
        if self.use_clahe:
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        
        # Load Haar Cascade
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size)
        )
        
        # Convert from (x, y, w, h) to (top, right, bottom, left)
        face_locations = []
        for (x, y, w, h) in faces:
            top = y
            right = x + w
            bottom = y + h
            left = x
            face_locations.append((top, right, bottom, left))
        
        return face_locations
    
    def count_faces(self, image: np.ndarray) -> int:
        """
        Count number of faces in an image.
        
        Args:
            image: Input image
            
        Returns:
            Number of detected faces
        """
        face_locations = self.detect_faces(image)
        return len(face_locations)


def detect_faces_in_image(image_path: str, method: str = "auto", 
                         min_face_size: int = 20) -> Tuple[np.ndarray, List[Tuple]]:
    """
    Convenience function to detect faces in an image file.
    
    Args:
        image_path: Path to image file
        method: Detection backend ("auto", "insightface", "opencv_sface", "opencv_haar")
        min_face_size: Minimum face size to consider
        
    Returns:
        Tuple of (original_image, list_of_face_locations)
    """
    from utils import load_image
    
    # Load image
    image = load_image(image_path)
    
    # Create detector
    detector = FaceDetector(method=method, min_face_size=min_face_size)
    
    # Detect faces
    face_locations = detector.detect_faces(image)
    
    print(f"✓ Detected {len(face_locations)} face(s) in {image_path}")
    
    return image, face_locations


def visualize_detected_faces(image: np.ndarray, face_locations: List[Tuple],
                            output_path: Optional[str] = None) -> np.ndarray:
    """
    Draw boxes around detected faces and optionally save the result.
    
    Args:
        image: Input image
        face_locations: List of face locations
        output_path: Optional path to save annotated image
        
    Returns:
        Annotated image
    """
    from utils import draw_face_box, save_image
    
    # Create a copy to avoid modifying original
    annotated_image = image.copy()
    
    # Draw boxes around each face
    for i, face_location in enumerate(face_locations):
        annotated_image = draw_face_box(
            annotated_image, 
            face_location, 
            name=f"Face {i+1}",
            color=(0, 255, 0)
        )
    
    # Save if output path provided
    if output_path:
        save_image(annotated_image, output_path)
        print(f"✓ Annotated image saved to {output_path}")
    
    return annotated_image


if __name__ == "__main__":
    # Test face detection
    import sys
    from utils import print_banner
    
    print_banner("Face Detection Test")
    
    if len(sys.argv) > 1:
        test_image_path = sys.argv[1]
        image, faces = detect_faces_in_image(test_image_path)
        
        print(f"Found {len(faces)} faces")
        
        # Visualize
        output_path = "output/detected_faces_test.jpg"
        visualize_detected_faces(image, faces, output_path)
    else:
        print("Usage: python detect_faces.py <image_path>")
