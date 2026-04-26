"""
Face Embedding Generation Module
Generates unique feature vectors (embeddings) for faces.
"""

import numpy as np
from typing import List, Optional

import cv2

from insightface_engine import get_face_app, insightface_available
from opencv_sface_engine import (
    get_detector as get_yunet_detector,
    get_recognizer as get_sface_recognizer,
    opencv_sface_available,
)


class EmbeddingGenerator:
    """
    Generates face embeddings using multiple methods.
    """
    
    def __init__(self, method: str = "auto", use_cuda: bool = False):
        """
        Initialize embedding generator.
        
        Args:
            method: "auto" (recommended), "insightface" (optional), "opencv_sface" (default on new Python), or "facenet" (optional)
            use_cuda: Use GPU acceleration (only for facenet method)
        """
        requested = (method or "auto").strip().lower()
        if requested == "auto":
            if insightface_available():
                requested = "insightface"
            elif opencv_sface_available():
                requested = "opencv_sface"
            else:
                raise ImportError(
                    "No supported embedding backend found. Install OpenCV 4.8+ (opencv-python) "
                    "or install InsightFace dependencies."
                )

        self.method = requested
        self.use_cuda = False

        self._app = None
        self._yunet = None
        self._sface = None
        if self.method == "insightface":
            self._app = get_face_app()

        if self.method == "opencv_sface":
            self._yunet = get_yunet_detector()
            self._sface = get_sface_recognizer()
        
        if self.method == "facenet":
            # Import torch lazily so installs work without it
            try:
                import torch  # type: ignore
            except Exception as e:
                raise ImportError(
                    "FaceNet embeddings require 'torch' and 'facenet-pytorch'. "
                    "Install them and try again."
                ) from e

            self.use_cuda = bool(use_cuda and torch.cuda.is_available())
            self._init_facenet()
        
        print(f"✓ Embedding generator initialized (method: {self.method})")
    
    def _init_facenet(self):
        """Initialize FaceNet model."""
        try:
            from facenet_pytorch import InceptionResnetV1  # type: ignore
        except Exception as e:
            raise ImportError(
                "FaceNet embeddings require 'facenet-pytorch'. Install it and try again."
            ) from e

        self.facenet_model = InceptionResnetV1(pretrained='vggface2').eval()
        
        if self.use_cuda:
            self.facenet_model = self.facenet_model.cuda()
            print("  Using GPU acceleration")
        else:
            print("  Using CPU")
    
    def generate_embedding(self, face_image: np.ndarray, 
                          face_location: Optional[tuple] = None) -> np.ndarray:
        """
        Generate embedding for a single face.
        
        Args:
            face_image: Face image (RGB format)
            face_location: Optional face location when embedding from full image
            
        Returns:
            Face embedding as numpy array
        """
        if self.method == "insightface":
            return self._generate_embedding_insightface(face_image, face_location)
        elif self.method == "opencv_sface":
            return self._generate_embedding_opencv_sface(face_image, face_location)
        elif self.method == "facenet":
            return self._generate_embedding_facenet(face_image)
        else:
            raise ValueError(f"Unknown embedding method: {self.method}")

    def _generate_embedding_insightface(self, image: np.ndarray, face_location: Optional[tuple] = None) -> np.ndarray:
        """Generate embedding using InsightFace ArcFace.

        If face_location is provided, we pick the detected face that best matches it.
        """
        if self._app is None:
            self._app = get_face_app()

        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        faces = self._app.get(image_bgr)
        if len(faces) == 0:
            return np.zeros(512)

        if face_location is None:
            # Use the largest face
            faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
            emb = faces[0].embedding
            return np.asarray(emb, dtype=np.float32)

        # Match by overlap with requested box
        top, right, bottom, left = face_location
        req = (left, top, right, bottom)  # x1,y1,x2,y2

        def iou(box_a, box_b) -> float:
            ax1, ay1, ax2, ay2 = box_a
            bx1, by1, bx2, by2 = box_b
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            denom = area_a + area_b - inter
            return float(inter / denom) if denom > 0 else 0.0

        best = None
        best_iou = -1.0
        for face in faces:
            x1, y1, x2, y2 = face.bbox
            score = iou(req, (float(x1), float(y1), float(x2), float(y2)))
            if score > best_iou:
                best_iou = score
                best = face

        emb = (best or faces[0]).embedding
        return np.asarray(emb, dtype=np.float32)

    def _generate_embedding_opencv_sface(self, image: np.ndarray, face_location: Optional[tuple] = None) -> np.ndarray:
        """Generate embedding using OpenCV YuNet + SFace.

        Improvements:
        - CLAHE preprocessing for better face alignment in varied lighting
        - Padded-crop fallback when IoU match between external detection and
          internal re-detection is poor (prevents zero embeddings)
        - Multiple detection attempts at different score thresholds
        """
        if self._yunet is None:
            self._yunet = get_yunet_detector()
        if self._sface is None:
            self._sface = get_sface_recognizer()

        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Apply CLAHE for better feature extraction
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_ch)
        image_enhanced = cv2.cvtColor(cv2.merge([l_enhanced, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

        h, w = image_bgr.shape[:2]

        def _try_detect(img, score_thresh=None):
            """Run YuNet detection, optionally with a custom score threshold."""
            if score_thresh is not None:
                from opencv_sface_engine import create_detector as _create_det
                det = _create_det(score_threshold=score_thresh)
            else:
                det = self._yunet
            det.setInputSize((img.shape[1], img.shape[0]))
            result = det.detect(img)
            arr = result[1] if isinstance(result, tuple) and len(result) > 1 else None
            return arr

        def _iou(box_a, box_b) -> float:
            ax1, ay1, ax2, ay2 = box_a
            bx1, by1, bx2, by2 = box_b
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            denom = area_a + area_b - inter
            return float(inter / denom) if denom > 0 else 0.0

        def _find_best_face(faces_arr, req_box):
            """Find the face with highest IoU to the requested box."""
            if faces_arr is None or len(faces_arr) == 0:
                return None, -1.0
            best, best_iou = None, -1.0
            for face in faces_arr:
                x, y, bw, bh = face[:4]
                box = (float(x), float(y), float(x + bw), float(y + bh))
                score = _iou(req_box, box)
                if score > best_iou:
                    best_iou = score
                    best = face
            return best, best_iou

        def _extract_feature(img_bgr, face_row):
            """Align + extract feature from a face detection row."""
            aligned = self._sface.alignCrop(img_bgr, face_row)
            feat = self._sface.feature(aligned)
            return np.asarray(feat, dtype=np.float32).reshape(-1)

        # ── No specific face location: use largest face ──
        if face_location is None:
            for img_variant in [image_enhanced, image_bgr]:
                faces_arr = _try_detect(img_variant)
                if faces_arr is not None and len(faces_arr) > 0:
                    chosen = sorted(faces_arr, key=lambda f: float(f[2] * f[3]), reverse=True)[0]
                    return _extract_feature(img_variant, chosen)
            return np.zeros(128, dtype=np.float32)

        # ── Specific face location requested ──
        top, right, bottom, left = face_location
        req = (float(left), float(top), float(right), float(bottom))

        # Try multiple detection strategies to find the matching face
        best_face = None
        best_iou_val = -1.0
        best_img = image_enhanced

        for img_variant in [image_enhanced, image_bgr]:
            for score_thresh in [None, 0.4, 0.2]:
                faces_arr = _try_detect(img_variant, score_thresh)
                face, iou_val = _find_best_face(faces_arr, req)
                if face is not None and iou_val > best_iou_val:
                    best_iou_val = iou_val
                    best_face = face
                    best_img = img_variant
                if best_iou_val > 0.3:
                    break
            if best_iou_val > 0.3:
                break

        # Good IoU match — use standard alignment
        if best_face is not None and best_iou_val >= 0.1:
            return _extract_feature(best_img, best_face)

        # ── Padded-crop fallback ──
        # The internal re-detection didn't find the same face.
        # Crop the region with generous padding and re-detect within it.
        try:
            pad_ratio = 0.6
            face_w = right - left
            face_h = bottom - top
            pad_x = int(face_w * pad_ratio)
            pad_y = int(face_h * pad_ratio)

            crop_x1 = max(0, left - pad_x)
            crop_y1 = max(0, top - pad_y)
            crop_x2 = min(w, right + pad_x)
            crop_y2 = min(h, bottom + pad_y)

            for img_variant in [image_enhanced, image_bgr]:
                crop = img_variant[crop_y1:crop_y2, crop_x1:crop_x2]
                ch, cw = crop.shape[:2]
                if ch < 20 or cw < 20:
                    continue

                for score_thresh in [0.4, 0.2, 0.1]:
                    faces_crop = _try_detect(crop, score_thresh)
                    if faces_crop is not None and len(faces_crop) > 0:
                        # Pick the largest face in the crop
                        chosen = sorted(faces_crop, key=lambda f: float(f[2] * f[3]), reverse=True)[0]
                        return _extract_feature(crop, chosen)

            # Last resort: resize crop to make the face appear larger for detection
            for img_variant in [image_enhanced, image_bgr]:
                crop = img_variant[crop_y1:crop_y2, crop_x1:crop_x2]
                ch, cw = crop.shape[:2]
                if ch < 20 or cw < 20:
                    continue
                scale = max(2.0, 112.0 / max(1, min(face_w, face_h)))
                scale = min(scale, 5.0)
                up = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_LINEAR)
                faces_up = _try_detect(up, 0.2)
                if faces_up is not None and len(faces_up) > 0:
                    chosen = sorted(faces_up, key=lambda f: float(f[2] * f[3]), reverse=True)[0]
                    return _extract_feature(up, chosen)

        except Exception:
            pass

        # Absolute fallback: return zero embedding (face will be "Unknown")
        return np.zeros(128, dtype=np.float32)
    
    def _generate_embedding_facenet(self, face_image: np.ndarray) -> np.ndarray:
        """
        Generate embedding using FaceNet (InceptionResnetV1).
        
        Args:
            face_image: Cropped face image (RGB)
            
        Returns:
            512-dimensional embedding
        """
        try:
            import torch  # type: ignore
            from PIL import Image
            import torchvision.transforms as transforms  # type: ignore
        except Exception as e:
            raise ImportError(
                "FaceNet embeddings require 'torch', 'torchvision', 'Pillow', and 'facenet-pytorch'."
            ) from e
        
        # Prepare image for FaceNet
        transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Convert numpy array to PIL Image
        pil_image = Image.fromarray(face_image)
        
        # Transform and add batch dimension
        face_tensor = transform(pil_image).unsqueeze(0)
        
        if self.use_cuda:
            face_tensor = face_tensor.cuda()
        
        # Generate embedding
        with torch.no_grad():
            embedding = self.facenet_model(face_tensor)
        
        # Convert to numpy
        embedding_np = embedding.cpu().numpy().flatten()
        
        return embedding_np
    
    def generate_embeddings_batch(self, face_images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Generate embeddings for multiple faces.
        
        Args:
            face_images: List of face images
            
        Returns:
            List of embeddings
        """
        embeddings = []
        for face_image in face_images:
            embedding = self.generate_embedding(face_image)
            embeddings.append(embedding)
        
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimensionality of embeddings produced by this generator.
        
        Returns:
            Embedding dimension
        """
        if self.method == "insightface":
            return 512
        if self.method == "opencv_sface":
            return 128
        if self.method == "facenet":
            return 512
        return 0


def generate_embeddings_for_image(image: np.ndarray, face_locations: List[tuple],
                                 method: str = "auto") -> List[np.ndarray]:
    """
    Convenience function to generate embeddings for all faces in an image.
    
    Args:
        image: Input image (RGB)
        face_locations: List of face locations
        method: Embedding generation method
        
    Returns:
        List of embeddings (one per face)
    """
    generator = EmbeddingGenerator(method=method)
    
    embeddings = []
    for face_location in face_locations:
        embedding = generator.generate_embedding(image, face_location)
        embeddings.append(embedding)
    
    return embeddings


def compute_average_embedding(embeddings: List[np.ndarray]) -> np.ndarray:
    """
    Compute average embedding from multiple embeddings of the same person.
    
    Args:
        embeddings: List of embeddings
        
    Returns:
        Average embedding
    """
    if len(embeddings) == 0:
        raise ValueError("Cannot compute average of empty embedding list")
    
    # Stack and compute mean
    embeddings_array = np.array(embeddings)
    average_embedding = np.mean(embeddings_array, axis=0)
    
    # Normalize (guard against zero vector)
    norm = float(np.linalg.norm(average_embedding))
    if norm > 0:
        average_embedding = average_embedding / norm
    
    return average_embedding


def save_embedding_visualization(embeddings_dict: dict, output_path: str = "output/embeddings_viz.png"):
    """
    Create a visualization of embeddings using dimensionality reduction.
    
    Args:
        embeddings_dict: Dictionary of {name: [embeddings]} 
        output_path: Path to save visualization
    """
    try:
        from sklearn.decomposition import PCA  # type: ignore
        import matplotlib.pyplot as plt  # type: ignore
        
        # Flatten all embeddings
        all_embeddings = []
        labels = []
        
        for name, emb_list in embeddings_dict.items():
            for emb in emb_list:
                all_embeddings.append(emb)
                labels.append(name)
        
        if len(all_embeddings) == 0:
            print("⚠ No embeddings to visualize")
            return
        
        # Reduce to 2D using PCA
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(all_embeddings)
        
        # Plot
        plt.figure(figsize=(10, 8))
        
        unique_labels = list(set(labels))
        colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
        
        for label, color in zip(unique_labels, colors):
            # Get points for this label
            mask = [l == label for l in labels]
            points = embeddings_2d[mask]
            
            plt.scatter(points[:, 0], points[:, 1], c=[color], label=label, s=100, alpha=0.6)
        
        plt.xlabel('PCA Component 1')
        plt.ylabel('PCA Component 2')
        plt.title('Face Embeddings Visualization (2D PCA)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        
        print(f"✓ Embedding visualization saved to {output_path}")
        
    except ImportError as e:
        print(f"⚠ Visualization requires matplotlib and sklearn: {e}")


if __name__ == "__main__":
    # Test embedding generation
    from utils import load_image, print_banner
    from detect_faces import FaceDetector
    import sys
    
    print_banner("Embedding Generation Test")
    
    if len(sys.argv) > 1:
        test_image_path = sys.argv[1]
        
        # Load and detect faces
        image = load_image(test_image_path)
        detector = FaceDetector()
        face_locations = detector.detect_faces(image)
        
        print(f"Found {len(face_locations)} face(s)")
        
        # Generate embeddings
        generator = EmbeddingGenerator(method="auto")
        
        for i, face_loc in enumerate(face_locations):
            embedding = generator.generate_embedding(image, face_loc)
            print(f"  Face {i+1}: Embedding dimension = {len(embedding)}")
            print(f"           Sample values: {embedding[:5]}")
    else:
        print("Usage: python generate_embeddings.py <image_path>")
