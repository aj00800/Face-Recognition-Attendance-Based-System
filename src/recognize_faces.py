"""
Face Recognition Module
Recognize registered students from images.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional

from utils import load_embeddings, calculate_similarity
from detect_faces import FaceDetector
from generate_embeddings import EmbeddingGenerator, compute_average_embedding


class FaceRecognizer:
    """
    Recognize faces by comparing against registered student embeddings.
    """
    
    def __init__(self, embeddings_path: str = "embeddings/student_embeddings.pkl",
                 detection_method: str = "auto",
                 embedding_method: str = "auto",
                 threshold: Optional[float] = None):
        """
        Initialize face recognizer.
        
        Args:
            embeddings_path: Path to embeddings database
            detection_method: Face detection method
            embedding_method: Embedding generation method
            threshold: Similarity threshold for recognition (0-1, higher is more strict)
        """
        self.embeddings_path = embeddings_path

        # Classroom images often have small faces; use permissive detection settings.
        self.detector = FaceDetector(
            method=detection_method,
            min_face_size=20,
            det_size=(640, 640),
            score_threshold=0.5,
            use_clahe=True,
            multi_scale=True,
        )
        self.generator = EmbeddingGenerator(method=embedding_method)
        self._expected_dim = self.generator.get_embedding_dimension()

        if threshold is None:
            # OpenCV SFace cosine similarity thresholds.
            # 0.42 is deliberately higher to avoid false positives on strangers.
            # InsightFace ArcFace: 0.55
            if self.generator.method == "opencv_sface":
                self.threshold = 0.42
            else:
                self.threshold = 0.55
        else:
            self.threshold = float(threshold)
        
        # Load embeddings database
        self.embeddings_db = load_embeddings(embeddings_path)

        # Backward/forward compatibility: normalize values to record format
        # Record format: {"roll": str|None, "embeddings": [np.ndarray, ...]}
        normalized_db: Dict[str, Dict] = {}
        dropped_embeddings = 0
        for key, value in self.embeddings_db.items():
            if isinstance(value, dict) and "embeddings" in value:
                roll = value.get("roll")
                embs = value.get("embeddings", [])
            elif isinstance(value, list):
                roll = None
                embs = value
            else:
                roll = None
                embs = []

            cleaned = []
            for emb in embs if isinstance(embs, list) else []:
                try:
                    arr = np.asarray(emb)
                    if arr.ndim == 1 and arr.shape[0] == self._expected_dim:
                        cleaned.append(arr.astype(np.float32))
                    else:
                        dropped_embeddings += 1
                except Exception:
                    dropped_embeddings += 1
                    continue

            normalized_db[str(key)] = {"roll": roll, "embeddings": cleaned}

        self.embeddings_db = normalized_db
        self.student_rolls = {name: rec.get("roll") for name, rec in self.embeddings_db.items()}
        
        total_embeddings = sum(len(rec.get("embeddings", [])) for rec in self.embeddings_db.values())
        if len(self.embeddings_db) == 0 or total_embeddings == 0:
            print("⚠ Warning: No students registered in database")
            if dropped_embeddings > 0:
                print(
                    "⚠ Your embeddings database exists, but embeddings were ignored because they don't match the "
                    "current backend's embedding dimension. Re-register students with the current backend (recommended: auto)."
                )
        
        # Precompute average embeddings for each student
        self.average_embeddings = self._compute_average_embeddings()

        # Also keep per-student normalized embeddings for more robust matching
        self.student_embeddings = self._compute_student_embeddings()
        
        print(f"✓ Face recognizer initialized with {len(self.embeddings_db)} student(s)")
        print(f"  Recognition threshold: {self.threshold}")
    
    def _compute_average_embeddings(self) -> Dict[str, np.ndarray]:
        """
        Compute average embedding for each student.
        
        Returns:
            Dictionary mapping student names to average embeddings
        """
        average_embeddings = {}
        
        for student_name, record in self.embeddings_db.items():
            embeddings = record.get("embeddings", []) if isinstance(record, dict) else record
            if len(embeddings) > 0:
                avg_embedding = compute_average_embedding(embeddings)
                average_embeddings[student_name] = avg_embedding
        
        return average_embeddings

    def _compute_student_embeddings(self) -> Dict[str, List[np.ndarray]]:
        """Build per-student lists of normalized embeddings."""
        out: Dict[str, List[np.ndarray]] = {}

        for student_name, record in self.embeddings_db.items():
            embeddings = record.get("embeddings", []) if isinstance(record, dict) else record
            normalized: List[np.ndarray] = []
            for emb in embeddings:
                try:
                    arr = np.asarray(emb, dtype=np.float32).reshape(-1)
                except Exception:
                    continue

                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    normalized.append(arr / norm)
            if normalized:
                out[student_name] = normalized

        return out
    
    def recognize_face(
        self,
        face_embedding: np.ndarray,
        *,
        threshold: Optional[float] = None,
    ) -> Tuple[Optional[str], float, Optional[str]]:
        """
        Recognize a face from its embedding.
        
        Args:
            face_embedding: Face embedding to recognize
            
        Returns:
            (matched_student_name, similarity, best_candidate_name)

            - matched_student_name: None if below threshold
            - similarity: best cosine similarity score
            - best_candidate_name: the closest student even if below threshold (useful for debugging)
        """
        if len(self.student_embeddings) == 0:
            return None, 0.0, None
        
        # Normalize input embedding (guard against zeros)
        norm = float(np.linalg.norm(face_embedding))
        if norm <= 0:
            return None, 0.0, None
        face_embedding = face_embedding / norm
        
        # Find best match (max similarity over each student's stored embeddings)
        best_match = None
        best_similarity = -1.0
        second_best = -1.0
        
        for student_name, embs in self.student_embeddings.items():
            # Max similarity across that student's samples
            student_best = -1.0
            for emb in embs:
                sim = float(np.dot(face_embedding, emb))  # cosine, both normalized
                if sim > student_best:
                    student_best = sim

            if student_best > best_similarity:
                second_best = best_similarity
                best_similarity = student_best
                best_match = student_name
            elif student_best > second_best:
                second_best = student_best
        
        effective_threshold = float(self.threshold if threshold is None else threshold)

        # Gate 1: absolute similarity threshold.
        # If the best match doesn't reach this, reject immediately.
        if best_similarity < effective_threshold:
            return None, best_similarity, best_match

        # Gate 2: confidence gap check.
        # The best match must be clearly better than the second-best to avoid
        # false positives where two students score similarly on a stranger's face.
        # Require at least a 0.08 gap when there are >=2 registered students.
        if len(self.student_embeddings) >= 2:
            min_gap = 0.08
            if (best_similarity - second_best) < min_gap:
                return None, best_similarity, best_match

        return best_match, best_similarity, best_match
    
    def recognize_all_faces(self, image: np.ndarray) -> List[Dict]:
        """
        Detect and recognize all faces in an image.
        
        Args:
            image: Input image (RGB format)
            
        Returns:
            List of dictionaries with recognition results:
            [
                {
                    'name': 'Abdullah',
                    'confidence': 0.85,
                    'face_location': (top, right, bottom, left),
                    'embedding': array(...)
                },
                ...
            ]
        """
        results = []
        
        # Detect all faces (multi-scale + CLAHE is now built into the detector)
        face_locations = self.detector.detect_faces(image)
        
        print(f"  Detected {len(face_locations)} face(s)")

        # Precompute flipped image once (used for optional flip-based matching)
        h_img, w_img = image.shape[:2]
        image_flip = np.ascontiguousarray(image[:, ::-1, :])
        
        # Recognize each face
        for face_location in face_locations:
            # Compute an adaptive threshold for small/far faces.
            # Small classroom faces consistently score lower even for correct matches,
            # so we apply a continuous, aggressive threshold reduction.
            top, right, bottom, left = face_location
            box_w = max(1, int(right - left))
            box_h = max(1, int(bottom - top))
            min_side = min(box_w, box_h)

            threshold_used = self.threshold
            if min_side < 120:
                # Continuous adaptive reduction for small faces:
                # 120px → 0.0, 60px → -0.04, 30px → -0.06 (capped)
                # Kept conservative to avoid false positives.
                reduction = max(0.0, (120 - min_side) / 120.0) * 0.06
                threshold_used = max(0.36, self.threshold - reduction)

            # Generate embedding using full image + location so alignment uses original resolution.
            embedding = self.generator.generate_embedding(image, face_location)

            # Also try the flipped image + transformed location; keep whichever matches better.
            try:
                flipped_location = (top, w_img - left, bottom, w_img - right)
                embedding_flip = self.generator.generate_embedding(image_flip, flipped_location)
            except Exception:
                embedding_flip = None
            
            # Recognize
            name, confidence, best_candidate = self.recognize_face(embedding, threshold=threshold_used)
            if embedding_flip is not None:
                name2, conf2, cand2 = self.recognize_face(embedding_flip, threshold=threshold_used)
                if conf2 > confidence:
                    name, confidence, best_candidate = name2, conf2, cand2

            roll = self.student_rolls.get(name) if name else None
            
            # Store result
            result = {
                'name': name if name else 'Unknown',
                'roll': roll,
                'confidence': confidence,
                'best_candidate': best_candidate,
                'threshold_used': threshold_used,
                'face_location': face_location,
                'embedding': embedding
            }
            
            results.append(result)
            
            if name:
                print(f"    ✓ Recognized: {name} (confidence: {confidence:.2f})")
            else:
                cand = best_candidate or "None"
                print(
                    f"    ? Unknown face (best: {cand}, score: {confidence:.2f}, threshold: {threshold_used:.3f})"
                )
        
        return results
    
    def recognize_batch(self, image_paths: List[str]) -> Dict[str, List[Dict]]:
        """
        Recognize faces in multiple images.
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            Dictionary mapping image paths to recognition results
        """
        from utils import load_image
        
        all_results = {}
        
        for img_path in image_paths:
            print(f"\nProcessing: {img_path}")
            
            try:
                # Load image
                image = load_image(img_path)
                
                # Recognize faces
                results = self.recognize_all_faces(image)
                
                all_results[img_path] = results
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
                all_results[img_path] = []
        
        return all_results
    
    def get_recognized_students(self, results: List[Dict]) -> List[str]:
        """
        Extract list of recognized student names from results.
        
        Args:
            results: Recognition results from recognize_all_faces
            
        Returns:
            List of recognized student names (without duplicates)
        """
        recognized = []
        
        for result in results:
            if result['name'] != 'Unknown':
                recognized.append(result['name'])
        
        # Remove duplicates while preserving order
        seen = set()
        unique_recognized = []
        for name in recognized:
            if name not in seen:
                seen.add(name)
                unique_recognized.append(name)
        
        return unique_recognized
    
    def visualize_recognition(self, image: np.ndarray, results: List[Dict],
                            output_path: Optional[str] = None) -> np.ndarray:
        """
        Draw recognition results on image.
        
        Args:
            image: Input image
            results: Recognition results from recognize_all_faces
            output_path: Optional path to save annotated image
            
        Returns:
            Annotated image
        """
        from utils import draw_face_box, save_image
        
        # Create a copy
        annotated_image = image.copy()
        
        # Draw each result
        for result in results:
            name = result['name']
            confidence = result['confidence']
            face_location = result['face_location']
            
            # Color based on recognition
            if name == 'Unknown':
                color = (255, 0, 0)  # Red for unknown
                label = f"Unknown ({confidence:.2f})"
            else:
                color = (0, 255, 0)  # Green for recognized
                label = f"{name} ({confidence:.2f})"
            
            # Draw box
            annotated_image = draw_face_box(
                annotated_image,
                face_location,
                name=label,
                color=color
            )
        
        # Save if output path provided
        if output_path:
            save_image(annotated_image, output_path)
            print(f"✓ Annotated image saved to {output_path}")
        
        return annotated_image


def recognize_from_image(image_path: str, embeddings_path: str = "embeddings/student_embeddings.pkl",
                        threshold: Optional[float] = None) -> List[Dict]:
    """
    Convenience function to recognize faces from an image file.
    
    Args:
        image_path: Path to image file
        embeddings_path: Path to embeddings database
        threshold: Recognition threshold
        
    Returns:
        List of recognition results
    """
    from utils import load_image, print_banner
    
    print_banner("Face Recognition")
    
    # Load image
    image = load_image(image_path)
    
    # Create recognizer
    recognizer = FaceRecognizer(
        embeddings_path=embeddings_path,
        threshold=threshold
    )
    
    # Recognize faces
    results = recognizer.recognize_all_faces(image)
    
    return results


def main():
    """Main function for face recognition."""
    import argparse
    from utils import load_image, print_banner
    
    parser = argparse.ArgumentParser(description="Recognize faces in images")
    parser.add_argument("image", type=str, help="Path to input image")
    parser.add_argument("--embeddings", type=str, default="embeddings/student_embeddings.pkl",
                       help="Path to embeddings database")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Recognition threshold (cosine). Omit to use backend default.",
    )
    parser.add_argument("--output", type=str, default=None,
                       help="Path to save annotated image")
    parser.add_argument(
        "--detection",
        type=str,
        default="auto",
        choices=["auto", "insightface", "opencv_sface", "opencv_haar"],
        help="Face detection backend (recommended: auto)",
    )
    
    args = parser.parse_args()
    
    print_banner("Face Recognition")
    
    # Load image
    image = load_image(args.image)
    
    # Create recognizer
    recognizer = FaceRecognizer(
        embeddings_path=args.embeddings,
        detection_method=args.detection,
        threshold=args.threshold
    )
    
    # Recognize faces
    results = recognizer.recognize_all_faces(image)
    
    # Visualize results
    output_path = args.output if args.output else "output/recognized_faces.jpg"
    recognizer.visualize_recognition(image, results, output_path)
    
    # Print summary
    recognized_students = recognizer.get_recognized_students(results)
    
    print("\nRecognition Summary:")
    print("=" * 50)
    print(f"Total faces detected: {len(results)}")
    print(f"Recognized students: {len(recognized_students)}")
    
    if recognized_students:
        print("\nRecognized:")
        for name in recognized_students:
            print(f"  • {name}")
    
    print("=" * 50)


if __name__ == "__main__":
    main()
