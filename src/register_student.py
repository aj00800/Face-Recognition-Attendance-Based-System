"""
Student Registration Module
Register students by extracting face embeddings from their images.
"""

import os
import numpy as np
import cv2
from typing import Dict, List, Optional
from tqdm import tqdm

from utils import (
    load_image, 
    save_embeddings, 
    load_embeddings,
    get_student_images,
    print_banner
)
from detect_faces import FaceDetector
from generate_embeddings import EmbeddingGenerator, compute_average_embedding


class StudentRegistration:
    """
    Register students into the attendance system.
    """
    
    def __init__(self, dataset_path: str = "dataset",
                 embeddings_path: str = "embeddings/student_embeddings.pkl",
                 detection_method: str = "auto",
                 embedding_method: str = "auto"):
        """
        Initialize student registration system.
        
        Args:
            dataset_path: Path to dataset directory
            embeddings_path: Path to save/load embeddings
            detection_method: Face detection method
            embedding_method: Embedding generation method
        """
        self.dataset_path = dataset_path
        self.embeddings_path = embeddings_path
        
        # Initialize detector and generator
        self.detector = FaceDetector(method=detection_method, min_face_size=60)
        self.generator = EmbeddingGenerator(method=embedding_method)
        self._expected_dim = self.generator.get_embedding_dimension()
        
        # Load existing embeddings if available
        self.embeddings_db = load_embeddings(embeddings_path)

        # Backward/forward compatibility: ensure values are stored as records
        # Record format: {"roll": str|None, "embeddings": [np.ndarray, ...]}
        for key, value in list(self.embeddings_db.items()):
            if isinstance(value, dict) and "embeddings" in value:
                # Also drop any embeddings that don't match current backend
                embs = value.get("embeddings", [])
                cleaned = []
                for emb in embs if isinstance(embs, list) else []:
                    try:
                        arr = np.asarray(emb)
                        if arr.ndim == 1 and arr.shape[0] == self._expected_dim:
                            cleaned.append(arr.astype(np.float32))
                    except Exception:
                        continue
                value["embeddings"] = cleaned
                continue
            if isinstance(value, list):
                cleaned = []
                for emb in value:
                    try:
                        arr = np.asarray(emb)
                        if arr.ndim == 1 and arr.shape[0] == self._expected_dim:
                            cleaned.append(arr.astype(np.float32))
                    except Exception:
                        continue
                self.embeddings_db[key] = {"roll": None, "embeddings": cleaned}
            else:
                self.embeddings_db[key] = {"roll": None, "embeddings": []}
        
        print(f"✓ Student registration system initialized")
    
    def register_student(self, student_name: str, image_paths: List[str], roll_number: Optional[str] = None) -> bool:
        """
        Register a single student using their images.
        
        Args:
            student_name: Name of the student
            image_paths: List of image file paths
            
        Returns:
            True if registration successful
        """
        print(f"\nRegistering student: {student_name}")
        print(f"  Processing {len(image_paths)} image(s)...")
        
        student_embeddings = []
        
        for img_path in image_paths:
            try:
                # Load image
                image = load_image(img_path)
                
                # Detect faces
                face_locations = self.detector.detect_faces(image)
                
                if len(face_locations) == 0:
                    print(f"  ⚠ No face detected in {os.path.basename(img_path)}")
                    continue
                
                if len(face_locations) > 1:
                    print(f"  ⚠ Multiple faces in {os.path.basename(img_path)}, using largest face")

                # Use the largest detected face
                face_location = max(
                    face_locations,
                    key=lambda b: (b[1] - b[3]) * (b[2] - b[0]),
                )

                # Generate embedding using the full image + location so backends that support
                # landmark-based alignment (e.g., OpenCV SFace) can align from original resolution.
                embedding = self.generator.generate_embedding(image, face_location)
                
                # Check if valid embedding (not all zeros)
                if np.any(embedding):
                    student_embeddings.append(embedding)

                    # ── Augmentation 1: horizontal flip (helps pose variance) ──
                    try:
                        h, w = image.shape[:2]
                        top, right, bottom, left = face_location
                        image_flip = np.ascontiguousarray(image[:, ::-1, :])
                        flipped_location = (top, w - left, bottom, w - right)
                        embedding_flip = self.generator.generate_embedding(image_flip, flipped_location)
                        if np.any(embedding_flip):
                            student_embeddings.append(embedding_flip)
                    except Exception:
                        pass

                    # ── Augmentation 2: brightness/contrast jitter ──
                    # Creates embeddings for brighter and darker versions of the face,
                    # so recognition is robust to varied classroom lighting.
                    try:
                        for alpha, beta in [(1.2, 15), (0.8, -15)]:
                            # alpha = contrast, beta = brightness
                            jittered = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
                            emb_jitter = self.generator.generate_embedding(jittered, face_location)
                            if np.any(emb_jitter):
                                student_embeddings.append(emb_jitter)
                    except Exception:
                        pass

                    print(f"  ✓ {os.path.basename(img_path)}")
                else:
                    print(f"  ⚠ Failed to generate embedding for {os.path.basename(img_path)}")
                
            except Exception as e:
                print(f"  ✗ Error processing {os.path.basename(img_path)}: {e}")
                continue
        
        if len(student_embeddings) == 0:
            print(f"  ✗ Failed to register {student_name}: No valid embeddings generated")
            return False
        
        # Store embeddings + metadata for this student
        existing = self.embeddings_db.get(student_name)
        if isinstance(existing, dict) and roll_number is None:
            roll_number = existing.get("roll")

        self.embeddings_db[student_name] = {
            "roll": roll_number,
            "embeddings": student_embeddings,
        }
        
        print(f"  ✓ Successfully registered {student_name} with {len(student_embeddings)} embedding(s)")
        
        return True
    
    def register_all_students(self) -> Dict[str, List[np.ndarray]]:
        """
        Register all students from the dataset directory.
        
        Returns:
            Dictionary of registered student embeddings
        """
        print_banner("Student Registration")
        
        # Get all student images
        student_images = get_student_images(self.dataset_path)
        
        if len(student_images) == 0:
            print("⚠ No students found in dataset directory")
            return self.embeddings_db
        
        print(f"\nStarting registration for {len(student_images)} student(s)...\n")
        
        # Register each student
        successful = 0
        failed = 0
        
        for folder_name, image_paths in student_images.items():
            # Normalize dataset folder naming: "<roll>_<name>" -> name="First Last", roll="..."
            student_name = folder_name
            roll_number: Optional[str] = None

            if "_" in folder_name:
                maybe_roll, _, maybe_name = folder_name.partition("_")
                if any(ch.isdigit() for ch in maybe_roll) and maybe_name:
                    roll_number = maybe_roll.strip()
                    student_name = maybe_name.strip().replace("_", " ")

            # If a previous run stored a record under the folder name, delete it to avoid duplicates
            if folder_name != student_name and folder_name in self.embeddings_db:
                try:
                    del self.embeddings_db[folder_name]
                except Exception:
                    pass

            if self.register_student(student_name, image_paths, roll_number=roll_number):
                successful += 1
            else:
                failed += 1
        
        print(f"\n{'='*50}")
        print(f"Registration Summary:")
        print(f"  ✓ Successful: {successful}")
        print(f"  ✗ Failed: {failed}")
        print(f"  Total: {len(student_images)}")
        print(f"{'='*50}\n")
        
        return self.embeddings_db
    
    def save_database(self):
        """Save the embeddings database to file."""
        save_embeddings(self.embeddings_db, self.embeddings_path)
    
    def add_student_manually(self, student_name: str, student_folder: str):
        """
        Add a single student manually.
        
        Args:
            student_name: Name of the student
            student_folder: Path to folder containing student images
        """
        if not os.path.exists(student_folder):
            print(f"✗ Folder not found: {student_folder}")
            return
        
        # Get image files
        image_files = []
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        for file_name in os.listdir(student_folder):
            file_path = os.path.join(student_folder, file_name)
            if os.path.isfile(file_path):
                _, ext = os.path.splitext(file_name)
                if ext.lower() in valid_extensions:
                    image_files.append(file_path)
        
        if len(image_files) == 0:
            print(f"✗ No valid images found in {student_folder}")
            return
        
        # Register student
        self.register_student(student_name, image_files)
        self.save_database()
    
    def remove_student(self, student_name: str) -> bool:
        """
        Remove a student from the database.
        
        Args:
            student_name: Name of student to remove
            
        Returns:
            True if removed successfully
        """
        if student_name in self.embeddings_db:
            del self.embeddings_db[student_name]
            print(f"✓ Removed {student_name} from database")
            self.save_database()
            return True
        else:
            print(f"⚠ Student {student_name} not found in database")
            return False
    
    def list_registered_students(self):
        """List all registered students."""
        if len(self.embeddings_db) == 0:
            print("No students registered yet.")
            return
        
        print("\nRegistered Students:")
        print("=" * 50)
        
        for i, (name, record) in enumerate(self.embeddings_db.items(), 1):
            if isinstance(record, dict):
                roll = record.get("roll")
                embeddings = record.get("embeddings", [])
            else:
                roll = None
                embeddings = record

            roll_text = f" (Roll: {roll})" if roll else ""
            print(f"{i}. {name}{roll_text} - {len(embeddings)} embedding(s)")
        
        print("=" * 50)
    
    def get_database_stats(self):
        """Get statistics about the embeddings database."""
        total_students = len(self.embeddings_db)
        total_embeddings = 0
        for record in self.embeddings_db.values():
            if isinstance(record, dict):
                total_embeddings += len(record.get("embeddings", []))
            else:
                total_embeddings += len(record)
        
        if total_students == 0:
            avg_embeddings = 0
        else:
            avg_embeddings = total_embeddings / total_students
        
        print("\nDatabase Statistics:")
        print("=" * 50)
        print(f"Total Students: {total_students}")
        print(f"Total Embeddings: {total_embeddings}")
        print(f"Average Embeddings per Student: {avg_embeddings:.1f}")
        print("=" * 50)


def main():
    """Main function for student registration."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Register students for attendance system")
    parser.add_argument("--dataset", type=str, default="dataset", 
                       help="Path to dataset directory")
    parser.add_argument("--embeddings", type=str, default="embeddings/student_embeddings.pkl",
                       help="Path to embeddings file")
    parser.add_argument(
        "--detection",
        type=str,
        default="auto",
        choices=["auto", "insightface", "opencv_sface", "opencv_haar"],
        help="Face detection backend (recommended: auto)",
    )
    parser.add_argument(
        "--embedding",
        type=str,
        default="auto",
        choices=["auto", "insightface", "opencv_sface", "facenet"],
        help="Embedding backend (recommended: auto)",
    )
    parser.add_argument("--list", action="store_true",
                       help="List registered students")
    parser.add_argument("--stats", action="store_true",
                       help="Show database statistics")
    
    args = parser.parse_args()
    
    # Create registration system
    registration = StudentRegistration(
        dataset_path=args.dataset,
        embeddings_path=args.embeddings,
        detection_method=args.detection,
        embedding_method=args.embedding
    )
    
    if args.list:
        registration.list_registered_students()
    elif args.stats:
        registration.get_database_stats()
    else:
        # Register all students
        registration.register_all_students()
        
        # Save database
        registration.save_database()
        
        # Show stats
        registration.get_database_stats()


if __name__ == "__main__":
    main()
