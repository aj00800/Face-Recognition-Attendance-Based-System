"""
Utility functions for Smart Attendance System
"""

import os
import pickle
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional


def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from file path.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Loaded image as numpy array
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Convert BGR to RGB (OpenCV loads in BGR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def save_image(image: np.ndarray, output_path: str) -> None:
    """
    Save an image to file.
    
    Args:
        image: Image as numpy array (RGB format)
        output_path: Path where to save the image
    """
    # Convert RGB to BGR for OpenCV
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, image_bgr)


def resize_image(image: np.ndarray, target_size: Tuple[int, int] = (640, 480)) -> np.ndarray:
    """
    Resize image to target size for performance optimization.
    
    Args:
        image: Input image
        target_size: Target (width, height)
        
    Returns:
        Resized image
    """
    return cv2.resize(image, target_size)


def create_directory(directory_path: str) -> None:
    """
    Create directory if it doesn't exist.
    
    Args:
        directory_path: Path to directory
    """
    Path(directory_path).mkdir(parents=True, exist_ok=True)


def save_embeddings(embeddings: Dict, output_path: str) -> None:
    """
    Save embeddings dictionary to pickle file.
    
    Args:
        embeddings: Dictionary of student embeddings
        output_path: Path to save pickle file
    """
    create_directory(os.path.dirname(output_path))
    
    with open(output_path, 'wb') as f:
        pickle.dump(embeddings, f)
    
    print(f"✓ Embeddings saved to {output_path}")


def load_embeddings(embeddings_path: str) -> Dict:
    """
    Load embeddings dictionary from pickle file.
    
    Args:
        embeddings_path: Path to pickle file
        
    Returns:
        Dictionary of student embeddings
    """
    if not os.path.exists(embeddings_path):
        print(f"⚠ No embeddings file found at {embeddings_path}")
        return {}
    
    with open(embeddings_path, 'rb') as f:
        embeddings = pickle.load(f)
    
    print(f"✓ Loaded embeddings for {len(embeddings)} students")
    return embeddings


def get_student_images(dataset_path: str) -> Dict[str, List[str]]:
    """
    Get all student images organized by student name.
    
    Args:
        dataset_path: Path to dataset directory
        
    Returns:
        Dictionary mapping student names to list of image paths
    """
    student_images = {}
    
    if not os.path.exists(dataset_path):
        print(f"⚠ Dataset path not found: {dataset_path}")
        return student_images
    
    # Iterate through student directories
    for student_name in os.listdir(dataset_path):
        student_dir = os.path.join(dataset_path, student_name)
        
        if not os.path.isdir(student_dir):
            continue
        
        # Get all image files for this student
        image_files = []
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        for file_name in os.listdir(student_dir):
            file_path = os.path.join(student_dir, file_name)
            if os.path.isfile(file_path):
                _, ext = os.path.splitext(file_name)
                if ext.lower() in valid_extensions:
                    image_files.append(file_path)
        
        if image_files:
            student_images[student_name] = image_files
            print(f"  Found {len(image_files)} images for {student_name}")
    
    print(f"✓ Total students in dataset: {len(student_images)}")
    return student_images


def draw_face_box(image: np.ndarray, face_location: Tuple[int, int, int, int], 
                  name: str = "Unknown", color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """
    Draw bounding box and label on face.
    
    Args:
        image: Input image
        face_location: Tuple of (top, right, bottom, left)
        name: Name to display on the box
        color: RGB color for the box
        
    Returns:
        Image with drawn box
    """
    top, right, bottom, left = face_location
    
    # Draw rectangle
    cv2.rectangle(image, (left, top), (right, bottom), color, 2)
    
    # Draw label background
    cv2.rectangle(image, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
    
    # Put text
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(image, name, (left + 6, bottom - 6), font, 0.6, (255, 255, 255), 1)
    
    return image


def calculate_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Calculate cosine similarity between two embeddings.
    
    Args:
        embedding1: First embedding vector
        embedding2: Second embedding vector
        
    Returns:
        Similarity score (0 to 1, higher is more similar)
    """
    # Normalize embeddings (guard against zero vectors)
    norm1 = float(np.linalg.norm(embedding1))
    norm2 = float(np.linalg.norm(embedding2))
    if norm1 <= 0 or norm2 <= 0:
        return 0.0
    embedding1 = embedding1 / norm1
    embedding2 = embedding2 / norm2
    
    # Calculate cosine similarity
    similarity = np.dot(embedding1, embedding2)
    
    return float(similarity)


def is_valid_face_size(face_location: Tuple[int, int, int, int], 
                       min_size: int = 100) -> bool:
    """
    Check if detected face meets minimum size requirement.
    
    Args:
        face_location: Tuple of (top, right, bottom, left)
        min_size: Minimum width/height in pixels
        
    Returns:
        True if face is large enough
    """
    top, right, bottom, left = face_location
    width = right - left
    height = bottom - top
    
    return width >= min_size and height >= min_size


def get_all_files_in_directory(directory_path: str, extensions: List[str] = None) -> List[str]:
    """
    Get all files in a directory with specific extensions.
    
    Args:
        directory_path: Path to directory
        extensions: List of valid extensions (e.g., ['.jpg', '.png'])
        
    Returns:
        List of file paths
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    
    file_paths = []
    
    if not os.path.exists(directory_path):
        return file_paths
    
    for file_name in os.listdir(directory_path):
        file_path = os.path.join(directory_path, file_name)
        if os.path.isfile(file_path):
            _, ext = os.path.splitext(file_name)
            if ext.lower() in extensions:
                file_paths.append(file_path)
    
    return file_paths


def print_banner(text: str) -> None:
    """
    Print a formatted banner for section headers.
    
    Args:
        text: Text to display in banner
    """
    width = len(text) + 4
    print("\n" + "=" * width)
    print(f"  {text}")
    print("=" * width + "\n")
