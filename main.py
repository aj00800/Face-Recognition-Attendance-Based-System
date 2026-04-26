"""
Main Application - Smart Attendance System
Complete attendance system integrating all modules.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from utils import load_image, print_banner, get_all_files_in_directory
from register_student import StudentRegistration
from recognize_faces import FaceRecognizer
from attendance_logger import AttendanceLogger, process_recognition_results


class AttendanceSystem:
    """
    Complete attendance system with registration and recognition.
    """
    
    def __init__(self, 
                 dataset_path: str = "dataset",
                 embeddings_path: str = "embeddings/student_embeddings.pkl",
                 output_dir: str = "output",
                 recognition_threshold: float | None = None):
        """
        Initialize the attendance system.
        
        Args:
            dataset_path: Path to student dataset
            embeddings_path: Path to embeddings database
            output_dir: Output directory for attendance logs
            recognition_threshold: Threshold for face recognition
        """
        self.dataset_path = dataset_path
        self.embeddings_path = embeddings_path
        self.output_dir = output_dir
        self.recognition_threshold = recognition_threshold
        
        print_banner("Smart Attendance System")
        print("Initializing system components...\n")
        
        # Initialize components
        self.registration = StudentRegistration(
            dataset_path=dataset_path,
            embeddings_path=embeddings_path
        )
        
        self.recognizer = FaceRecognizer(
            embeddings_path=embeddings_path,
            threshold=recognition_threshold
        )
        
        self.logger = AttendanceLogger(output_dir=output_dir)
        
        print("\n✓ System initialized successfully!\n")
    
    def register_students(self):
        """Register all students from dataset."""
        print_banner("Student Registration")
        
        self.registration.register_all_students()
        self.registration.save_database()
        
        # Reload recognizer with updated database
        self.recognizer = FaceRecognizer(
            embeddings_path=self.embeddings_path,
            threshold=self.recognition_threshold
        )
    
    def take_attendance_from_image(self, image_path: str, visualize: bool = True):
        """
        Take attendance from a single image.
        
        Args:
            image_path: Path to classroom/group image
            visualize: Whether to save annotated image
        """
        print(f"\nProcessing image: {image_path}")
        
        # Load image
        image = load_image(image_path)
        
        # Recognize faces
        results = self.recognizer.recognize_all_faces(image)
        
        # Update attendance
        newly_marked = process_recognition_results(results, self.logger)
        
        print(f"\n  New students marked: {newly_marked}")
        print(f"  Total present: {len(self.logger.present_students)}")
        
        # Visualize if requested
        if visualize:
            image_name = Path(image_path).stem
            output_path = os.path.join(self.output_dir, f"annotated_{image_name}.jpg")
            self.recognizer.visualize_recognition(image, results, output_path)
    
    def take_attendance_from_multiple_images(self, image_dir: str):
        """
        Take attendance from multiple images in a directory.
        
        Args:
            image_dir: Directory containing classroom images
        """
        print_banner("Processing Multiple Images")
        
        # Get all image files
        image_paths = get_all_files_in_directory(image_dir)
        
        if len(image_paths) == 0:
            print(f"⚠ No images found in {image_dir}")
            return
        
        print(f"Found {len(image_paths)} image(s)\n")
        
        # Process each image
        for i, img_path in enumerate(image_paths, 1):
            print(f"\n[{i}/{len(image_paths)}] Processing: {os.path.basename(img_path)}")
            self.take_attendance_from_image(img_path, visualize=True)
    
    def generate_attendance_report(self, save_txt: bool = True, 
                                  save_csv: bool = True,
                                  save_detailed: bool = True):
        """
        Generate and save attendance report.
        
        Args:
            save_txt: Save text format
            save_csv: Save CSV format
            save_detailed: Save detailed log with timestamps
        """
        print_banner("Attendance Report")
        
        # Get list of all registered students
        all_students = list(self.recognizer.embeddings_db.keys())
        
        # Print report to console
        self.logger.print_report(all_students)
        
        # Save in various formats
        if save_txt:
            self.logger.save_attendance_txt(all_students=all_students)
        
        if save_csv:
            self.logger.save_attendance_csv(all_students=all_students)
        
        if save_detailed:
            self.logger.save_detailed_log()
    
    def run_complete_workflow(self, input_image_or_dir: str):
        """
        Run the complete attendance workflow.
        
        Args:
            input_image_or_dir: Path to image file or directory
        """
        # Check if input is file or directory
        if os.path.isfile(input_image_or_dir):
            # Single image
            self.take_attendance_from_image(input_image_or_dir)
        elif os.path.isdir(input_image_or_dir):
            # Multiple images
            self.take_attendance_from_multiple_images(input_image_or_dir)
        else:
            print(f"✗ Invalid path: {input_image_or_dir}")
            return
        
        # Generate report
        self.generate_attendance_report()


def main():
    """Main entry point with CLI interface."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Smart Attendance System - Face Recognition Based Attendance",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Register students first
  python main.py --register
  
  # Take attendance from single image
  python main.py --input input/classroom1.jpg
  
  # Take attendance from multiple images
  python main.py --input input/classroom_images/
  
  # List registered students
  python main.py --list
        """
    )
    
    parser.add_argument("--register", action="store_true",
                       help="Register all students from dataset")
    
    parser.add_argument("--input", type=str,
                       help="Input image file or directory for attendance")
    
    parser.add_argument("--list", action="store_true",
                       help="List all registered students")
    
    parser.add_argument("--stats", action="store_true",
                       help="Show database statistics")
    
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Recognition threshold (cosine). Omit to use backend default.",
    )
    
    parser.add_argument("--dataset", type=str, default="dataset",
                       help="Path to dataset directory")
    
    parser.add_argument("--embeddings", type=str, default="embeddings/student_embeddings.pkl",
                       help="Path to embeddings file")
    
    parser.add_argument("--output", type=str, default="output",
                       help="Output directory for logs and images")
    
    args = parser.parse_args()
    
    # Initialize system
    system = AttendanceSystem(
        dataset_path=args.dataset,
        embeddings_path=args.embeddings,
        output_dir=args.output,
        recognition_threshold=args.threshold
    )
    
    # Execute requested operation
    if args.register:
        # Register students
        system.register_students()
    
    elif args.list:
        # List registered students
        system.registration.list_registered_students()
    
    elif args.stats:
        # Show statistics
        system.registration.get_database_stats()
    
    elif args.input:
        # Take attendance
        system.run_complete_workflow(args.input)
    
    else:
        # No operation specified, show help
        parser.print_help()
        
        # Show quick start guide
        print("\n" + "=" * 70)
        print("QUICK START")
        print("=" * 70)
        print("\n1. Prepare dataset:")
        print("   - Create folders in 'dataset/' for each student")
        print("   - Add 5-10 clear images per student")
        print("\n2. Register students:")
        print("   python main.py --register")
        print("\n3. Take attendance:")
        print("   python main.py --input input/classroom_images/")
        print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
