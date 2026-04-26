"""
Attendance Logger Module
Log attendance based on face recognition results.
"""

import os
import csv
from datetime import datetime
from typing import Dict, List, Set


class AttendanceLogger:
    """
    Log and manage student attendance records.
    """
    
    def __init__(self, output_dir: str = "output"):
        """
        Initialize attendance logger.
        
        Args:
            output_dir: Directory to save attendance logs
        """
        self.output_dir = output_dir
        self.present_students = set()  # Track unique students
        self.attendance_records = []  # List of all attendance records
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"✓ Attendance logger initialized")
    
    def mark_present(self, student_name: str, confidence: float = 1.0,
                    timestamp: str = None) -> bool:
        """
        Mark a student as present.
        
        Args:
            student_name: Name of the student
            confidence: Recognition confidence score
            timestamp: Optional timestamp (uses current time if not provided)
            
        Returns:
            True if this is the first time marking this student present
        """
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Check if already marked
        already_marked = student_name in self.present_students
        
        # Add to present students set
        self.present_students.add(student_name)
        
        # Record attendance with timestamp and confidence
        record = {
            'name': student_name,
            'status': 'Present',
            'confidence': confidence,
            'timestamp': timestamp
        }
        self.attendance_records.append(record)
        
        if not already_marked:
            print(f"  ✓ Marked {student_name} as PRESENT")
            return True
        else:
            print(f"  → {student_name} already marked (duplicate)")
            return False
    
    def mark_batch_present(self, student_names: List[str], 
                          confidences: List[float] = None) -> int:
        """
        Mark multiple students as present.
        
        Args:
            student_names: List of student names
            confidences: Optional list of confidence scores
            
        Returns:
            Number of new students marked present
        """
        if confidences is None:
            confidences = [1.0] * len(student_names)
        
        newly_marked = 0
        
        for name, conf in zip(student_names, confidences):
            if self.mark_present(name, conf):
                newly_marked += 1
        
        return newly_marked
    
    def get_present_students(self) -> List[str]:
        """
        Get list of all present students.
        
        Returns:
            List of student names marked present
        """
        return sorted(list(self.present_students))
    
    def get_absent_students(self, all_students: List[str]) -> List[str]:
        """
        Get list of absent students.
        
        Args:
            all_students: Complete list of registered students
            
        Returns:
            List of absent student names
        """
        absent = [s for s in all_students if s not in self.present_students]
        return sorted(absent)
    
    def generate_attendance_report(self, all_students: List[str] = None) -> Dict:
        """
        Generate attendance report.
        
        Args:
            all_students: Optional complete list of registered students
            
        Returns:
            Dictionary with attendance statistics
        """
        present = self.get_present_students()
        
        report = {
            'present_count': len(present),
            'present_students': present,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        if all_students:
            absent = self.get_absent_students(all_students)
            report['absent_count'] = len(absent)
            report['absent_students'] = absent
            report['total_students'] = len(all_students)
            report['attendance_rate'] = (len(present) / len(all_students) * 100) if all_students else 0
        
        return report
    
    def save_attendance_txt(self, filename: str = None, all_students: List[str] = None) -> str:
        """
        Save attendance to text file in simple format.
        
        Args:
            filename: Output filename (generates default if not provided)
            all_students: Optional complete list of registered students
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"attendance_{timestamp}.txt"
        
        output_path = os.path.join(self.output_dir, filename)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("ATTENDANCE RECORD\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d')}\n")
            f.write(f"Time: {datetime.now().strftime('%H:%M:%S')}\n\n")
            
            # Present students
            present = self.get_present_students()
            f.write(f"Present Students: {len(present)}\n")
            f.write("-" * 50 + "\n")
            
            if present:
                for name in present:
                    f.write(f"{name} : +1\n")
            else:
                f.write("None\n")
            
            # Absent students (if all_students provided)
            if all_students:
                absent = self.get_absent_students(all_students)
                f.write(f"\nAbsent Students: {len(absent)}\n")
                f.write("-" * 50 + "\n")
                
                if absent:
                    for name in absent:
                        f.write(f"{name} : +0\n")
                else:
                    f.write("None\n")
                
                # Summary
                attendance_rate = (len(present) / len(all_students) * 100) if all_students else 0
                f.write("\n" + "=" * 50 + "\n")
                f.write("SUMMARY\n")
                f.write("=" * 50 + "\n")
                f.write(f"Total Students: {len(all_students)}\n")
                f.write(f"Present: {len(present)}\n")
                f.write(f"Absent: {len(absent)}\n")
                f.write(f"Attendance Rate: {attendance_rate:.1f}%\n")
        
        print(f"\n✓ Attendance saved to {output_path}")
        return output_path
    
    def save_attendance_csv(self, filename: str = None, all_students: List[str] = None) -> str:
        """
        Save attendance to CSV file.
        
        Args:
            filename: Output filename (generates default if not provided)
            all_students: Optional complete list of registered students
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"attendance_{timestamp}.csv"
        
        output_path = os.path.join(self.output_dir, filename)
        
        # Prepare data
        if all_students:
            # Include all students with attendance status
            data = []
            for student in sorted(all_students):
                status = 1 if student in self.present_students else 0
                data.append({
                    'Name': student,
                    'Attendance': status,
                    'Status': 'Present' if status else 'Absent',
                    'Date': datetime.now().strftime('%Y-%m-%d'),
                    'Time': datetime.now().strftime('%H:%M:%S')
                })
        else:
            # Only present students
            data = []
            for student in self.get_present_students():
                data.append({
                    'Name': student,
                    'Attendance': 1,
                    'Status': 'Present',
                    'Date': datetime.now().strftime('%Y-%m-%d'),
                    'Time': datetime.now().strftime('%H:%M:%S')
                })
        
        # Save CSV with built-in csv module (no pandas dependency)
        if len(data) == 0:
            # Still write headers
            fieldnames = ['Name', 'Attendance', 'Status', 'Date', 'Time']
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
        else:
            fieldnames = list(data[0].keys())
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(data)
        
        print(f"✓ Attendance CSV saved to {output_path}")
        return output_path
    
    def save_detailed_log(self, filename: str = None) -> str:
        """
        Save detailed log with timestamps and confidence scores.
        
        Args:
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"attendance_detailed_{timestamp}.csv"
        
        output_path = os.path.join(self.output_dir, filename)
        
        # Save detailed log with built-in csv module
        records = self.attendance_records
        fieldnames = ['name', 'status', 'confidence', 'timestamp']
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                writer.writerow(
                    {
                        'name': rec.get('name', ''),
                        'status': rec.get('status', ''),
                        'confidence': rec.get('confidence', ''),
                        'timestamp': rec.get('timestamp', ''),
                    }
                )
        
        print(f"✓ Detailed log saved to {output_path}")
        return output_path
    
    def print_report(self, all_students: List[str] = None):
        """
        Print attendance report to console.
        
        Args:
            all_students: Optional complete list of registered students
        """
        print("\n" + "=" * 50)
        print("ATTENDANCE REPORT")
        print("=" * 50)
        
        present = self.get_present_students()
        
        print(f"\nPresent Students: {len(present)}")
        print("-" * 50)
        if present:
            for name in present:
                print(f"  ✓ {name}")
        else:
            print("  None")
        
        if all_students:
            absent = self.get_absent_students(all_students)
            
            print(f"\nAbsent Students: {len(absent)}")
            print("-" * 50)
            if absent:
                for name in absent:
                    print(f"  ✗ {name}")
            else:
                print("  None")
            
            # Summary
            attendance_rate = (len(present) / len(all_students) * 100) if all_students else 0
            
            print("\n" + "=" * 50)
            print("SUMMARY")
            print("=" * 50)
            print(f"Total Students: {len(all_students)}")
            print(f"Present: {len(present)}")
            print(f"Absent: {len(absent)}")
            print(f"Attendance Rate: {attendance_rate:.1f}%")
        
        print("=" * 50 + "\n")
    
    def reset(self):
        """Reset attendance records."""
        self.present_students.clear()
        self.attendance_records.clear()
        print("✓ Attendance records reset")


def process_recognition_results(results: List[Dict], logger: AttendanceLogger) -> int:
    """
    Process recognition results and update attendance.
    
    Args:
        results: Recognition results from FaceRecognizer
        logger: AttendanceLogger instance
        
    Returns:
        Number of students newly marked present
    """
    newly_marked = 0
    
    for result in results:
        name = result['name']
        confidence = result['confidence']
        
        if name != 'Unknown':
            if logger.mark_present(name, confidence):
                newly_marked += 1
    
    return newly_marked


if __name__ == "__main__":
    # Test attendance logger
    from utils import print_banner
    
    print_banner("Attendance Logger Test")
    
    # Create logger
    logger = AttendanceLogger()
    
    # Simulate marking attendance
    all_students = ["Abdullah", "Ali", "Ahmed", "Sara", "Fatima"]
    
    print("\nMarking attendance:")
    logger.mark_present("Abdullah", confidence=0.92)
    logger.mark_present("Ahmed", confidence=0.87)
    logger.mark_present("Abdullah", confidence=0.95)  # Duplicate
    logger.mark_present("Sara", confidence=0.89)
    
    # Print report
    logger.print_report(all_students)
    
    # Save attendance
    logger.save_attendance_txt(all_students=all_students)
    logger.save_attendance_csv(all_students=all_students)
    logger.save_detailed_log()
