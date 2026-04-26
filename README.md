# Smart Attendance System 🎓

An AI-powered face recognition attendance system. Register students with a few photos, then upload a classroom image to automatically detect and log who is present.

---

## Features

- **Multi-Scale Face Detection** — OpenCV YuNet with CLAHE preprocessing detects faces at multiple scales (1.0x, 1.5x, 2.0x), catching small/far faces in classroom photos
- **Robust Face Recognition** — OpenCV SFace with brightness augmentation and strict confidence-gap gating to eliminate false positives
- **Web Interface** — Beautiful dark-themed UI for registration and attendance
- **CLI Interface** — Full-featured command-line workflow
- **Reports** — CSV, TXT, and annotated image outputs per session

---

## Setup

### 1. Prerequisites
- Python 3.10+
- pip

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download face models (auto-downloaded on first run, or run manually)
```bash
python scripts/download_models.py
```

---

## Usage

### Web Interface (Recommended)

```bash
# Windows
$env:PYTHONIOENCODING="utf-8"; python app/web_interface.py
```

Open **http://127.0.0.1:5000** in your browser.

**Register a student:**
1. Enter the student's name and roll number
2. Upload 5–10 clear face photos
3. Click **Register Student**

**Take attendance:**
1. Upload a classroom/group photo
2. Click **Process Attendance**
3. Download the annotated image and CSV report

---

### CLI Interface

**Register all students from `dataset/` folder:**
```bash
python main.py --register
```

**Take attendance from an image:**
```bash
python main.py --input input/classroom_images/class_photo.jpg
```

**Take attendance from a folder of images:**
```bash
python main.py --input input/classroom_images/
```

**List registered students:**
```bash
python main.py --list
```

---

## Dataset Structure

```
dataset/
└── <roll>_<name>/          ← folder name format: 2023-CS-01_Abdullah_Jamil
    ├── photo1.jpg
    ├── photo2.jpg
    └── ...                 ← 5–10 images recommended
```

---

## Project Structure

```
project-root/
├── main.py                       # CLI entry point
├── requirements.txt              # Dependencies
├── app/
│   └── web_interface.py          # Flask web UI
├── src/
│   ├── detect_faces.py           # Multi-scale face detection (YuNet + CLAHE)
│   ├── generate_embeddings.py    # SFace embedding generation with fallback
│   ├── recognize_faces.py        # Recognition with confidence-gap gating
│   ├── register_student.py       # Student registration + augmentation
│   ├── attendance_logger.py      # Attendance logging and reports
│   ├── opencv_sface_engine.py    # OpenCV YuNet/SFace model loader
│   ├── insightface_engine.py     # InsightFace backend (optional)
│   └── utils.py                  # Shared utilities
├── scripts/
│   └── download_models.py        # Download ONNX models
├── models/                       # YuNet + SFace ONNX models
├── dataset/                      # Student registration images
├── embeddings/                   # Stored face embeddings (pickle)
├── input/
│   ├── classroom_images/         # Images for CLI attendance
│   └── web_uploads/              # Images uploaded via web UI
└── output/                       # Annotated images + CSV/TXT reports
```

---

## Recognition Parameters

| Parameter | Value | Description |
|---|---|---|
| Detection threshold | 0.5 | YuNet score threshold (min face confidence) |
| Recognition threshold | 0.42 | SFace cosine similarity minimum |
| Confidence gap | 0.08 | Min gap between 1st and 2nd best match |
| Embeddings per student | ~28 | Original + flip + brightness variants × 7 images |
| Detection scales | 1.0×, 1.5×, 2.0× | Multi-scale for small faces |

---

## Output Files

Each attendance session generates:
- `output/annotated_*.jpg` — classroom photo with name labels and bounding boxes
- `output/attendance_*.csv` — roll, name, attendance (1/0), timestamp
- `output/attendance_detailed_*.csv` — per-face confidence scores
- `output/attendance_*.txt` — human-readable report

---

## Requirements

```
opencv-python>=4.8.0
numpy
Pillow
Flask
tqdm
```

Optional (for InsightFace backend):
```
insightface
onnxruntime
```

---

## Tips for Best Results

1. **Registration images**: Use clear, well-lit frontal face photos — variety in angles and lighting helps
2. **Classroom photos**: Ensure students' faces are visible and not heavily occluded
3. **Re-register after updates**: Run `python main.py --register` any time you add new student images
4. **Threshold tuning**: If getting false positives, increase threshold via `--threshold 0.48`; if missing students, decrease to `--threshold 0.38`
