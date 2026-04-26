"""Smart Attendance System — Web Interface.

Features:
- Register students: name + roll number + face images
- Take attendance: upload a classroom/group photo
- View attendance history and download reports

Run:
  python app/web_interface.py
Open:
  http://127.0.0.1:5000
"""

import os
import sys
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from flask import Flask, request, redirect, url_for, send_from_directory, jsonify
from werkzeug.utils import secure_filename


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

from utils import load_embeddings, load_image  # noqa: E402
from register_student import StudentRegistration  # noqa: E402
from recognize_faces import FaceRecognizer  # noqa: E402


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class StudentRow:
    name: str
    roll: Optional[str]
    embedding_count: int


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _allowed_file(filename: str) -> bool:
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTENSIONS


def _load_students(embeddings_path: Path) -> List[StudentRow]:
    db = load_embeddings(str(embeddings_path))
    rows: List[StudentRow] = []
    for name, record in db.items():
        if isinstance(record, dict) and "embeddings" in record:
            roll = record.get("roll")
            embs = record.get("embeddings", [])
            count = len(embs) if isinstance(embs, list) else 0
        elif isinstance(record, list):
            roll = None
            count = len(record)
        else:
            roll = None
            count = 0
        rows.append(StudentRow(name=str(name), roll=str(roll) if roll else None, embedding_count=count))
    rows.sort(key=lambda r: (r.roll or "", r.name))
    return rows


# ─────────────────────────────  HTML RENDERING  ──────────────────────────────

_PAGE_STYLE = """
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg:        #0a0f1e;
    --surface:   #111827;
    --surface2:  #1a2235;
    --border:    rgba(99,179,237,0.15);
    --accent:    #3b82f6;
    --accent2:   #6366f1;
    --success:   #10b981;
    --danger:    #ef4444;
    --warning:   #f59e0b;
    --text:      #f1f5f9;
    --muted:     #94a3b8;
    --glow:      rgba(59,130,246,0.25);
  }

  body {
    font-family: 'Inter', sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    line-height: 1.6;
  }

  /* ── header ── */
  .header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border-bottom: 1px solid var(--border);
    padding: 0 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    height: 68px;
    position: sticky;
    top: 0;
    z-index: 100;
    backdrop-filter: blur(10px);
  }
  .logo {
    display: flex;
    align-items: center;
    gap: 12px;
    font-weight: 800;
    font-size: 1.2rem;
    letter-spacing: -0.02em;
  }
  .logo-icon {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
    box-shadow: 0 0 20px var(--glow);
  }
  .badge {
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: white;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 20px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }

  /* ── layout ── */
  .container {
    max-width: 1100px;
    margin: 0 auto;
    padding: 36px 24px;
  }

  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
  }
  @media (max-width: 780px) {
    .grid-2 { grid-template-columns: 1fr; }
  }

  /* ── cards ── */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px;
    transition: border-color 0.2s;
  }
  .card:hover { border-color: rgba(99,179,237,0.3); }
  .card-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 22px;
  }
  .card-icon {
    width: 36px; height: 36px;
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem;
  }
  .icon-blue  { background: rgba(59,130,246,0.15); }
  .icon-purple{ background: rgba(99,102,241,0.15); }
  .icon-green { background: rgba(16,185,129,0.15); }
  .card-title { font-size: 1.05rem; font-weight: 700; }
  .card-subtitle { font-size: 0.8rem; color: var(--muted); margin-top: 2px; }

  /* ── full-width card ── */
  .card-full { margin-top: 24px; }

  /* ── form elements ── */
  .form-group { margin-bottom: 18px; }
  label {
    display: block;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 7px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  input[type=text] {
    width: 100%;
    padding: 11px 14px;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px;
    color: var(--text);
    font-size: 0.95rem;
    font-family: inherit;
    transition: border-color 0.2s, box-shadow 0.2s;
    outline: none;
  }
  input[type=text]:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px var(--glow);
  }
  input[type=text]::placeholder { color: #475569; }

  .file-drop {
    border: 2px dashed var(--border);
    border-radius: 12px;
    padding: 28px 20px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.2s, background 0.2s;
    position: relative;
    background: var(--surface2);
  }
  .file-drop:hover, .file-drop.drag-over {
    border-color: var(--accent);
    background: rgba(59,130,246,0.06);
  }
  .file-drop input[type=file] {
    position: absolute; inset: 0; opacity: 0; cursor: pointer; width: 100%; height: 100%;
  }
  .file-drop-icon { font-size: 2rem; margin-bottom: 8px; }
  .file-drop-text { font-size: 0.9rem; color: var(--muted); }
  .file-drop-hint { font-size: 0.78rem; color: #475569; margin-top: 4px; }
  .file-selected { font-size: 0.85rem; color: var(--accent); margin-top: 8px; font-weight: 500; }

  /* ── button ── */
  .btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    width: 100%;
    padding: 13px 20px;
    border: none;
    border-radius: 11px;
    font-size: 0.95rem;
    font-weight: 600;
    font-family: inherit;
    cursor: pointer;
    transition: opacity 0.2s, transform 0.15s, box-shadow 0.2s;
    margin-top: 6px;
  }
  .btn:hover { opacity: 0.9; transform: translateY(-1px); box-shadow: 0 6px 20px rgba(0,0,0,0.3); }
  .btn:active { transform: translateY(0); }
  .btn-primary {
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: white;
    box-shadow: 0 4px 15px var(--glow);
  }
  .btn-success {
    background: linear-gradient(135deg, var(--success), #059669);
    color: white;
    box-shadow: 0 4px 15px rgba(16,185,129,0.3);
  }

  /* ── alerts ── */
  .alert {
    padding: 14px 18px;
    border-radius: 11px;
    font-size: 0.9rem;
    display: flex;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 20px;
    animation: fadeIn 0.3s ease;
  }
  .alert-success { background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.3); color: #6ee7b7; }
  .alert-error   { background: rgba(239,68,68,0.12);  border: 1px solid rgba(239,68,68,0.3);  color: #fca5a5; }
  .alert-info    { background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.3); color: #93c5fd; }

  /* ── student table ── */
  .table-wrap { overflow-x: auto; margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
  thead th {
    text-align: left;
    padding: 10px 14px;
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    border-bottom: 1px solid var(--border);
  }
  tbody tr { border-bottom: 1px solid rgba(99,179,237,0.06); transition: background 0.15s; }
  tbody tr:hover { background: rgba(255,255,255,0.02); }
  tbody td { padding: 12px 14px; vertical-align: middle; }
  .roll-badge {
    display: inline-block;
    background: rgba(59,130,246,0.12);
    color: #93c5fd;
    border-radius: 6px;
    padding: 2px 9px;
    font-size: 0.8rem;
    font-weight: 500;
  }
  .emb-pill {
    display: inline-block;
    background: rgba(16,185,129,0.12);
    color: #6ee7b7;
    border-radius: 6px;
    padding: 2px 9px;
    font-size: 0.8rem;
    font-weight: 500;
  }
  .empty-msg {
    text-align: center;
    color: var(--muted);
    padding: 32px;
    font-size: 0.9rem;
  }
  .empty-msg .empty-icon { font-size: 2.5rem; display: block; margin-bottom: 8px; }

  /* ── attendance result card ── */
  .result-card {
    background: var(--surface);
    border: 1px solid rgba(16,185,129,0.3);
    border-radius: 16px;
    padding: 28px;
    margin-top: 24px;
    animation: fadeIn 0.4s ease;
  }
  .result-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 20px;
    flex-wrap: wrap;
    gap: 12px;
  }
  .result-stat {
    text-align: center;
    background: var(--surface2);
    border-radius: 12px;
    padding: 16px 24px;
    min-width: 120px;
  }
  .result-stat-num { font-size: 2rem; font-weight: 800; color: var(--success); }
  .result-stat-label { font-size: 0.78rem; color: var(--muted); margin-top: 4px; text-transform: uppercase; letter-spacing: 0.05em; }
  .result-stats-row { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 20px; }

  .student-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: rgba(16,185,129,0.12);
    border: 1px solid rgba(16,185,129,0.3);
    border-radius: 30px;
    padding: 6px 14px;
    font-size: 0.88rem;
    font-weight: 500;
    color: #6ee7b7;
    margin: 4px;
  }
  .chip-dot {
    width: 8px; height: 8px;
    background: var(--success);
    border-radius: 50%;
    animation: pulse 1.5s infinite;
  }
  .chips-wrap { display: flex; flex-wrap: wrap; }

  .dl-btn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 9px 18px;
    border-radius: 9px;
    font-size: 0.85rem;
    font-weight: 600;
    text-decoration: none;
    transition: opacity 0.2s;
    margin-right: 8px;
    margin-top: 8px;
  }
  .dl-btn:hover { opacity: 0.85; }
  .dl-img { background: rgba(59,130,246,0.15); color: #93c5fd; border: 1px solid rgba(59,130,246,0.3); }
  .dl-csv { background: rgba(16,185,129,0.15); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.3); }

  /* ── spinner ── */
  .spinner-wrap {
    display: none;
    align-items: center;
    gap: 10px;
    color: var(--muted);
    font-size: 0.9rem;
    margin-top: 12px;
  }
  .spinner {
    width: 18px; height: 18px;
    border: 2px solid rgba(99,179,237,0.2);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
  }

  /* ── stats strip ── */
  .stats-strip {
    display: flex;
    gap: 16px;
    margin-bottom: 28px;
    flex-wrap: wrap;
  }
  .stat-box {
    flex: 1;
    min-width: 140px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    text-align: center;
  }
  .stat-box-num { font-size: 1.9rem; font-weight: 800; }
  .stat-box-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; margin-top: 4px; }

  /* ── section title ── */
  .section-title {
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
  }

  /* ── animations ── */
  @keyframes fadeIn { from { opacity:0; transform:translateY(6px); } to { opacity:1; transform:none; } }
  @keyframes spin { to { transform: rotate(360deg); } }
  @keyframes pulse {
    0%,100% { opacity:1; transform:scale(1); }
    50% { opacity:0.5; transform:scale(0.85); }
  }
"""

_PAGE_SCRIPT = """
  // File drop UI
  document.querySelectorAll('.file-drop').forEach(drop => {
    const input = drop.querySelector('input[type=file]');
    const label = drop.querySelector('.file-selected');

    input.addEventListener('change', () => {
      if (input.files.length > 0) {
        label.textContent = input.files.length === 1
          ? input.files[0].name
          : input.files.length + ' files selected';
        label.style.display = 'block';
      }
    });

    drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('drag-over'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('drag-over'));
    drop.addEventListener('drop', e => {
      e.preventDefault();
      drop.classList.remove('drag-over');
      input.files = e.dataTransfer.files;
      input.dispatchEvent(new Event('change'));
    });
  });

  // Show spinner on form submit
  document.querySelectorAll('form').forEach(form => {
    form.addEventListener('submit', () => {
      const spinner = form.querySelector('.spinner-wrap');
      const btn = form.querySelector('.btn');
      if (spinner) spinner.style.display = 'flex';
      if (btn) { btn.disabled = true; btn.style.opacity = '0.6'; }
    });
  });

  // Auto-dismiss alerts after 6 seconds
  document.querySelectorAll('.alert').forEach(a => {
    setTimeout(() => {
      a.style.transition = 'opacity 0.5s';
      a.style.opacity = '0';
      setTimeout(() => a.remove(), 500);
    }, 6000);
  });
"""


def _render_index(
    *,
    students: List[StudentRow],
    message: Optional[str] = None,
    msg_type: str = "info",
    attendance_result: Optional[Dict[str, Any]] = None,
) -> str:

    # Stats strip
    total_students = len(students)
    total_embeddings = sum(s.embedding_count for s in students)

    stats_html = f"""
    <div class="stats-strip">
      <div class="stat-box">
        <div class="stat-box-num" style="color:var(--accent);">{total_students}</div>
        <div class="stat-box-label">Registered Students</div>
      </div>
      <div class="stat-box">
        <div class="stat-box-num" style="color:var(--accent2);">{total_embeddings}</div>
        <div class="stat-box-label">Total Embeddings</div>
      </div>
      <div class="stat-box">
        <div class="stat-box-num" style="color:var(--success);">{'Active' if total_students > 0 else 'Ready'}</div>
        <div class="stat-box-label">System Status</div>
      </div>
    </div>
    """

    # Message
    alert_html = ""
    if message:
        icon = "✅" if msg_type == "success" else ("❌" if msg_type == "error" else "ℹ️")
        alert_html = f'<div class="alert alert-{msg_type}">{icon} {message}</div>'

    # Student table rows
    if students:
        rows_html = "".join(
            f"""<tr>
              <td><strong>{s.name}</strong></td>
              <td><span class="roll-badge">{s.roll or '—'}</span></td>
              <td><span class="emb-pill">{s.embedding_count} samples</span></td>
            </tr>"""
            for s in students
        )
        table_html = f"""
        <div class="table-wrap">
          <table>
            <thead><tr><th>Name</th><th>Roll Number</th><th>Embeddings</th></tr></thead>
            <tbody>{rows_html}</tbody>
          </table>
        </div>"""
    else:
        table_html = """
        <div class="empty-msg">
          <span class="empty-icon">👥</span>
          No students registered yet. Use the form above to register your first student.
        </div>"""

    # Attendance result
    result_html = ""
    if attendance_result:
        recognized_list = attendance_result.get("recognized", [])
        annotated_link = attendance_result.get("annotated_link")
        csv_link = attendance_result.get("csv_link")
        total_reg = attendance_result.get("total_registered", total_students)
        absent = total_reg - len(recognized_list)

        chips_html = "".join(
            f'<span class="student-chip"><span class="chip-dot"></span>{item["name"]}'
            f'{(" · " + item["roll"]) if item.get("roll") else ""}</span>'
            for item in recognized_list
        ) or '<span style="color:var(--muted);font-size:0.9rem;">No registered students were recognized.</span>'

        dl_html = ""
        if annotated_link:
            dl_html += f'<a href="{annotated_link}" class="dl-btn dl-img">🖼️ Download Annotated Image</a>'
        if csv_link:
            dl_html += f'<a href="{csv_link}" class="dl-btn dl-csv">📄 Download CSV Report</a>'

        result_html = f"""
        <div class="result-card">
          <div class="result-header">
            <div>
              <div style="font-size:1.05rem;font-weight:700;margin-bottom:4px;">✅ Attendance Processed</div>
              <div style="color:var(--muted);font-size:0.85rem;">Results from the uploaded classroom image</div>
            </div>
          </div>
          <div class="result-stats-row">
            <div class="result-stat">
              <div class="result-stat-num" style="color:var(--success);">{len(recognized_list)}</div>
              <div class="result-stat-label">Present</div>
            </div>
            <div class="result-stat">
              <div class="result-stat-num" style="color:var(--danger);">{absent}</div>
              <div class="result-stat-label">Absent</div>
            </div>
            <div class="result-stat">
              <div class="result-stat-num" style="color:var(--accent);">{total_reg}</div>
              <div class="result-stat-label">Total Registered</div>
            </div>
          </div>
          <div class="section-title">Students Present</div>
          <div class="chips-wrap" style="margin-bottom:20px;">{chips_html}</div>
          <div>{dl_html}</div>
        </div>"""

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <meta name="description" content="AI-powered face recognition attendance system for classrooms."/>
  <title>Smart Attendance System</title>
  <style>{_PAGE_STYLE}</style>
</head>
<body>

  <header class="header">
    <div class="logo">
      <div class="logo-icon">🎓</div>
      Smart Attendance
    </div>
    <span class="badge">AI Powered</span>
  </header>

  <div class="container">
    {stats_html}
    {alert_html}

    <div class="section-title">Actions</div>

    <div class="grid-2">

      <!-- Register Student -->
      <div class="card">
        <div class="card-header">
          <div class="card-icon icon-blue">👤</div>
          <div>
            <div class="card-title">Register Student</div>
            <div class="card-subtitle">Add a new student with face images</div>
          </div>
        </div>
        <form method="POST" action="/register" enctype="multipart/form-data" id="register-form">
          <div class="form-group">
            <label for="reg-name">Full Name</label>
            <input type="text" id="reg-name" name="name" placeholder="e.g. Abdullah Jamil" required/>
          </div>
          <div class="form-group">
            <label for="reg-roll">Roll Number</label>
            <input type="text" id="reg-roll" name="roll" placeholder="e.g. 2023-CS-01" required/>
          </div>
          <div class="form-group">
            <label>Face Images (5–10 photos)</label>
            <div class="file-drop">
              <input type="file" name="student_images" multiple accept="image/*" required/>
              <div class="file-drop-icon">📸</div>
              <div class="file-drop-text">Click or drag &amp; drop images here</div>
              <div class="file-drop-hint">JPG, PNG, BMP or WebP · Min 5 images recommended</div>
              <div class="file-selected" style="display:none;"></div>
            </div>
          </div>
          <button type="submit" class="btn btn-primary">👤 Register Student</button>
          <div class="spinner-wrap">
            <div class="spinner"></div>
            Processing face embeddings…
          </div>
        </form>
      </div>

      <!-- Take Attendance -->
      <div class="card">
        <div class="card-header">
          <div class="card-icon icon-purple">📷</div>
          <div>
            <div class="card-title">Take Attendance</div>
            <div class="card-subtitle">Upload a classroom or group photo</div>
          </div>
        </div>
        <form method="POST" action="/attendance" enctype="multipart/form-data" id="attendance-form">
          <div class="form-group" style="margin-top:8px;">
            <label>Classroom / Group Photo</label>
            <div class="file-drop" style="min-height: 160px; display:flex; flex-direction:column; justify-content:center;">
              <input type="file" name="attendance_image" accept="image/*" required/>
              <div class="file-drop-icon">🏫</div>
              <div class="file-drop-text">Click or drag &amp; drop the classroom photo</div>
              <div class="file-drop-hint">The system will detect and recognize all student faces</div>
              <div class="file-selected" style="display:none;"></div>
            </div>
          </div>
          <button type="submit" class="btn btn-success" style="margin-top:16px;">✅ Process Attendance</button>
          <div class="spinner-wrap">
            <div class="spinner"></div>
            Detecting and recognizing faces…
          </div>
        </form>
      </div>

    </div>

    <!-- Attendance Result -->
    {result_html}

    <!-- Registered Students -->
    <div class="card card-full">
      <div class="card-header">
        <div class="card-icon icon-green">📋</div>
        <div>
          <div class="card-title">Registered Students</div>
          <div class="card-subtitle">{total_students} student{'s' if total_students != 1 else ''} in the database</div>
        </div>
      </div>
      {table_html}
    </div>

  </div>

  <script>{_PAGE_SCRIPT}</script>
</body>
</html>"""


# ─────────────────────────────  FLASK APP  ───────────────────────────────────

def create_app() -> Flask:
    app = Flask(__name__)

    dataset_dir = PROJECT_ROOT / "dataset"
    embeddings_path = PROJECT_ROOT / "embeddings" / "student_embeddings.pkl"
    input_uploads_dir = PROJECT_ROOT / "input" / "web_uploads"
    output_dir = PROJECT_ROOT / "output"

    _ensure_dir(dataset_dir)
    _ensure_dir(input_uploads_dir)
    _ensure_dir(output_dir)

    @app.get("/")
    def index():
        students = _load_students(embeddings_path)
        return _render_index(students=students)

    @app.post("/register")
    def register():
        name = (request.form.get("name") or "").strip()
        roll = (request.form.get("roll") or "").strip()
        files = request.files.getlist("student_images")

        if not name or not roll:
            students = _load_students(embeddings_path)
            return _render_index(students=students, message="Name and roll number are required.", msg_type="error")

        folder_name = secure_filename(f"{roll}_{name}")
        student_folder = dataset_dir / folder_name
        _ensure_dir(student_folder)

        saved_paths: List[str] = []
        for f in files:
            if not f or not f.filename:
                continue
            if not _allowed_file(f.filename):
                continue
            filename = secure_filename(f.filename)
            out_path = student_folder / filename
            f.save(str(out_path))
            saved_paths.append(str(out_path))

        if len(saved_paths) == 0:
            students = _load_students(embeddings_path)
            return _render_index(students=students, message="No valid images uploaded. Use JPG/PNG/BMP/WebP.", msg_type="error")

        registration = StudentRegistration(
            dataset_path=str(dataset_dir),
            embeddings_path=str(embeddings_path),
            detection_method="auto",
            embedding_method="auto",
        )

        ok = registration.register_student(student_name=name, image_paths=saved_paths, roll_number=roll)
        if ok:
            registration.save_database()
            msg = f"Successfully registered {name} (Roll: {roll}) with {len(saved_paths)} image(s)."
            msg_type = "success"
        else:
            msg = f"Could not register {name} — no face detected. Try clearer, well-lit face images."
            msg_type = "error"

        students = _load_students(embeddings_path)
        return _render_index(students=students, message=msg, msg_type=msg_type)

    @app.post("/attendance")
    def attendance():
        f = request.files.get("attendance_image")
        if not f or not f.filename:
            students = _load_students(embeddings_path)
            return _render_index(students=students, message="Please upload a classroom photo.", msg_type="error")

        if not _allowed_file(f.filename):
            students = _load_students(embeddings_path)
            return _render_index(students=students, message="Invalid file type. Use JPG/PNG/BMP/WebP.", msg_type="error")

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = secure_filename(f"attendance_{ts}_{f.filename}")
        attendance_path = input_uploads_dir / filename
        f.save(str(attendance_path))

        recognizer = FaceRecognizer(
            embeddings_path=str(embeddings_path),
            detection_method="auto",
            embedding_method="auto",
            threshold=None,
        )

        image = load_image(str(attendance_path))
        results = recognizer.recognize_all_faces(image)

        present_names: Set[str] = set()
        for r in results:
            if r.get("name") and r["name"] != "Unknown":
                present_names.add(r["name"])

        db = load_embeddings(str(embeddings_path))
        all_students: List[Tuple[str, Optional[str]]] = []
        for student_name, record in db.items():
            if isinstance(record, dict) and "embeddings" in record:
                all_students.append((student_name, record.get("roll")))
            else:
                all_students.append((student_name, None))

        csv_name = f"attendance_web_{ts}.csv"
        csv_path = output_dir / csv_name
        with open(csv_path, "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=["roll", "name", "attendance", "timestamp", "source_image"])
            writer.writeheader()
            for student_name, roll in sorted(all_students, key=lambda x: (str(x[1] or ""), str(x[0]))):
                writer.writerow({
                    "roll": roll or "",
                    "name": student_name,
                    "attendance": 1 if student_name in present_names else 0,
                    "timestamp": ts,
                    "source_image": attendance_path.name,
                })

        annotated_name = f"annotated_web_{ts}.jpg"
        annotated_path = output_dir / annotated_name
        recognizer.visualize_recognition(image, results, str(annotated_path))

        roll_map: Dict[str, Optional[str]] = {name: roll for name, roll in all_students}
        recognized = [
            {"name": name, "roll": roll_map.get(name) or ""}
            for name in sorted(present_names)
        ]

        students = _load_students(embeddings_path)
        return _render_index(
            students=students,
            message=f"Attendance processed — {len(recognized)} student(s) recognized.",
            msg_type="success",
            attendance_result={
                "recognized": recognized,
                "total_registered": len(all_students),
                "csv_link": url_for("download_output", filename=csv_name),
                "annotated_link": url_for("download_output", filename=annotated_name),
            },
        )

    @app.get("/output/<path:filename>")
    def download_output(filename: str):
        return send_from_directory(str(output_dir), filename, as_attachment=True)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False)
