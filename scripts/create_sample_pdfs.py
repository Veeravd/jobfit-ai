"""Dev-only helper to generate dummy test PDFs for JobFit AI (no real personal data).

Uses Pillow (optional dev tool, not required by app runtime) to render the
image-only scanned-style PDF.
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf(objects: list[bytes]) -> bytes:
    """Assemble a valid PDF 1.4 byte stream with exact xref offsets."""
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]

    for idx, obj in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{idx} 0 obj\n".encode("ascii"))
        buf.write(obj)
        buf.write(b"\nendobj\n")

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.write(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return buf.getvalue()


def create_dummy_resume_pdf(path: Path) -> None:
    lines = [
        ("Aarav Demo", 18, True),
        ("42 Sample Avenue, Anna Nagar, Chennai 600040", 10, False),
        ("Email: aarav.demo@example.com | Phone: +91 90000 00000", 10, False),
        ("", 10, False),
        ("SUMMARY", 12, True),
        ("Junior Python developer interested in backend APIs and data projects.", 10, False),
        ("Enjoys building practical applications for analytics and cloud platforms.", 10, False),
        ("", 8, False),
        ("SKILLS", 12, True),
        ("Languages: Python, SQL", 10, False),
        ("Frameworks & Tools: FastAPI, Streamlit, Pandas, Git, Docker, PostgreSQL", 10, False),
        ("Concepts: REST APIs, Machine Learning, Data Cleaning, Testing", 10, False),
        ("", 8, False),
        ("PROJECTS", 12, True),
        ("Expense Tracker API (Python, FastAPI, PostgreSQL)", 10, True),
        ("- Built REST API endpoints to store and summarize monthly expenses.", 10, False),
        ("- Wrote SQL queries for category totals and weekly spending reports.", 10, False),
        ("- Containerized the backend service with Docker and tracked code in Git.", 10, False),
        ("", 6, False),
        ("Student Marks Predictor (Python, Pandas, Machine Learning)", 10, True),
        ("- Cleaned CSV datasets with Pandas and evaluated simple regression models.", 10, False),
        ("- Created a Streamlit dashboard to display predictions clearly.", 10, False),
        ("", 8, False),
        ("EDUCATION", 12, True),
        ("B.E. Computer Science, Example College of Engineering, Chennai (2022-2026)", 10, False),
    ]

    cmds = ["BT"]
    y = 780
    for text, size, bold in lines:
        if not text:
            y -= size + 2
            continue
        font_name = "/F2" if bold else "/F1"
        cmds.append(f"{font_name} {size} Tf")
        cmds.append(f"1 0 0 1 50 {y} Tm")
        cmds.append(f"({_escape_pdf_text(text)}) Tj")
        y -= size + 7
    cmds.append("ET")
    stream = "\n".join(cmds).encode("latin-1")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> "
            b"/Contents 6 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
        + stream
        + b"\nendstream",
    ]
    path.write_bytes(_build_pdf(objects))


def create_empty_pdf(path: Path) -> None:
    stream = b""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
        + stream
        + b"\nendstream",
    ]
    path.write_bytes(_build_pdf(objects))


def create_scanned_resume_pdf(path: Path) -> None:
    width, height = 1190, 1684
    img = Image.new("RGB", (width, height), color=(248, 248, 244))
    draw = ImageDraw.Draw(img)

    try:
        title_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 44)
        body_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    except OSError:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()

    draw.text((90, 110), "AARAV DEMO (SCANNED SAMPLE)", fill=(35, 35, 35), font=title_font)
    lines = [
        "Email: aarav.demo@example.com | Phone: +91 90000 00000",
        "Chennai, India",
        "",
        "SKILLS",
        "Python, SQL, FastAPI, Git, Docker, PostgreSQL",
        "",
        "NOTE",
        "This page is an embedded image with NO selectable text layer.",
        "It simulates a phone-scanned resume PDF for error-handling tests.",
    ]
    y = 210
    for line in lines:
        draw.text((90, y), line, fill=(50, 50, 50), font=body_font)
        y += 50

    jpeg_buf = io.BytesIO()
    img.save(jpeg_buf, format="JPEG", quality=85)
    jpeg_bytes = jpeg_buf.getvalue()

    content = b"q\n595 0 0 842 0 0 cm\n/Im0 Do\nQ\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /XObject << /Im0 4 0 R >> >> "
            b"/Contents 5 0 R >>"
        ),
        (
            f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
            f"/Length {len(jpeg_bytes)} >>\nstream\n"
        ).encode("ascii")
        + jpeg_bytes
        + b"\nendstream",
        f"<< /Length {len(content)} >>\nstream\n".encode("ascii")
        + content
        + b"\nendstream",
    ]
    path.write_bytes(_build_pdf(objects))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    create_dummy_resume_pdf(OUT_DIR / "dummy_resume.pdf")
    create_empty_pdf(OUT_DIR / "empty_resume.pdf")
    create_scanned_resume_pdf(OUT_DIR / "scanned_resume.pdf")
    print(f"Created 3 sample PDFs in {OUT_DIR}")


if __name__ == "__main__":
    main()
