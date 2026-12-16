"""pdf_to_text.py - plain text of a PDF, page by page (read-only use of a downloaded manual).
Usage: python -I pdf_to_text.py <file.pdf> <out.txt>"""
import sys
from pathlib import Path
from pypdf import PdfReader

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
reader = PdfReader(str(src))
parts = []
for i, page in enumerate(reader.pages, 1):
    parts.append(f"\n\n===== page {i} =====\n" + (page.extract_text() or ""))
dst.write_text("".join(parts), encoding="utf-8")
print(f"{src.name}: {len(reader.pages)} pages -> {dst.name}")
