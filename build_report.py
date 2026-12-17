import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "report_src.html"
PDF_PATH = ROOT / "report.pdf"


def find_browser():
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        shutil.which("msedge"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError("Chrome or Edge executable not found.")


def build_pdf():
    browser = find_browser()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--allow-file-access-from-files",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.resolve().as_uri(),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not PDF_PATH.exists():
        raise RuntimeError(f"PDF generation failed: {result.stderr}")
    print(f"Generated {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes) using {browser}")


if __name__ == "__main__":
    build_pdf()
