"""Download a diverse subset of 15-20 CUAD commercial contract PDFs into `data/`.

Source: The Atticus Project — CUAD v1 (Zenodo record 4595826).
Usage:
    python scripts/download_cuad.py --count 18
"""

import argparse
from pathlib import Path
import tempfile
import zipfile

import pymupdf
import requests

CUAD_ZIP_URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1"


def _has_extractable_text(pdf_bytes: bytes, min_chars: int = 500) -> bool:
    """Return True if the PDF contains machine-readable text (not scan-only)."""
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            total = 0
            for page in doc:
                total += len(page.get_text("text").strip())
                if total >= min_chars:
                    return True
    except Exception:
        return False
    return False


def download_cuad_pdfs(
    output_dir: Path,
    count: int = 18,
    keep_zip: bool = False,
) -> list[Path]:
    """Download CUAD_v1.zip and extract `count` text-extractable PDFs to `output_dir`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = (output_dir / "CUAD_v1.zip") if keep_zip else (Path(tmpdir) / "CUAD_v1.zip")

        if not zip_path.exists():
            print(f"Downloading CUAD_v1.zip from {CUAD_ZIP_URL} ...")
            with requests.get(CUAD_ZIP_URL, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("Content-Length", 0))
                downloaded = 0
                with open(zip_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total_bytes:
                                pct = (downloaded / total_bytes) * 100
                                print(
                                    f"\rDownloaded {downloaded / (1024 * 1024):.1f} MB ({pct:.0f}%)",
                                    end="",
                                    flush=True,
                                )
            print()

        saved_paths: list[Path] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            pdf_members = sorted(
                name
                for name in zf.namelist()
                if "full_contract_pdf/" in name and name.lower().endswith(".pdf")
            )
            if not pdf_members:
                raise RuntimeError("No PDFs found under full_contract_pdf/ in CUAD_v1.zip.")

            # Sample evenly across the sorted archive so different contract types are included
            step = max(1, len(pdf_members) // max(1, count * 2))
            candidates = pdf_members[::step] + [m for m in pdf_members if m not in pdf_members[::step]]

            for member in candidates:
                if len(saved_paths) >= count:
                    break
                pdf_bytes = zf.read(member)
                if not _has_extractable_text(pdf_bytes):
                    continue
                filename = Path(member).name
                dest = output_dir / filename
                dest.write_bytes(pdf_bytes)
                saved_paths.append(dest)
                print(f"[{len(saved_paths)}/{count}] Extracted {filename}")

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Download sample CUAD contract PDFs.")
    parser.add_argument("--output-dir", type=Path, default=Path("./data"))
    parser.add_argument("--count", type=int, default=18, help="Number of PDFs to extract (15-20 recommended).")
    parser.add_argument("--keep-zip", action="store_true", help="Keep CUAD_v1.zip inside output-dir.")
    args = parser.parse_args()

    paths = download_cuad_pdfs(
        output_dir=args.output_dir,
        count=args.count,
        keep_zip=args.keep_zip,
    )
    print(f"Done. Saved {len(paths)} PDF contracts to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
