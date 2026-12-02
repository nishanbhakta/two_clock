"""
pack_colab.py — Create a clean zip archive of the project for Google Colab upload.

Excludes caches, virtual environments, generated inputs, and existing zip files
so the uploaded bundle is lightweight and unpacks cleanly into:
    /content/drafts-on-two-clocks/

Usage:
    python pack_colab.py
    python pack_colab.py --out dist/drafts-on-two-clocks.zip
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

EXCLUDE_DIRS = {
    "__pycache__",
    ".git",
    ".venv",
    "venv",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".vscode",
    ".idea",
    "dist",
    ".cache",
    "huggingface",
}

EXCLUDE_FILES = {
    "public-inputs.json",
    "Thumbs.db",
    ".DS_Store",
}

EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".zip"}


def should_include(rel_path: Path) -> bool:
    for part in rel_path.parts[:-1]:
        if part in EXCLUDE_DIRS:
            return False
    name = rel_path.name
    if name in EXCLUDE_DIRS or name in EXCLUDE_FILES:
        return False
    if rel_path.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    return True


def build_bundle(output_path: Path, top_folder: str = "drafts-on-two-clocks") -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    files_added = 0

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if not should_include(rel):
                continue
            arcname = Path(top_folder) / rel
            zf.write(path, arcname=arcname.as_posix())
            files_added += 1

    return files_added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "dist" / "drafts-on-two-clocks.zip",
        help="Output zip path (default: dist/drafts-on-two-clocks.zip)",
    )
    args = parser.parse_args()

    count = build_bundle(args.out)
    size_kb = args.out.stat().st_size / 1024.0
    print(f"Created {args.out} ({count} files, {size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
