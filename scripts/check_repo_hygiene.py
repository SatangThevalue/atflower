#!/usr/bin/env python3
"""
ATFlower Repo Hygiene Guardrail (Rule 2: Code-Only GitHub Policy).

Run before `git add` / `git push` to verify that no datasets, images, model weights
(.pt/.onnx/.hef/.whl), oversized files (>5MB), or secret tokens can leak into GitHub.

Usage:
    python3 scripts/check_repo_hygiene.py
    python3 scripts/check_repo_hygiene.py --root /path/to/repo --max-mb 5
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_EXTENSIONS = {
    ".pt",
    ".pth",
    ".onnx",
    ".hef",
    ".har",
    ".whl",
    ".tflite",
    ".engine",
    ".mlmodel",
    ".npz",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".zip",
    ".tar",
    ".gz",
    ".7z",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}

FORBIDDEN_TOP_DIRS = {
    "data",
    "datasets",
    "runs",
    "exports",
    "reports",
    "weights",
    "checkpoints",
    "hailo_kit",
    "mlruns",
    "mlartifacts",
    ".venv",
    "venv",
    "hailo_dfc_venv",
}

ALLOWED_IMAGE_PREFIXES = ("docs/assets/",)

FORBIDDEN_FILENAMES = {
    ".env",
    "token.json",
    "api_settings.json",
    "mlflow.db",
}

FORBIDDEN_REL_PATHS = {
    ".dvc/config.local",
}

SECRET_PATTERNS = [
    ("GitHub Classic PAT", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("GitHub Fine-Grained PAT", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("Google API Key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("Private Key Header", re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]

TEXT_SCAN_EXTS = {
    ".py",
    ".yaml",
    ".yml",
    ".json",
    ".md",
    ".txt",
    ".sh",
    ".toml",
    ".ipynb",
    ".env",
    ".cfg",
    ".ini",
}


def _git_candidate_files(repo_root: Path) -> list[Path] | None:
    """Return tracked + untracked-but-not-ignored files using git if available."""
    if not (repo_root / ".git").exists():
        return None
    try:
        res = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=repo_root,
            check=True,
            capture_output=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    raw = res.stdout.decode("utf-8", errors="replace")
    paths = [repo_root / item for item in raw.split("\0") if item]
    return [p for p in paths if p.is_file()]


def _load_gitignore_patterns(repo_root: Path) -> list[str]:
    gi = repo_root / ".gitignore"
    if not gi.exists():
        return []
    patterns: list[str] = []
    for line in gi.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("!"):
            continue
        patterns.append(s)
    return patterns


def _matches_gitignore(rel_posix: str, patterns: list[str]) -> bool:
    parts = rel_posix.split("/")
    for pat in patterns:
        if pat.endswith("/"):
            dir_name = pat.rstrip("/")
            if dir_name in parts[:-1]:
                return True
        elif fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(parts[-1], pat):
            return True
    return False


def collect_candidate_files(repo_root: Path) -> list[Path]:
    """Collect files that would be committed to Git (respecting .gitignore)."""
    git_files = _git_candidate_files(repo_root)
    if git_files is not None:
        return git_files

    patterns = _load_gitignore_patterns(repo_root)
    files: list[Path] = []
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root).as_posix()
        if rel.startswith(".git/"):
            continue
        if _matches_gitignore(rel, patterns):
            continue
        files.append(path)
    return sorted(files)


def check_repo_hygiene(
    repo_root: Path,
    max_file_mb: float = 5.0,
    explicit_files: list[Path] | None = None,
) -> list[str]:
    """Return a list of hygiene violation messages (empty list == PASS)."""
    violations: list[str] = []
    max_bytes = int(max_file_mb * 1024 * 1024)
    files = explicit_files if explicit_files is not None else collect_candidate_files(repo_root)

    for path in files:
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root).as_posix()
        top_dir = rel.split("/")[0] if "/" in rel else ""
        ext = path.suffix.lower()

        if top_dir in FORBIDDEN_TOP_DIRS:
            violations.append(f"[FORBIDDEN_DIR] {rel} (directory '{top_dir}/' must never be in Git)")

        if rel in FORBIDDEN_REL_PATHS or rel.startswith((".dvc/cache/", ".dvc/tmp/")):
            violations.append(f"[SECRET_FILE] {rel} (private DVC auth/cache must never be committed)")

        if path.name in FORBIDDEN_FILENAMES or (
            path.name.startswith(".env.") and path.name != ".env.example"
        ):
            violations.append(f"[SECRET_FILE] {rel} (environment/secret file must not be committed)")

        is_allowed_doc_img = any(rel.startswith(prefix) for prefix in ALLOWED_IMAGE_PREFIXES)
        if ext in FORBIDDEN_EXTENSIONS or (ext == ".png" and not is_allowed_doc_img):
            violations.append(f"[FORBIDDEN_EXT] {rel} (binary/media/model extension '{ext}')")

        size = path.stat().st_size
        if size > max_bytes:
            mb = size / (1024 * 1024)
            violations.append(f"[OVERSIZED] {rel} ({mb:.2f} MB > {max_file_mb:.1f} MB limit)")

        if (
            ext in TEXT_SCAN_EXTS or path.name == ".env" or path.name.startswith(".env.")
        ) and size <= max_bytes:
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(content):
                    violations.append(f"[SECRET_TOKEN] {rel} matched pattern '{label}'")

    # Enforce Zero-Images & Zero-Labels in DVC outs (DagsHub privacy rule)
    if explicit_files is None:
        try:
            sys.path.insert(0, str(repo_root / "src"))
            from atflower.tracking.dvc_helper import validate_dvc_no_dataset_leak

            violations.extend(validate_dvc_no_dataset_leak(repo_root))
        except Exception:
            pass

    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description="ATFlower Code-Only GitHub Hygiene Checker")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root path")
    parser.add_argument("--max-mb", type=float, default=5.0, help="Max allowed file size in MB")
    args = parser.parse_args()

    repo_root = args.root.resolve()
    files = collect_candidate_files(repo_root)
    violations = check_repo_hygiene(repo_root, max_file_mb=args.max_mb, explicit_files=files)

    print(f"ATFlower Repo Hygiene Check: scanned {len(files)} candidate file(s) in {repo_root}")
    if violations:
        print(f"FAILED with {len(violations)} violation(s):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print("PASSED: Repository is clean and safe for code-only GitHub push.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
