"""
Privacy-Guarded DVC Helper for ATFlower (Independent ON/OFF/AUTO Toggle + DagsHub Auth).

STRICT DATA PRIVACY RULE (Zero Flower Photos & Zero Labels on DagsHub):
  - `validate_dvc_no_dataset_leak()` scans `dvc.yaml` and all `*.dvc` files before ANY
    `dvc push` and raises `RuntimeError` if any tracked output references raw/prepared
    flower images, Label Studio `.txt` label files, `hailo_calib/`, preview grids, or `.tar` bundles.
  - DVC Remote on DagsHub stores ONLY trained model weights, `.onnx`/`.hef` exports, and
    non-photo reports/manifests. All flower images & labels remain strictly on Restricted Google Drive.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from atflower.config import DvcConfig
from atflower.logging_utils import get_logger
from atflower.naming import get_colab_or_env

logger = get_logger(__name__)

_FORBIDDEN_DVC_OUT_PATTERNS = (
    "data/processed",
    "01_raw_processed",
    "data/prepared/images",
    "data/prepared/labels",
    "data/prepared/hailo_calib",
    "hailo_calib",
    "augment_preview_grid",
    "train_batch",
    "val_batch",
    "atflower_prepared_bundle",
)

_FORBIDDEN_DVC_OUT_EXTS = (
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".txt",
    ".tar",
    ".zip",
)


def _parse_dvc_mode(raw: str | None) -> str | None:
    if raw is None:
        return None
    v = raw.strip().lower()
    if v in ("off", "false", "0", "no", "disabled"):
        return "off"
    if v in ("on", "true", "1", "yes", "enabled"):
        return "on"
    if v == "auto":
        return "auto"
    return None


@dataclass(frozen=True)
class ResolvedDvcConfig:
    enabled: bool
    mode: str
    remote_name: str
    remote_url: str
    username: str
    has_token: bool
    auto_pull: bool
    auto_push: bool
    block_dataset_media_push: bool
    reason: str
    token: str = ""


def resolve_dvc_config(
    dvc_cfg: DvcConfig,
    explicit_mode: str | None = None,
    explicit_auto_push: bool | None = None,
) -> ResolvedDvcConfig:
    """Resolve independent DVC toggle (`off` | `on` | `auto`) and DagsHub credentials from Env/Secrets."""
    mode = _parse_dvc_mode(explicit_mode) or dvc_cfg.mode
    if mode == "auto":
        env_raw, _ = get_colab_or_env(("ENABLE_DVC", "ATFLOWER_ENABLE_DVC"))
        parsed = _parse_dvc_mode(env_raw)
        mode = parsed if parsed in ("on", "off") else "off"

    remote_url, _ = get_colab_or_env(("DVC_REMOTE_URL",), default=dvc_cfg.remote_url)
    username, _ = get_colab_or_env(("DAGSHUB_USERNAME", "MLFLOW_TRACKING_USERNAME"), default="SatangThevalue")
    token, _ = get_colab_or_env(("DAGSHUB_TOKEN", "MLFLOW_TRACKING_PASSWORD"))

    auto_push_env, _ = get_colab_or_env(("DVC_AUTO_PUSH",))
    if explicit_auto_push is not None:
        auto_push = bool(explicit_auto_push)
    elif auto_push_env:
        auto_push = _parse_dvc_mode(auto_push_env) == "on"
    else:
        auto_push = dvc_cfg.auto_push

    if mode != "on":
        return ResolvedDvcConfig(
            enabled=False,
            mode=mode,
            remote_name=dvc_cfg.remote_name,
            remote_url=remote_url,
            username=username,
            has_token=bool(token),
            auto_pull=False,
            auto_push=False,
            block_dataset_media_push=dvc_cfg.block_dataset_media_push,
            reason="DVC disabled (mode='off' or ENABLE_DVC not enabled).",
        )

    return ResolvedDvcConfig(
        enabled=True,
        mode="on",
        remote_name=dvc_cfg.remote_name,
        remote_url=remote_url,
        username=username,
        has_token=bool(token),
        auto_pull=dvc_cfg.auto_pull,
        auto_push=auto_push,
        block_dataset_media_push=dvc_cfg.block_dataset_media_push,
        reason=f"DVC enabled -> remote '{dvc_cfg.remote_name}' ({remote_url}) [ZERO images/labels policy].",
        token=token,
    )


def _extract_out_paths(raw_outs: object) -> list[str]:
    paths: list[str] = []
    if isinstance(raw_outs, list):
        for item in raw_outs:
            if isinstance(item, str):
                paths.append(item)
            elif isinstance(item, dict):
                if "path" in item:
                    paths.append(str(item["path"]))
                else:
                    for k in item:
                        paths.append(str(k))
    return paths


def _check_out_path_forbidden(path_str: str) -> str | None:
    norm = path_str.replace("\\", "/").strip().lower()
    if norm in ("data", "data/", "data/prepared", "data/prepared/"):
        return f"Broad dataset directory '{path_str}' would include flower images & labels"
    for pat in _FORBIDDEN_DVC_OUT_PATTERNS:
        if pat in norm:
            return f"Forbidden dataset/media path '{path_str}' (matched '{pat}')"
    for ext in _FORBIDDEN_DVC_OUT_EXTS:
        if norm.endswith(ext):
            return f"Forbidden media/label extension in DVC out '{path_str}' ({ext})"
    # Check segment names like `/images/` or `/labels/`
    segments = [s for s in norm.split("/") if s]
    if any(s in ("images", "labels") for s in segments):
        return f"Forbidden images/labels folder in DVC out '{path_str}'"
    return None


def validate_dvc_no_dataset_leak(repo_root: Path) -> list[str]:
    """
    Audit `dvc.yaml` and every `*.dvc` file to guarantee ZERO flower photos or label files
    can ever be cached or pushed to DagsHub DVC remote.
    Returns list of violation messages (empty == safe!).
    """
    root = repo_root.resolve()
    violations: list[str] = []

    dvc_yaml = root / "dvc.yaml"
    if dvc_yaml.exists():
        data = yaml.safe_load(dvc_yaml.read_text(encoding="utf-8")) or {}
        stages = data.get("stages") or {}
        if isinstance(stages, dict):
            for stage_name, stage_cfg in stages.items():
                if not isinstance(stage_cfg, dict):
                    continue
                for out_path in _extract_out_paths(stage_cfg.get("outs")):
                    reason = _check_out_path_forbidden(out_path)
                    if reason:
                        violations.append(f"[DVC_PRIVACY] dvc.yaml stage '{stage_name}': {reason}")

    for dvc_file in sorted(root.rglob("*.dvc")):
        if not dvc_file.is_file() or ".venv" in dvc_file.parts or ".git" in dvc_file.parts:
            continue
        data = yaml.safe_load(dvc_file.read_text(encoding="utf-8")) or {}
        for out_path in _extract_out_paths(data.get("outs")):
            reason = _check_out_path_forbidden(out_path)
            if reason:
                rel = dvc_file.relative_to(root).as_posix()
                violations.append(f"[DVC_PRIVACY] {rel}: {reason}")

    return violations


def configure_dvc_dagshub_auth(repo_root: Path, resolved: ResolvedDvcConfig) -> Path | None:
    """Write gitignored `.dvc/config.local` (`chmod 600`) with DagsHub auth (never touches tracked `.dvc/config`)."""
    if not resolved.enabled:
        return None
    if not resolved.token:
        logger.warning("[DVC] Missing DAGSHUB_TOKEN — skipping DagsHub auth write to .dvc/config.local.")
        return None

    dvc_dir = repo_root.resolve() / ".dvc"
    dvc_dir.mkdir(parents=True, exist_ok=True)
    local_cfg = dvc_dir / "config.local"
    content = (
        f"['remote \"{resolved.remote_name}\"']\n"
        f"    url = {resolved.remote_url}\n"
        f"    auth = basic\n"
        f"    user = {resolved.username}\n"
        f"    password = {resolved.token}\n"
    )
    local_cfg.write_text(content, encoding="utf-8")
    try:
        os.chmod(local_cfg, 0o600)
    except OSError:
        pass
    logger.info("[DVC] Configured private DagsHub auth -> %s (chmod 600, gitignored)", local_cfg)
    return local_cfg


def run_dvc_sync(
    repo_root: Path,
    resolved: ResolvedDvcConfig,
    action: str = "push",
) -> bool:
    """Safely execute `dvc pull` or `dvc push` only when enabled & after passing privacy audit."""
    if not resolved.enabled:
        logger.info("[DVC] %s (skipping '%s').", resolved.reason, action)
        return False

    if resolved.block_dataset_media_push:
        violations = validate_dvc_no_dataset_leak(repo_root)
        if violations:
            raise RuntimeError(
                "BLOCKED DVC operation — dataset images/labels detected in DVC outputs! "
                "DagsHub MUST NOT store flower photos or label files:\n  - "
                + "\n  - ".join(violations)
            )

    if not shutil.which("dvc"):
        logger.warning("[DVC] `dvc` CLI is not installed in this environment. Install with `pip install dvc`.")
        return False

    configure_dvc_dagshub_auth(repo_root, resolved)
    cmd = ["dvc", action]
    logger.info("[DVC] Running `%s` on %s...", " ".join(cmd), repo_root)
    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        logger.warning("[DVC] `%s` exited %d: %s", " ".join(cmd), proc.returncode, (proc.stderr or proc.stdout).strip())
        return False
    logger.info("[DVC] `%s` completed cleanly.", " ".join(cmd))
    return True
