#!/usr/bin/env python3
"""Download and SHA-256 verify frozen SO-101 5V CN-2 Ping-Pong RL weights from HuggingFace Hub.

Usage:
  # Verify bundled or downloaded weights against MANIFEST.json
  so101-download-weights --verify

  # Download / refresh canonical weights from HuggingFace Hub (supports HF_ENDPOINT mirrors)
  so101-download-weights
  HF_ENDPOINT=https://hf-mirror.com so101-download-weights --force
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_HF_REPO = "yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "rl_v2" / "weights"

# Canonical files stored at the HF model repo root (with legacy stage fallbacks for resilience).
CANONICAL_FILES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("controller_v2.pt", ("controller_v2.pt", "ppo/cn2_v2_seed1/best.pt")),
    ("poly2_mapper.json", ("poly2_mapper.json", "vision_models/poly2_mapper.json")),
    ("estimator_v2.pt", ("estimator_v2.pt", "vision_models/estimator_v2.pt")),
    ("MANIFEST.json", ("MANIFEST.json",)),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_weights_dir(weights_dir: Path) -> tuple[bool, list[str]]:
    """Verify required weight artifacts and SHA-256 hashes recorded in MANIFEST.json."""
    errors: list[str] = []
    manifest_path = weights_dir / "MANIFEST.json"
    if not manifest_path.is_file():
        errors.append(f"Missing MANIFEST.json in {weights_dir}")
        for req in ("controller_v2.pt", "poly2_mapper.json"):
            if not (weights_dir / req).is_file():
                errors.append(f"Missing required artifact: {req}")
        return False, errors

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Invalid MANIFEST.json: {exc}"]

    files_spec: dict[str, Any] = manifest.get("files", {})
    if not isinstance(files_spec, dict) or not files_spec:
        return False, ["MANIFEST.json has no 'files' entries"]

    for fname, meta in files_spec.items():
        fpath = weights_dir / fname
        if not fpath.is_file():
            # Optional eval summaries only warn if missing; core weights must exist
            if fname in ("controller_v2.pt", "poly2_mapper.json", "estimator_v2.pt"):
                errors.append(f"Missing required file: {fname}")
            continue
        expected_sha = str(meta.get("sha256", "")).strip().lower()
        if expected_sha:
            actual_sha = sha256_file(fpath)
            if actual_sha != expected_sha:
                errors.append(f"SHA-256 mismatch for {fname}: expected {expected_sha[:12]}..., got {actual_sha[:12]}...")

    for req in ("controller_v2.pt", "poly2_mapper.json", "estimator_v2.pt"):
        if not (weights_dir / req).is_file():
            msg = f"Missing required file: {req}"
            if msg not in errors:
                errors.append(msg)

    return len(errors) == 0, errors


def _download_single_file(repo_id: str, remote_path: str, dest_path: Path, hf_endpoint: str) -> None:
    """Download one public file via huggingface_hub if installed, else stdlib urllib."""
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=repo_id,
            filename=remote_path,
            repo_type="model",
            endpoint=hf_endpoint,
        )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, dest_path)
        return
    except ImportError:
        pass

    base = hf_endpoint.rstrip("/")
    url = f"{base}/{repo_id}/resolve/main/{remote_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "pingpong-harness/0.8.0"})
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=45) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out)
        tmp_path.replace(dest_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def download_weights(
    dest_dir: Path = DEFAULT_WEIGHTS_DIR,
    repo_id: str = DEFAULT_HF_REPO,
    *,
    force: bool = False,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").strip() or "https://huggingface.co"

    for local_name, remote_candidates in CANONICAL_FILES:
        target = dest_dir / local_name
        if target.is_file() and not force:
            print(f"[WEIGHTS] Exists (skip, pass --force to refresh): {target}", flush=True)
            continue
        last_err: Exception | None = None
        downloaded = False
        for remote in remote_candidates:
            try:
                print(f"[WEIGHTS] Downloading {repo_id}/{remote} -> {target} ...", flush=True)
                _download_single_file(repo_id, remote, target, hf_endpoint)
                downloaded = True
                break
            except Exception as exc:
                last_err = exc
        if not downloaded:
            if local_name == "MANIFEST.json":
                print(f"[WEIGHTS] Optional MANIFEST.json not downloaded ({last_err})", flush=True)
            else:
                raise RuntimeError(f"Failed to download {local_name} from {repo_id}: {last_err}") from last_err

    return dest_dir


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download or verify SO-101 5V Ping-Pong RL weights from HuggingFace Hub.")
    p.add_argument("--dest", type=Path, default=DEFAULT_WEIGHTS_DIR, help="Destination weights directory (default: rl_v2/weights)")
    p.add_argument("--repo-id", default=DEFAULT_HF_REPO, help=f"HuggingFace model repo ID (default: {DEFAULT_HF_REPO})")
    p.add_argument("--verify", action="store_true", help="Only verify local files & SHA-256 against MANIFEST.json (no network)")
    p.add_argument("--force", action="store_true", help="Re-download files even if they already exist locally")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.verify:
        ok, errs = verify_weights_dir(args.dest)
        if ok:
            print(f"[WEIGHTS] PASS: {args.dest} verified against MANIFEST.json", flush=True)
            return 0
        print(f"[WEIGHTS] FAIL ({args.dest}):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    download_weights(args.dest, args.repo_id, force=args.force)
    ok, errs = verify_weights_dir(args.dest)
    if ok:
        print(f"[WEIGHTS] PASS: downloaded & verified in {args.dest}", flush=True)
        return 0
    print(f"[WEIGHTS] WARN: files downloaded to {args.dest}, verification reported:", file=sys.stderr)
    for e in errs:
        print(f"  - {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
