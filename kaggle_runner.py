from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


KAGGLE_API_BASE = "https://api.kaggle.com/v1"
REPO_ROOT = Path(__file__).resolve().parent


@dataclass
class KaggleKernelSpec:
    owner: str
    slug: str
    title: str
    enable_gpu: bool = True
    enable_tpu: bool = False
    enable_internet: bool = False
    is_private: bool = True
    kernel_type: str = "script"
    machine_shape: str = "NvidiaTeslaT4"
    dataset_data_sources: tuple[str, ...] = ()

    @property
    def full_ref(self) -> str:
        return f"{self.owner}/{self.slug}"


def wrap_script_as_notebook(script_text: str) -> str:
    """Wrap a standalone Python training script inside a clean single-cell .ipynb JSON."""
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": script_text,
            }
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    return json.dumps(nb)


def collect_repo_sources(repo_root: Path = REPO_ROOT) -> list[tuple[str, bytes]]:
    """Collect craton_v2 Python source files deterministically for self-contained Kaggle execution."""
    pkg_dir = repo_root / "craton_v2"
    if not pkg_dir.exists():
        raise FileNotFoundError(f"craton_v2 directory not found at {pkg_dir}")

    entries: list[tuple[str, bytes]] = []
    for path in sorted(pkg_dir.rglob("*.py")):
        rel = path.relative_to(repo_root).as_posix()
        if "/__pycache__/" in rel or rel.endswith(".pyc"):
            continue
        entries.append((rel, path.read_bytes()))
    return entries


def build_craton_bundle_b64(repo_root: Path = REPO_ROOT) -> str:
    """Create a deterministic base64-encoded tar.gz containing craton_v2/*.py."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for rel_path, data in collect_repo_sources(repo_root):
            ti = tarfile.TarInfo(name=rel_path)
            ti.size = len(data)
            ti.mode = 0o644
            ti.mtime = 0
            tar.addfile(ti, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_kaggle_kernel_script(
    *,
    repo_root: Path = REPO_ROOT,
    run_id: str = "craton_v2_gpu_run",
    seed: int = 42,
    d_model: int = 256,
    n_heads: int = 8,
    n_layers: int = 6,
    symplectic_steps: int = 6,
    max_seq_len: int = 320,
    generations: int = 16,
    steps_per_gen: int = 300,
    batch_size: int = 32,
    pool_size: int = 1024,
    lr: float = 1.5e-3,
    amp: str = "auto",
    grad_checkpoint: bool = True,
    heldout_size: int = 48,
    ext_per_suite: int = 24,
    ext_eval_interval: int = 4,
) -> str:
    """Render a self-contained single-file Python script bundling craton_v2 and trainer."""
    bundle_b64 = build_craton_bundle_b64(repo_root)
    trainer_src = (repo_root / "train_craton_v2_kaggle.py").read_text(encoding="utf-8")

    # Configure environment defaults cleanly before trainer executes
    env_defaults = {
        "CRATON_RUN_ID": str(run_id),
        "CRATON_SEED": str(seed),
        "CRATON_D_MODEL": str(d_model),
        "CRATON_N_HEADS": str(n_heads),
        "CRATON_N_LAYERS": str(n_layers),
        "CRATON_SYMPLECTIC_STEPS": str(symplectic_steps),
        "CRATON_MAX_SEQ_LEN": str(max_seq_len),
        "CRATON_GENERATIONS": str(generations),
        "CRATON_STEPS_PER_GEN": str(steps_per_gen),
        "CRATON_BATCH_SIZE": str(batch_size),
        "CRATON_POOL_SIZE": str(pool_size),
        "CRATON_LR": str(lr),
        "CRATON_AMP": str(amp),
        "CRATON_GRAD_CHECKPOINT": "1" if grad_checkpoint else "0",
        "CRATON_HELDOUT_SIZE": str(heldout_size),
        "CRATON_EXT_PER_SUITE": str(ext_per_suite),
        "CRATON_EXT_EVAL_INTERVAL": str(ext_eval_interval),
    }

    future_lines: list[str] = []
    body_lines: list[str] = []
    for line in trainer_src.splitlines():
        stripped = line.strip()
        if stripped.startswith("from __future__ import "):
            if stripped not in future_lines:
                future_lines.append(stripped)
        else:
            body_lines.append(line)
    future_block = "\n".join(future_lines) + ("\n\n" if future_lines else "")
    trainer_body = "\n".join(body_lines).lstrip("\n") + "\n"

    bootstrap = f"""# Auto-generated self-contained Craton v2 Kaggle GPU runner
{future_block}import base64 as _b64
import io as _io
import os as _os
import sys as _sys
import tarfile as _tarfile
import tempfile as _tempfile
from pathlib import Path as _Path

_CRATON_ENV = {json.dumps(env_defaults, indent=4)}
for _k, _v in _CRATON_ENV.items():
    _os.environ.setdefault(_k, _v)

_SRC_ROOT = _Path(_tempfile.gettempdir()) / "_craton_src"
_SRC_ROOT.mkdir(parents=True, exist_ok=True)
_BUNDLE_B64 = {json.dumps(bundle_b64)}
with _tarfile.open(fileobj=_io.BytesIO(_b64.b64decode(_BUNDLE_B64)), mode="r:gz") as _tf:
    if _sys.version_info >= (3, 12):
        _tf.extractall(_SRC_ROOT, filter="data")
    else:
        _tf.extractall(_SRC_ROOT)
if str(_SRC_ROOT.resolve()) not in _sys.path:
    _sys.path.insert(0, str(_SRC_ROOT.resolve()))

"""
    return bootstrap + trainer_body


def stage_kernel_bundle(
    stage_dir: str | Path,
    spec: KaggleKernelSpec,
    script_text: str,
) -> dict[str, Path]:
    """Write self-contained Kaggle entry file and kernel-metadata.json to stage_dir."""
    out = Path(stage_dir)
    out.mkdir(parents=True, exist_ok=True)
    is_nb = spec.kernel_type == "notebook"
    entry_path = out / ("craton_v2_kaggle_entry.ipynb" if is_nb else "craton_v2_kaggle_entry.py")
    meta_path = out / "kernel-metadata.json"

    body = wrap_script_as_notebook(script_text) if is_nb else script_text
    entry_path.write_text(body, encoding="utf-8")
    meta = {
        "id": spec.full_ref,
        "title": spec.title,
        "code_file": entry_path.name,
        "language": "python",
        "kernel_type": spec.kernel_type,
        "is_private": spec.is_private,
        "enable_gpu": spec.enable_gpu,
        "enable_tpu": spec.enable_tpu,
        "enable_internet": spec.enable_internet,
        "machine_shape": spec.machine_shape,
        "docker_image_pinning_type": "latest",
        "dataset_sources": list(spec.dataset_data_sources),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"entry_script": entry_path, "metadata": meta_path}


class KaggleApiClient:
    """Zero-dependency Kaggle v1 REST/RPC client authenticated via KAGGLE_API_TOKEN."""

    def __init__(self, token: str | None = None, base_url: str = KAGGLE_API_BASE):
        self.token = token if token is not None else os.environ.get("KAGGLE_API_TOKEN", "")
        if not self.token:
            raise RuntimeError("KAGGLE_API_TOKEN is missing from the environment.")
        self.base_url = base_url.rstrip("/")

    def _request_json(
        self,
        method: str,
        path: str,
        query: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        timeout: int = 30,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
        }
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "ignore")
            raise RuntimeError(f"Kaggle API {method} {path} failed HTTP {e.code}: {err_body}") from e

    def who_am_i(self) -> dict[str, Any]:
        return self._request_json("GET", "/hello")

    def push_kernel(self, spec: KaggleKernelSpec, script_text: str) -> dict[str, Any]:
        text_payload = wrap_script_as_notebook(script_text) if spec.kernel_type == "notebook" else script_text
        payload: dict[str, Any] = {
            "slug": spec.full_ref,
            "newTitle": spec.title,
            "text": text_payload,
            "language": "python",
            "kernelType": spec.kernel_type,
            "isPrivate": spec.is_private,
            "enableGpu": spec.enable_gpu,
            "enableTpu": spec.enable_tpu,
            "enableInternet": spec.enable_internet,
            "machineShape": spec.machine_shape,
            "dockerImagePinningType": "latest",
            "kernelExecutionType": "SAVE_AND_RUN_ALL",
            "datasetDataSources": list(spec.dataset_data_sources),
        }
        return self._request_json("POST", "/kernels/push", body=payload, timeout=60)

    def delete_kernel(self, owner: str, slug: str) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/kernels.KernelsApiService/DeleteKernel",
            body={"userName": owner, "kernelSlug": slug},
            timeout=30,
        )

    def kernel_status(self, owner: str, slug: str) -> dict[str, Any]:
        return self._request_json(
            "GET",
            "/kernels/status",
            query={"userName": owner, "kernelSlug": slug},
        )

    def kernel_output(self, owner: str, slug: str) -> dict[str, Any]:
        all_files: list[dict[str, Any]] = []
        logs: list[str] = []
        page_token: str | None = None
        while True:
            q: dict[str, str] = {"userName": owner, "kernelSlug": slug}
            if page_token:
                q["pageToken"] = page_token
            res = self._request_json("GET", "/kernels/output", query=q, timeout=30)
            if res.get("log") and not logs:
                logs.append(str(res["log"]))
            elif res.get("logNullable") and not logs:
                logs.append(str(res["logNullable"]))
            all_files.extend(res.get("files", []))
            next_tok = res.get("nextPageToken") or res.get("nextPageTokenNullable")
            if not next_tok:
                break
            page_token = str(next_tok)
        return {"log": "\n".join(logs), "files": all_files}

    def wait_for_kernel(
        self,
        owner: str,
        slug: str,
        poll_interval: int = 15,
        timeout: int = 3600,
    ) -> dict[str, Any]:
        deadline = time.time() + timeout
        last_status = ""
        while time.time() < deadline:
            res = self.kernel_status(owner, slug)
            status = str(res.get("status", "")).lower()
            if status != last_status:
                print(f"[kaggle_runner] {owner}/{slug} status={status}")
                last_status = status
            if status in ("complete", "completed"):
                return res
            if status in ("error", "failed", "cancelacknowledged", "cancelled"):
                msg = res.get("failureMessage") or ""
                raise RuntimeError(f"Kaggle kernel {owner}/{slug} terminated with status={status}: {msg}")
            time.sleep(max(2, poll_interval))
        raise TimeoutError(f"Timed out waiting for Kaggle kernel {owner}/{slug} after {timeout}s")

    def download_outputs(self, owner: str, slug: str, dest_dir: str | Path) -> dict[str, Any]:
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = self.kernel_output(owner, slug)

        raw_log = out.get("log", "")
        if raw_log:
            log_path = out_dir / "kaggle_run.log"
            try:
                parsed = json.loads(raw_log)
                formatted = "".join(
                    f"[{item.get('stream_name', 'out')}] {item.get('data', '')}"
                    for item in parsed
                    if isinstance(item, dict)
                )
                log_path.write_text(formatted or raw_log, encoding="utf-8")
            except Exception:
                log_path.write_text(raw_log, encoding="utf-8")

        downloaded: list[str] = []
        for f in out.get("files", []):
            fname = f.get("fileName") or f.get("fileNameNullable")
            furl = f.get("url") or f.get("urlNullable")
            if not fname or not furl:
                continue
            target = (out_dir / fname).resolve()
            if not str(target).startswith(str(out_dir.resolve())):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Never attach Bearer token to external signed CDN/GCS links
            req = urllib.request.Request(str(furl))
            with urllib.request.urlopen(req, timeout=120) as resp:
                target.write_bytes(resp.read())
            downloaded.append(fname)

        return {"output_dir": str(out_dir), "downloaded_files": downloaded, "has_log": bool(raw_log)}


def parse_cli(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Automated Kaggle GPU runner for Craton v2.")
    sub = p.add_subparsers(dest="command", required=True)

    def add_build_args(sp: argparse.ArgumentParser):
        sp.add_argument("--owner", default="", help="Kaggle username (defaults to authenticated user)")
        sp.add_argument("--slug", default="craton-v2-math-gpu")
        sp.add_argument("--title", default="Craton v2 Math Mega-Brain GPU")
        sp.add_argument("--kernel-type", choices=("notebook", "script"), default="notebook")
        sp.add_argument("--machine-shape", default="NvidiaTeslaT4")
        sp.add_argument("--internet", action="store_true", default=False)
        sp.add_argument("--run-id", default="craton_v2_kaggle_gpu")
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--d-model", type=int, default=256)
        sp.add_argument("--n-heads", type=int, default=8)
        sp.add_argument("--n-layers", type=int, default=6)
        sp.add_argument("--symplectic-steps", type=int, default=6)
        sp.add_argument("--max-seq-len", type=int, default=320)
        sp.add_argument("--generations", type=int, default=16)
        sp.add_argument("--steps-per-gen", type=int, default=300)
        sp.add_argument("--batch-size", type=int, default=32)
        sp.add_argument("--pool-size", type=int, default=1024)
        sp.add_argument("--lr", type=float, default=1.5e-3)
        sp.add_argument("--amp", choices=("auto", "fp16", "bf16", "off"), default="auto")
        sp.add_argument("--grad-checkpoint", action="store_true", default=True)
        sp.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
        sp.add_argument("--heldout-size", type=int, default=48)
        sp.add_argument("--ext-per-suite", type=int, default=24)
        sp.add_argument("--ext-eval-interval", type=int, default=4)

    sub.add_parser("whoami", help="Verify KAGGLE_API_TOKEN and print authenticated Kaggle username")

    p_pkg = sub.add_parser("package", help="Stage self-contained Kaggle entry script and metadata")
    add_build_args(p_pkg)
    p_pkg.add_argument("--stage-dir", default="checkpoints/kaggle_stage")

    p_push = sub.add_parser("push", help="Package and push GPU kernel to Kaggle")
    add_build_args(p_push)
    p_push.add_argument("--stage-dir", default="")

    p_status = sub.add_parser("status", help="Check Kaggle kernel run status")
    p_status.add_argument("--owner", default="")
    p_status.add_argument("--slug", default="craton-v2-math-gpu")

    p_wait = sub.add_parser("wait", help="Poll Kaggle kernel until completion")
    p_wait.add_argument("--owner", default="")
    p_wait.add_argument("--slug", default="craton-v2-math-gpu")
    p_wait.add_argument("--poll-interval", type=int, default=15)
    p_wait.add_argument("--timeout", type=int, default=3600)

    p_dl = sub.add_parser("download", help="Download outputs & logs from Kaggle kernel")
    p_dl.add_argument("--owner", default="")
    p_dl.add_argument("--slug", default="craton-v2-math-gpu")
    p_dl.add_argument("--output-dir", default="checkpoints/kaggle_latest")

    p_del = sub.add_parser("delete", help="Delete a Kaggle kernel to clear a stuck queued slot")
    p_del.add_argument("--owner", default="")
    p_del.add_argument("--slug", required=True)

    p_run = sub.add_parser("run", help="End-to-end push -> wait -> download Kaggle GPU run")
    add_build_args(p_run)
    p_run.add_argument("--output-dir", default="checkpoints/kaggle_latest")
    p_run.add_argument("--poll-interval", type=int, default=15)
    p_run.add_argument("--timeout", type=int, default=3600)

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_cli(argv)
    if args.command == "package":
        owner = args.owner or os.environ.get("KAGGLE_USERNAME", "craton")
        spec = KaggleKernelSpec(
            owner=owner,
            slug=args.slug,
            title=args.title,
            enable_internet=args.internet,
            kernel_type=args.kernel_type,
            machine_shape=args.machine_shape,
        )
        script_text = build_kaggle_kernel_script(
            run_id=args.run_id,
            seed=args.seed,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            symplectic_steps=args.symplectic_steps,
            max_seq_len=args.max_seq_len,
            generations=args.generations,
            steps_per_gen=args.steps_per_gen,
            batch_size=args.batch_size,
            pool_size=args.pool_size,
            lr=args.lr,
            amp=args.amp,
            grad_checkpoint=args.grad_checkpoint,
            heldout_size=args.heldout_size,
            ext_per_suite=args.ext_per_suite,
            ext_eval_interval=args.ext_eval_interval,
        )
        paths = stage_kernel_bundle(args.stage_dir, spec, script_text)
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
        return 0

    client = KaggleApiClient()
    if args.command == "whoami":
        print(json.dumps(client.who_am_i(), indent=2))
        return 0

    owner = args.owner or client.who_am_i().get("userName", "")
    if not owner:
        raise RuntimeError("Could not determine Kaggle username from --owner or /hello.")

    if args.command == "status":
        print(json.dumps(client.kernel_status(owner, args.slug), indent=2))
        return 0
    if args.command == "wait":
        print(json.dumps(client.wait_for_kernel(owner, args.slug, args.poll_interval, args.timeout), indent=2))
        return 0
    if args.command == "download":
        print(json.dumps(client.download_outputs(owner, args.slug, args.output_dir), indent=2))
        return 0
    if args.command == "delete":
        print(json.dumps(client.delete_kernel(owner, args.slug), indent=2))
        return 0

    # push or run
    spec = KaggleKernelSpec(
        owner=owner,
        slug=args.slug,
        title=args.title,
        enable_internet=args.internet,
        kernel_type=args.kernel_type,
        machine_shape=args.machine_shape,
    )
    script_text = build_kaggle_kernel_script(
        run_id=args.run_id,
        seed=args.seed,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        symplectic_steps=args.symplectic_steps,
        max_seq_len=args.max_seq_len,
        generations=args.generations,
        steps_per_gen=args.steps_per_gen,
        batch_size=args.batch_size,
        pool_size=args.pool_size,
        lr=args.lr,
        amp=args.amp,
        grad_checkpoint=args.grad_checkpoint,
        heldout_size=args.heldout_size,
        ext_per_suite=args.ext_per_suite,
        ext_eval_interval=args.ext_eval_interval,
    )
    if getattr(args, "stage_dir", ""):
        stage_kernel_bundle(args.stage_dir, spec, script_text)
    push_res = client.push_kernel(spec, script_text)
    print("PUSH RESULT:", json.dumps(push_res, indent=2))
    if args.command == "push":
        return 0

    resolved_slug = args.slug
    ref_val = str(push_res.get("ref") or "").strip("/")
    if ref_val:
        resolved_slug = ref_val.split("/")[-1]

    status_res = client.wait_for_kernel(
        owner, resolved_slug, poll_interval=args.poll_interval, timeout=args.timeout
    )
    print("FINAL STATUS:", json.dumps(status_res, indent=2))
    dl_res = client.download_outputs(owner, resolved_slug, args.output_dir)
    print("DOWNLOADED OUTPUTS:", json.dumps(dl_res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
