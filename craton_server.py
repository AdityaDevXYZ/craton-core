from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import asdict
from datetime import datetime, timezone
import hmac
import json
import logging
import os
from pathlib import Path
import random
import threading
import time
import uuid

from flask import Flask, Response, g, jsonify, render_template, request, stream_with_context
import torch

from craton_v2 import __version__
from craton_v2.bridge.cortex import (
    CratonCoreBackend,
    HybridNeuroSymbolicCortex,
    RuleGuidedPlannerBackend,
)
from craton_v2.code_world.tasks import CodeWorld
from craton_v2.code_world.verifier import SandboxedCodeVerifier
from craton_v2.core.models import CratonV2Config, CratonV2Model
from craton_v2.math_world.conjecture import AlgebraicOperator, ConjectureEngine
from craton_v2.math_world.curriculum import MathTask, MathWorld, OpenEndedMathCurriculum
from craton_v2.math_world.evolution import GodelSelfUpdater, LawGenome
from craton_v2.math_world.sleep import WakeSleepConsolidator
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier
from craton_v2.persistence import BrainStateStore


class _StructuredJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key in ("request_id", "method", "path", "status", "duration_ms", "remote_addr", "detail"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        return json.dumps(payload, default=str)


logger = logging.getLogger("craton.server")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(_StructuredJsonFormatter())
    logger.addHandler(_handler)
logger.setLevel(os.environ.get("CRATON_LOG_LEVEL", "INFO").upper())
logger.propagate = False


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, window_sec: float = 60.0):
        self.window_sec = window_sec
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(self.window_sec - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_EXECUTOR = ThreadPoolExecutor(max_workers=int(os.environ.get("CRATON_WORKERS", "4")))
_RATE_LIMITER = SlidingWindowRateLimiter(window_sec=60.0)


def _run_with_timeout(fn, timeout_sec: float):
    future = _EXECUTOR.submit(fn)
    return future.result(timeout=timeout_sec)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("CRATON_MAX_REQUEST_BYTES", str(64 * 1024)))
app.config["MAX_MESSAGE_CHARS"] = int(os.environ.get("CRATON_MAX_MESSAGE_CHARS", "4096"))
app.config["EXEC_TIMEOUT_SEC"] = float(os.environ.get("CRATON_EXEC_TIMEOUT_SEC", "30.0"))
app.config["EVOLVE_TIMEOUT_SEC"] = float(os.environ.get("CRATON_EVOLVE_TIMEOUT_SEC", "120.0"))
app.config["MAX_EVOLVE_STEPS"] = int(os.environ.get("CRATON_MAX_EVOLVE_STEPS", "200"))
app.config["RATE_LIMIT_PER_MIN"] = int(os.environ.get("CRATON_RATE_LIMIT_PER_MIN", "120"))
app.config["ADMIN_RATE_LIMIT_PER_MIN"] = int(os.environ.get("CRATON_ADMIN_RATE_LIMIT_PER_MIN", "20"))
app.config["ADMIN_TOKEN"] = os.environ.get("CRATON_ADMIN_TOKEN") or os.environ.get("CRATON_API_TOKEN") or ""
app.config["RATE_LIMITER"] = _RATE_LIMITER

ROOT_DIR = Path(__file__).resolve().parent
SHOOTOUT_PATH = ROOT_DIR / "craton_v2" / "experiments" / "latest_shootout.json"
TRANSFER_PATH = ROOT_DIR / "craton_v2" / "experiments" / "latest_cross_world_transfer.json"
KAGGLE_CARD_PATH = ROOT_DIR / "craton_v2" / "experiments" / "latest_kaggle_eval_card.json"
BRIDGE_EVAL_PATH = ROOT_DIR / "craton_v2" / "experiments" / "latest_bridge_eval.json"
CHECKPOINT_PATH = ROOT_DIR / "checkpoints" / "craton_v2_math.pt"
DEFAULT_STATE_DIR = ROOT_DIR / "checkpoints" / "brain_state"


def _extract_bearer_token() -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("X-Craton-Token", "").strip()


def _is_loopback(addr: str | None) -> bool:
    return addr in ("127.0.0.1", "::1", "localhost", None)


def _check_admin_access() -> tuple[bool, int, str]:
    """Fail-closed admin authorization using constant-time bearer comparison.

    - If ADMIN_TOKEN is configured: ALWAYS require matching Bearer / X-Craton-Token (401).
    - If ADMIN_TOKEN is unset: allow local loopback dev/test traffic only; block remote callers (403).
    """
    configured = str(app.config.get("ADMIN_TOKEN") or "")
    if configured:
        supplied = _extract_bearer_token()
        if not supplied or not hmac.compare_digest(supplied, configured):
            return False, 401, "Unauthorized: valid Bearer token required for admin endpoint."
        return True, 200, "ok"
    if not _is_loopback(request.remote_addr):
        return False, 403, "Forbidden: CRATON_ADMIN_TOKEN must be configured for non-loopback admin triggers."
    return True, 200, "ok"


@app.before_request
def _before_request():
    g.request_id = uuid.uuid4().hex[:12]
    g.start_time = time.monotonic()
    if request.path in ("/healthz", "/api/health"):
        return None
    limiter: SlidingWindowRateLimiter = app.config["RATE_LIMITER"]
    is_admin_path = request.path.startswith("/api/admin/")
    limit = int(app.config["ADMIN_RATE_LIMIT_PER_MIN"] if is_admin_path else app.config["RATE_LIMIT_PER_MIN"])
    client_key = f"{request.remote_addr or 'unknown'}:{'admin' if is_admin_path else 'public'}"
    allowed, retry_after = limiter.allow(client_key, limit)
    if not allowed:
        resp = jsonify({"error": "rate_limit_exceeded", "retry_after_sec": retry_after})
        resp.status_code = 429
        resp.headers["Retry-After"] = str(retry_after)
        return resp
    return None


@app.after_request
def _after_request(response):
    duration_ms = round((time.monotonic() - getattr(g, "start_time", time.monotonic())) * 1000.0, 2)
    req_id = getattr(g, "request_id", "")
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; "
        "style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    )
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = "camera=(), geolocation=(), microphone=()"
    logger.info(
        "http_request",
        extra={
            "request_id": req_id,
            "method": request.method,
            "path": request.path,
            "status": response.status_code,
            "duration_ms": duration_ms,
            "remote_addr": request.remote_addr,
        },
    )
    return response


@app.errorhandler(413)
def _err_too_large(_exc):
    return jsonify({"error": "payload_too_large", "max_bytes": app.config["MAX_CONTENT_LENGTH"]}), 413


@app.errorhandler(404)
def _err_not_found(_exc):
    return jsonify({"error": "not_found"}), 404


@app.errorhandler(500)
def _err_internal(_exc):
    return jsonify({"error": "internal_server_error"}), 500


class CratonRuntime:
    """In-process Craton v2 Math World, Code World, Hybrid Cortex & Persistent Store."""

    def __init__(self):
        self.tokenizer = MathCharTokenizer()
        self.verifier = SandboxedMathVerifier()
        self.code_world = CodeWorld(seed=42)
        self.code_verifier = SandboxedCodeVerifier()
        self.world = MathWorld(seed=42)
        self.curriculum = OpenEndedMathCurriculum(self.world, max_complexity=5, seed=42)
        self.sleep = WakeSleepConsolidator(vsa_dim=256, ewc_weight=6.0)
        self.conjecture = ConjectureEngine(seed=42)
        self.laws_proven: list[dict] = []
        self.updater = GodelSelfUpdater(self.tokenizer, self.verifier)
        self.genome = LawGenome()
        self.cfg = CratonV2Config(
            vocab_size=self.tokenizer.vocab_size,
            d_model=48,
            n_heads=4,
            n_layers=2,
            max_seq_len=224,
            symplectic_steps=4,
        )
        self.model = CratonV2Model(self.cfg)
        if CHECKPOINT_PATH.exists():
            try:
                self.model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True))
            except Exception:
                pass
        self.core_backend = CratonCoreBackend(self.model, self.tokenizer, label="craton_v2_core")
        self.planner_backend = RuleGuidedPlannerBackend()
        self.cortex = HybridNeuroSymbolicCortex(
            llm_backend=self.planner_backend,
            math_verifier=self.verifier,
            code_verifier=self.code_verifier,
            conjecture_engine=self.conjecture,
            sleep=self.sleep,
            godel_updater=self.updater,
        )
        self.heldout = [self.world.sample_task(f, c) for f in self.world.FAMILIES for c in (1, 2)]
        self._bootstrapped = False
        self._evolve_lock = threading.Lock()
        self.state_dir = Path(os.environ.get("CRATON_STATE_DIR") or str(DEFAULT_STATE_DIR))
        self.auto_persist = os.environ.get("CRATON_PERSIST", "0") == "1"
        self.store = BrainStateStore(self.state_dir)
        if self.auto_persist and self.store.exists():
            self.load_state()

    def configure_persistence(self, state_dir: str | Path, auto_persist: bool = True) -> dict:
        self.state_dir = Path(state_dir)
        self.auto_persist = bool(auto_persist)
        self.store = BrainStateStore(self.state_dir)
        if self.store.exists():
            return self.load_state()
        return {"restored": False, "state_dir": str(self.state_dir)}

    def persist_state(self) -> dict:
        return self.store.save(
            model=self.model,
            config_dict=asdict(self.cfg),
            sleep=self.sleep,
            curriculum=self.curriculum,
            updater=self.updater,
            laws_proven=self.laws_proven,
        )

    def load_state(self) -> dict:
        res = self.store.load(
            model=self.model,
            sleep=self.sleep,
            curriculum=self.curriculum,
            updater=self.updater,
        )
        if res.get("restored"):
            self.laws_proven = list(res.get("laws_proven", []))
            self._bootstrapped = self.updater.incumbent_report is not None
        return res

    def ensure_bootstrapped(self) -> None:
        if not self._bootstrapped:
            self.updater.try_promote(
                self.model,
                self.genome,
                self.heldout,
                library=self.sleep.library,
                sleep=self.sleep,
                use_conditioning=True,
                use_derivations=False,
            )
            self._bootstrapped = True

    @torch.no_grad()
    def infer(self, prompt: str, max_new_tokens: int = 48, conditioned: bool = True) -> tuple[str, float]:
        self.model.eval()
        eff_prompt = (
            self.sleep.format_conditioned_prompt(
                prompt, use_macros=True, use_vsa=True, min_vsa_sim=0.15, exclude_exact=True
            )
            if conditioned and (self.sleep.library.lemmas or self.sleep.vsa_bank.episodes)
            else prompt
        )
        max_prompt_len = max(16, self.cfg.max_seq_len - max_new_tokens - 2)
        prompt_toks = self.tokenizer.encode(eff_prompt)[-max_prompt_len:]
        p_ids = [self.tokenizer.bos_id] + prompt_toks + [self.tokenizer.ans_id]
        p_t = torch.tensor([p_ids], dtype=torch.long)
        out = self.model(p_t)
        ponder = float(out["ponder_cost"].item())
        gen = self.model.generate(
            p_t,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_token_id=self.tokenizer.eos_id,
        )
        pred = self.tokenizer.decode(gen[0, len(p_ids) :].tolist(), skip_special=True).strip()
        return pred, round(ponder, 3)

    def _encode_training_pair(self, task: MathTask) -> tuple[str, str]:
        cp = self.sleep.format_conditioned_prompt(
            task.prompt, use_macros=True, use_vsa=True, min_vsa_sim=0.15, exclude_exact=True
        )
        raw_tgt = task.derivation if task.derivation else task.target
        if self.sleep.library.lemmas and len(raw_tgt) > 10:
            comp_tgt, _ = self.sleep.library.compress_expression(raw_tgt)
        else:
            comp_tgt = raw_tgt
        return cp, comp_tgt

    def run_self_play_pulse(self, steps: int = 40) -> dict:
        with self._evolve_lock:
            return self._run_self_play_pulse_locked(steps=steps)

    def _run_self_play_pulse_locked(self, steps: int = 40) -> dict:
        self.ensure_bootstrapped()
        tasks = self.curriculum.sample_frontier_batch(batch_size=32)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.genome.learning_rate, weight_decay=1e-2)
        self.model.train()
        last_ce = 0.0
        for _ in range(max(5, min(200, steps))):
            batch = random.choices(tasks, k=8)
            pairs = [self._encode_training_pair(t) for t in batch]
            x, y = self.tokenizer.collate_batch(pairs, max_len=self.cfg.max_seq_len)
            opt.zero_grad(set_to_none=True)
            out = self.model(x, y)
            loss = out["loss"] + self.sleep.ewc.penalty(self.model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            last_ce = float(out["ce_loss"].item())

        step_rewards = []
        for t in tasks[:12]:
            pred, _ = self.infer(t.prompt, max_new_tokens=48)
            dres = self.verifier.verify_derivation(
                t.prompt,
                pred,
                t.target,
                mode=t.verify_mode,
                metadata=t.metadata,
                library=self.sleep.library,
            )
            step_rewards.append(dres.step_reward)
            self.curriculum.record_outcome(t.family, t.complexity, dres.final_correct, last_ce)
            self.sleep.record_wake_win(
                t.prompt, t.target, t.family, t.complexity, derivation=t.derivation
            )

        # Conjecture Engine discovery step
        op = self.conjecture.invent_operator(complexity=2)
        for law in self.conjecture.discover_laws(op):
            if law.status == "PROVEN":
                entry = {"operator": op.signature(), "law": law.law_name, "certificate": law.certificate}
                self.laws_proven.append(entry)
                self.sleep.vsa_bank.write(
                    f"CONJECTURE {op.signature()} :: {law.law_name}",
                    "PROVEN",
                    {"family": "custom_game", "complexity": 2},
                )

        anchors = [
            self.tokenizer.collate_batch([self._encode_training_pair(t) for t in tasks[i : i + 8]], max_len=self.cfg.max_seq_len)
            for i in range(0, 16, 8)
        ]
        sleep_stats = self.sleep.sleep_cycle(model=self.model, anchor_batches=anchors)
        promoted, report = self.updater.try_promote(
            self.model,
            self.genome,
            self.heldout,
            library=self.sleep.library,
            sleep=self.sleep,
            use_conditioning=True,
            use_derivations=False,
        )
        persisted = self.persist_state() if self.auto_persist else None
        out = {
            "train_ce": round(last_ce, 4),
            "promoted": promoted,
            "heldout_acc": round(report.accuracy, 4),
            "heldout_ce": round(report.mean_ce_loss, 4),
            "mean_step_reward": round(sum(step_rewards) / max(1, len(step_rewards)), 4),
            "laws_proven": len(self.laws_proven),
            "sleep": sleep_stats,
        }
        if persisted is not None:
            out["persisted"] = persisted
        return out


RUNTIME = CratonRuntime()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/healthz", methods=["GET"])
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "version": __version__, "engine": "craton-v2"})


@app.route("/api/status", methods=["GET"])
@app.route("/api/v1/public/status", methods=["GET"])
def status():
    RUNTIME.ensure_bootstrapped()
    report_data = None
    if SHOOTOUT_PATH.exists():
        try:
            report_data = json.loads(SHOOTOUT_PATH.read_text(encoding="utf-8"))
        except Exception:
            report_data = None

    transfer_data = None
    if TRANSFER_PATH.exists():
        try:
            transfer_data = json.loads(TRANSFER_PATH.read_text(encoding="utf-8"))
        except Exception:
            transfer_data = None

    inc = RUNTIME.updater.incumbent_report
    return jsonify(
        {
            "engine": "Craton v2 Math-Physics Core",
            "version": __version__,
            "parameters": RUNTIME.model.count_parameters(),
            "context_len": RUNTIME.cfg.max_seq_len,
            "pillars": [
                "Mixed-Curvature Lorentz H x S x R",
                "Clifford Cl(3,0) Geometric Algebra",
                "Tropical (max,+) Bellman Semiring",
                "Symplectic Leapfrog Adaptive Halting",
                "Delta-Rule Plastic Fast Weights",
                "VSA Holographic Episodic Memory",
                "MDL Wake-Sleep + Fisher EWC",
                "Godel Proof-Gated Self-Update",
            ],
            "episodes": len(RUNTIME.sleep.vsa_bank.episodes),
            "lemmas": [
                {
                    "name": l.name,
                    "macro_token": l.macro_token,
                    "pattern": l.pattern,
                    "occurrences": l.occurrences,
                    "savings_bits": l.mdl_savings_bits,
                }
                for l in RUNTIME.sleep.library.lemmas
            ],
            "laws_proven": len(RUNTIME.laws_proven),
            "proven_theorems": RUNTIME.laws_proven[-10:],
            "incumbent": {
                "accuracy": inc.accuracy if inc else 0.0,
                "ce_loss": inc.mean_ce_loss if inc else 0.0,
                "ponder_cost": inc.mean_ponder_cost if inc else 0.0,
                "step_reward": inc.mean_step_reward if inc else 0.0,
            },
            "curriculum": RUNTIME.curriculum.summary(),
            "shootout": report_data,
            "code_world_families": list(CodeWorld.FAMILIES),
            "bridge_backend": RUNTIME.cortex.llm.backend_name,
            "cross_world_transfer": transfer_data,
            "persistence": {
                "auto_persist": RUNTIME.auto_persist,
                **RUNTIME.store.inspect_summary(),
            },
            "security": {
                "admin_auth_configured": bool(app.config.get("ADMIN_TOKEN")),
                "max_request_bytes": int(app.config["MAX_CONTENT_LENGTH"]),
                "exec_timeout_sec": float(app.config["EXEC_TIMEOUT_SEC"]),
                "evolve_timeout_sec": float(app.config["EVOLVE_TIMEOUT_SEC"]),
            },
        }
    )


@app.route("/api/admin/evolve", methods=["POST"])
def admin_evolve():
    ok, code, msg = _check_admin_access()
    if not ok:
        return jsonify({"error": msg}), code
    payload = request.get_json(silent=True) or {}
    raw_steps = payload.get("steps", 20)
    try:
        steps = int(raw_steps)
    except (TypeError, ValueError):
        return jsonify({"error": "steps must be an integer"}), 400
    steps = max(1, min(int(app.config["MAX_EVOLVE_STEPS"]), steps))
    timeout = float(app.config["EVOLVE_TIMEOUT_SEC"])
    try:
        res = _run_with_timeout(
            lambda: RUNTIME.run_self_play_pulse(steps=steps),
            timeout_sec=timeout,
        )
    except FuturesTimeoutError:
        return jsonify({"error": "execution_timeout", "timeout_sec": timeout}), 504
    return jsonify({"status": "ok", "result": res})


@app.route("/api/admin/save", methods=["POST"])
def admin_save():
    ok, code, msg = _check_admin_access()
    if not ok:
        return jsonify({"error": msg}), code
    saved = RUNTIME.persist_state()
    return jsonify({"status": "ok", "persisted": saved})


def _load_json_safe(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@app.route("/api/v1/public/benchmarks", methods=["GET"])
def public_benchmarks():
    return jsonify(
        {
            "version": __version__,
            "shootout": _load_json_safe(SHOOTOUT_PATH),
            "cross_world_transfer": _load_json_safe(TRANSFER_PATH),
            "kaggle_eval_card": _load_json_safe(KAGGLE_CARD_PATH),
            "bridge_eval": _load_json_safe(BRIDGE_EVAL_PATH),
        }
    )


@app.route("/api/v1/public/memory/search", methods=["POST"])
def public_memory_search():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "invalid_json"}), 400
    query = str(payload.get("query", "")).strip()
    top_k = max(1, min(16, int(payload.get("top_k", 6) if str(payload.get("top_k", 6)).isdigit() else 6)))
    if len(query) > 512:
        return jsonify({"error": "query_too_long"}), 400
    if query:
        hits = RUNTIME.sleep.vsa_bank.retrieve(query, top_k=top_k)
    else:
        hits = [{**ep, "similarity": 1.0} for ep in RUNTIME.sleep.vsa_bank.episodes[-top_k:][::-1]]
    return jsonify(
        {
            "total_episodes": len(RUNTIME.sleep.vsa_bank.episodes),
            "hits": hits,
            "lemmas": [
                {
                    "name": l.name,
                    "macro_token": l.macro_token,
                    "pattern": l.pattern,
                    "occurrences": l.occurrences,
                    "savings_bits": l.mdl_savings_bits,
                    "size": l.size,
                }
                for l in RUNTIME.sleep.library.lemmas
            ],
        }
    )


@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    """Server-Sent Events streaming wrapper for live Omni-Dashboard v2 telemetry."""
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "invalid_json"}), 400
    user_message = str(payload.get("message", "")).strip()
    if not user_message:
        return jsonify({"error": "empty_prompt"}), 400
    if len(user_message) > int(app.config["MAX_MESSAGE_CHARS"]):
        return jsonify({"error": "prompt_too_long"}), 400

    req_headers = {}
    auth_hdr = request.headers.get("Authorization")
    if auth_hdr:
        req_headers["Authorization"] = auth_hdr
    tok_hdr = request.headers.get("X-Craton-Token")
    if tok_hdr:
        req_headers["X-Craton-Token"] = tok_hdr
    remote_addr = request.remote_addr or "127.0.0.1"

    def event_gen():
        def emit(event_name: str, data: dict) -> str:
            return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"

        domain = RUNTIME.cortex.route_domain(user_message)
        yield emit("stage", {"stage": "routing", "domain": domain})
        with app.test_request_context(
            "/api/chat",
            method="POST",
            json={"message": user_message},
            headers=req_headers,
            environ_base={"REMOTE_ADDR": remote_addr},
        ):
            rv = chat()
        if isinstance(rv, tuple):
            resp_obj, status_code = rv[0], rv[1]
        else:
            resp_obj, status_code = rv, rv.status_code
        body = resp_obj.get_json(silent=True) or {}
        full_text = str(body.get("response", body.get("error", "")))
        msg_type = str(body.get("type", "terminal_error" if status_code >= 400 else "chat"))

        yield emit("stage", {"stage": "verifying", "status_code": status_code})
        lines = full_text.splitlines(keepends=True) or [full_text]
        for line in lines:
            yield emit("delta", {"chunk": line})
        yield emit("done", {"status_code": status_code, "type": msg_type, "domain": domain})

    return Response(
        stream_with_context(event_gen()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"response": "Invalid JSON body.", "type": "terminal_error"}), 400
    user_message = str(payload.get("message", "")).strip()
    if not user_message:
        return jsonify({"response": "Empty prompt.", "type": "terminal_error"}), 400
    max_chars = int(app.config["MAX_MESSAGE_CHARS"])
    if len(user_message) > max_chars:
        return jsonify({"response": f"Prompt exceeds {max_chars} character limit.", "type": "terminal_error"}), 400

    # Command: /verify <expr> == <target>
    if user_message.startswith("/verify "):
        body = user_message[len("/verify ") :]
        if "==" not in body:
            return jsonify({"response": "Usage: /verify <expr> == <target>", "type": "terminal_error"})
        left, right = body.split("==", 1)
        res = RUNTIME.verifier.verify(left.strip(), right.strip(), mode="symbolic", library=RUNTIME.sleep.library)
        return jsonify(
            {
                "response": (
                    f"[SANDBOXED SYMPY VERIFIER]\n"
                    f"Valid AST: {res.is_valid}\n"
                    f"Equivalent: {res.is_correct}\n"
                    f"Reason: {res.reason}\n"
                    f"Normalized: {res.normalized_pred}  vs  {res.normalized_target}"
                ),
                "type": "terminal" if res.is_correct else "terminal_error",
            }
        )

    # Command: /steps <prompt> || <scratchpad> == <target>
    if user_message.startswith("/steps ") or user_message.startswith("/verify-steps "):
        body = user_message.split(" ", 1)[1].strip()
        if "||" not in body or "==" not in body:
            return jsonify(
                {
                    "response": "Usage: /steps <prompt> || <STEP 1: ... -> ANS: ...> == <target>",
                    "type": "terminal_error",
                }
            )
        prompt_part, rest = body.split("||", 1)
        scratch_part, target_part = rest.rsplit("==", 1)
        p_clean = prompt_part.strip()
        mode = "symbolic"
        meta: dict = {}
        if p_clean.upper().startswith("SOLVE ") and "=" in p_clean:
            eq_body = p_clean[6:].strip()
            lhs, rhs = eq_body.split("=", 1)
            mode = "equation"
            meta = {"lhs": lhs.strip(), "rhs": rhs.strip(), "var": "x"}
        dres = RUNTIME.verifier.verify_derivation(
            p_clean,
            scratch_part.strip(),
            target_part.strip(),
            mode=mode,
            metadata=meta,
            library=RUNTIME.sleep.library,
        )
        return jsonify(
            {
                "response": (
                    f"[STEP-BY-STEP DERIVATION VERIFIER]\n"
                    f"Valid Derivation: {dres.is_valid}\n"
                    f"Final Answer Correct: {dres.final_correct}\n"
                    f"Step Reward: {dres.step_reward} ({dres.valid_steps}/{dres.total_steps})\n"
                    f"First Error Step: {dres.first_error_step}\n"
                    f"Reason: {dres.reason}\n"
                    f"Step Trace: {', '.join('PASS' if ok else 'FAIL' for ok in dres.step_statuses)}"
                ),
                "type": "terminal" if dres.is_valid else "terminal_error",
            }
        )

    # Command: /conjecture [c1 c2 c3 c4]
    if user_message.startswith("/conjecture"):
        parts = user_message.split()
        if len(parts) == 5:
            try:
                c1, c2, c3, c4 = (int(x) for x in parts[1:5])
                op = AlgebraicOperator(c1, c2, c3, c4)
            except ValueError:
                return jsonify({"response": "Usage: /conjecture [c1 c2 c3 c4] (integers)", "type": "terminal_error"})
        else:
            op = RUNTIME.conjecture.invent_operator(complexity=2)

        outcomes = RUNTIME.conjecture.discover_laws(op)
        lines = [f"[CONJECTURE ENGINE: {op.signature()}]"]
        proven_count = 0
        for o in outcomes:
            if o.status == "PROVEN":
                proven_count += 1
                RUNTIME.laws_proven.append({"operator": op.signature(), "law": o.law_name, "certificate": o.certificate})
                RUNTIME.sleep.vsa_bank.write(
                    f"CONJECTURE {op.signature()} :: {o.law_name}",
                    "PROVEN",
                    {"family": "custom_game", "complexity": 2},
                )
            lines.append(f"  {o.law_name} ({o.statement}): {o.status} — {o.certificate}")
        lines.append(f"Proven Laws: {proven_count}/{len(outcomes)}")
        return jsonify({"response": "\n".join(lines), "type": "terminal"})

    # Command: /challenge [family] [complexity]
    if user_message.startswith("/challenge"):
        parts = user_message.split()
        fam = parts[1] if len(parts) > 1 and parts[1] in MathWorld.FAMILIES else None
        comp = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 2
        task: MathTask = RUNTIME.world.sample_task(family=fam, complexity=comp)
        pred, ponder = RUNTIME.infer(task.prompt, max_new_tokens=48)
        dres = RUNTIME.verifier.verify_derivation(
            task.prompt,
            pred,
            task.target,
            mode=task.verify_mode,
            metadata=task.metadata,
            library=RUNTIME.sleep.library,
        )
        hits = RUNTIME.sleep.vsa_bank.retrieve(task.prompt, top_k=1)
        hit_note = f"\nVSA Recall: {hits[0].get('problem', '')} -> {hits[0]['solution']}" if hits else ""
        deriv_note = f"\nReference Derivation: {task.derivation}" if task.derivation else ""
        return jsonify(
            {
                "response": (
                    f"[MATH WORLD CHALLENGE: {task.family} | Tier {task.complexity}]\n"
                    f"Prompt: {task.prompt}\n"
                    f"Craton Neural Prediction: '{pred}' (ponder={ponder})\n"
                    f"SymPy Ground Truth: {task.target}{deriv_note}\n"
                    f"Verifier Verdict: {'PASS' if dres.final_correct else 'FAIL'} "
                    f"(step_reward={dres.step_reward}, {dres.reason})"
                    f"{hit_note}"
                ),
                "type": "terminal" if dres.final_correct else "chat",
            }
        )

    # Command: /evolve [steps] (protected admin trigger)
    if user_message.startswith("/evolve"):
        ok, code, msg = _check_admin_access()
        if not ok:
            return jsonify({"response": msg, "type": "terminal_error"}), code
        parts = user_message.split()
        raw_steps = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 40
        steps = max(1, min(int(app.config["MAX_EVOLVE_STEPS"]), raw_steps))
        try:
            res = _run_with_timeout(
                lambda: RUNTIME.run_self_play_pulse(steps=steps),
                timeout_sec=float(app.config["EVOLVE_TIMEOUT_SEC"]),
            )
        except FuturesTimeoutError:
            return jsonify({"response": "Evolution pulse exceeded execution timeout.", "type": "terminal_error"}), 504
        return jsonify(
            {
                "response": (
                    f"[SELF-PLAY PULSE COMPLETE]\n"
                    f"Train CE: {res['train_ce']} | Held-Out Acc: {res['heldout_acc']*100:.1f}% "
                    f"(CE={res['heldout_ce']}, StepReward={res['mean_step_reward']})\n"
                    f"Godel Proof Gate Promoted: {res['promoted']} | Proven Algebraic Laws: {res['laws_proven']}\n"
                    f"VSA Episodes: {res['sleep']['total_episodes']} | "
                    f"Lemmas: {res['sleep']['total_lemmas']} (MDL saved {res['sleep']['total_mdl_savings_bits']} bits)"
                ),
                "type": "terminal",
            }
        )

    # Command: /code [family] [complexity]
    if user_message.startswith("/code"):
        parts = user_message.split()
        fam = parts[1] if len(parts) > 1 and parts[1] in CodeWorld.FAMILIES else None
        comp = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 2
        ct = RUNTIME.code_world.sample_task(family=fam, complexity=comp)
        try:
            res = _run_with_timeout(
                lambda: RUNTIME.cortex.solve(ct.prompt, code_task=ct, max_repair_rounds=1),
                timeout_sec=float(app.config["EXEC_TIMEOUT_SEC"]),
            )
        except FuturesTimeoutError:
            return jsonify({"response": "Code World evaluation exceeded timeout.", "type": "terminal_error"}), 504
        return jsonify(
            {
                "response": (
                    f"[CODE WORLD CHALLENGE: {ct.family} | {ct.language.upper()} | Tier {ct.complexity}]\n"
                    f"Prompt: {ct.prompt}\n"
                    f"Signature: {ct.signature}\n"
                    f"{res.format_text()}"
                ),
                "type": "terminal" if res.verified else "terminal_error",
            }
        )

    # Command: /verify-code <c|py> || <code>
    if user_message.startswith("/verify-code "):
        ok, code, msg = _check_admin_access()
        if not ok:
            return jsonify({"response": msg, "type": "terminal_error"}), code
        body = user_message[len("/verify-code ") :]
        if "||" not in body:
            return jsonify({"response": "Usage: /verify-code <c|py> || <code>", "type": "terminal_error"})
        lang_part, code_part = body.split("||", 1)
        lang_key = lang_part.strip().lower()
        lang = "python" if lang_key in ("py", "python") else ("c" if lang_key == "c" else "")
        if not lang:
            return jsonify({"response": "Supported languages: c, py", "type": "terminal_error"})
        try:
            vr = _run_with_timeout(
                lambda: RUNTIME.code_verifier.verify(code_part.strip(), language=lang),
                timeout_sec=float(app.config["EXEC_TIMEOUT_SEC"]),
            )
        except FuturesTimeoutError:
            return jsonify({"response": "Code sandbox verification timed out.", "type": "terminal_error"}), 504
        return jsonify(
            {
                "response": (
                    f"[SANDBOXED CODE VERIFIER | {lang.upper()}]\n"
                    f"Safe (Constitutional + Static): {vr.is_safe}\n"
                    f"Compiled: {vr.compiled}\n"
                    f"Passed: {vr.is_correct} ({vr.passed_tests}/{vr.total_tests})\n"
                    f"Reason: {vr.reason}"
                ),
                "type": "terminal" if (vr.is_safe and vr.compiled and vr.is_correct) else "terminal_error",
            }
        )

    # Command: /bridge <query>
    if user_message.startswith("/bridge "):
        b_query = user_message[len("/bridge ") :].strip()
        if not b_query:
            return jsonify({"response": "Usage: /bridge <math or code query>", "type": "terminal_error"})
        res = RUNTIME.cortex.solve(b_query, max_repair_rounds=2)
        return jsonify(
            {
                "response": res.format_text(),
                "type": "terminal" if res.verified else "chat",
            }
        )

    # Command: /help
    if user_message == "/help":
        return jsonify(
            {
                "response": (
                    "Craton v2 Math & Code Lab Commands:\n"
                    "  /challenge [family] [tier]            - Sample a math world problem & test Craton\n"
                    "     families: arith_tree, modular_ring, linear_eq, symbolic_calc, tropical_dp, custom_game\n"
                    "  /verify <expr> == <target>            - Run AST-sandboxed SymPy equivalence proof\n"
                    "  /steps <prompt> || <steps> == <ans>   - Verify every intermediate derivation step\n"
                    "  /conjecture [c1 c2 c3 c4]             - Invent operator & prove/refute algebraic laws\n"
                    "  /code [family] [tier]                 - Sample a C/Python Code World challenge & verify\n"
                    "  /verify-code <c|py> || <code>         - Run Constitutional + gcc/AST sandbox verification\n"
                    "  /bridge <query>                       - Run Hybrid Neuro-Symbolic Cortex (explain + prove)\n"
                    "  /evolve [steps]                       - Run Wake -> Verify -> Sleep MDL -> Godel cycle\n"
                    "  Or type any math prompt (e.g. EVAL (3 + 4) * 2) to query neural inference + VSA memory."
                ),
                "type": "terminal",
            }
        )

    # Standard Neural + VSA Math Query
    pred, ponder = RUNTIME.infer(user_message)
    hits = RUNTIME.sleep.vsa_bank.retrieve(user_message, top_k=2)
    expr_to_check = user_message.replace("EVAL ", "").strip()
    parsed, _parse_msg = RUNTIME.verifier.parse_safe_expr(expr_to_check, library=RUNTIME.sleep.library)
    sympy_line = f"\nSymPy Exact Evaluation: {parsed}" if parsed is not None else ""
    vsa_line = (
        "\nVSA Episodic Recall:\n  " + "\n  ".join(f"{h.get('problem', '')} => {h['solution']} (sim={h['similarity']:.2f})" for h in hits)
        if hits
        else ""
    )
    return jsonify(
        {
            "response": (
                f"[CRATON v2 NEURAL SYNTHESIS | ponder={ponder} steps]\n"
                f"Output: {pred or '(empty)'}"
                f"{sympy_line}"
                f"{vsa_line}"
            ),
            "type": "chat",
        }
    )


if __name__ == "__main__":
    host = os.environ.get("CRATON_HOST", "127.0.0.1")
    port = int(os.environ.get("CRATON_PORT", "5000"))
    debug = os.environ.get("CRATON_DEBUG", "0") == "1"
    print(f"CRATON v2 OMNI-DASHBOARD ONLINE at http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)
