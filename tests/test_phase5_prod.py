import json
import os
from pathlib import Path
import subprocess
import sys

import torch

import craton_server
from craton_v2 import __version__
from craton_v2.cli import build_parser, main as cli_main
from craton_v2.core.models import CratonV2Config, CratonV2Model
from craton_v2.math_world.curriculum import MathWorld, OpenEndedMathCurriculum
from craton_v2.math_world.evolution import GodelSelfUpdater
from craton_v2.math_world.sleep import WakeSleepConsolidator
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier
from craton_v2.persistence import BrainStateStore


def test_vsa_hashing_deterministic_across_processes():
    """EpisodicVSABank hypervectors must remain identical across different PYTHONHASHSEED values."""
    script = (
        "import json; from craton_v2.core.memory import EpisodicVSABank; "
        "b = EpisodicVSABank(dim=128); "
        "print(json.dumps(b._text_to_hv('EVAL (3 + 4) * 5').tolist()[:8]))"
    )
    out1 = subprocess.check_output(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONHASHSEED": "1"},
        text=True,
    )
    out2 = subprocess.check_output(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONHASHSEED": "99999"},
        text=True,
    )
    assert json.loads(out1) == json.loads(out2)


def test_brain_state_store_roundtrip_safetensors_and_sqlite(tmp_path: Path):
    tok = MathCharTokenizer()
    verifier = SandboxedMathVerifier()
    world = MathWorld(seed=42)
    cfg = CratonV2Config(vocab_size=tok.vocab_size, d_model=32, n_heads=4, n_layers=1, symplectic_steps=2)

    m1 = CratonV2Model(cfg)
    sleep1 = WakeSleepConsolidator(vsa_dim=128, ewc_weight=12.0)
    sleep1.record_wake_win("EVAL (2 + 3) * (4 + 5)", "45", "arith_tree", 2, derivation="STEP 1: 5 * 9 -> ANS: 45")
    sleep1.record_wake_win("EVAL (6 + 1) * (2 + 3)", "35", "arith_tree", 2, derivation="STEP 1: 7 * 5 -> ANS: 35")
    ax, ay = tok.collate_batch([("EVAL (2 + 3) * (4 + 5)", "45"), ("EVAL (6 + 1) * (2 + 3)", "35")])
    sleep1.sleep_cycle(model=m1, anchor_batches=[(ax, ay)])

    cur1 = OpenEndedMathCurriculum(world, max_complexity=4, seed=42)
    cur1.record_outcome("arith_tree", 2, True, 0.42)
    cur1.record_outcome("modular_ring", 1, False, 1.85)

    upd1 = GodelSelfUpdater(tok, verifier)
    heldout = [world.sample_task("arith_tree", 1)]
    upd1.try_promote(m1, upd1.incumbent_genome, heldout, max_new_tokens=8)
    laws1 = [{"operator": "g(u,v)=u+v", "law": "COMMUTATIVE", "certificate": "u+v-(v+u)=0"}]

    store = BrainStateStore(tmp_path / "brain")
    save_info = store.save(
        model=m1,
        config_dict={"d_model": 32, "n_layers": 1},
        sleep=sleep1,
        curriculum=cur1,
        updater=upd1,
        laws_proven=laws1,
        prefer_safetensors=True,
    )
    assert save_info["checkpoint_format"] == "safetensors"
    assert store.db_path.exists()
    assert (tmp_path / "brain" / "model_weights.safetensors").exists()

    # Restore into brand-new instances
    m2 = CratonV2Model(cfg)
    sleep2 = WakeSleepConsolidator(vsa_dim=128, ewc_weight=1.0)
    cur2 = OpenEndedMathCurriculum(MathWorld(seed=99), max_complexity=4, seed=99)
    upd2 = GodelSelfUpdater(tok, verifier)
    load_info = store.load(model=m2, sleep=sleep2, curriculum=cur2, updater=upd2)
    assert load_info["restored"] and load_info["model_loaded"]
    assert load_info["counts"]["episodes"] == 2
    assert load_info["counts"]["lineage"] == 1
    assert load_info["counts"]["proven_laws"] == 1
    assert load_info["laws_proven"] == laws1

    # Verify exact weight parity, hologram parity, EWC parity, and curriculum archive parity
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)
    assert torch.allclose(sleep1.vsa_bank.hologram, sleep2.vsa_bank.hologram)
    assert len(sleep2.ewc.fisher) == len(sleep1.ewc.fisher)
    assert sleep2.ewc.penalty_weight == 12.0
    assert cur2.archive[("arith_tree", 2)]["attempts"] == 1.0
    assert len(upd2.history) == 1 and upd2.incumbent_report is not None
    assert upd2.incumbent_state is not None
    # Query restored VSA memory
    hits = sleep2.vsa_bank.retrieve("EVAL (2 + 3) * (4 + 5)", top_k=1)
    assert hits and hits[0]["solution"] == "45" and hits[0]["similarity"] > 0.99

    # Also verify safe pt fallback works identically
    store_pt = BrainStateStore(tmp_path / "brain_pt")
    info_pt = store_pt.save(model=m1, sleep=sleep1, prefer_safetensors=False)
    assert info_pt["checkpoint_format"] == "pt"
    m3 = CratonV2Model(cfg)
    lpt = store_pt.load(model=m3)
    assert lpt["restored"] and lpt["model_loaded"]


def test_craton_cli_parser_eval_and_evolve(tmp_path: Path):
    p = build_parser()
    for cmd in ("train", "shootout", "evolve", "eval", "serve"):
        parsed = p.parse_args([cmd])
        assert parsed.command == cmd

    out_eval = tmp_path / "cli_eval.json"
    rc_eval = cli_main(["eval", "--n-per-suite", "1", "--max-new-tokens", "8", "--include-code", "--output", str(out_eval)])
    assert rc_eval == 0 and out_eval.exists()
    ev = json.loads(out_eval.read_text(encoding="utf-8"))
    assert "external_accuracy" in ev and "mixed_bridge_eval" in ev

    state_dir = tmp_path / "cli_brain"
    rc_evo = cli_main(["evolve", "--steps", "5", "--state-dir", str(state_dir)])
    assert rc_evo == 0 and (state_dir / "brain_state.db").exists()
    summary = BrainStateStore(state_dir).inspect_summary()
    assert summary["exists"] and summary["counts"]["godel_lineage"] >= 1


def test_api_security_auth_headers_limits_and_rate_limiter(tmp_path: Path):
    client = craton_server.app.test_client()
    orig_token = craton_server.app.config["ADMIN_TOKEN"]
    orig_limit = craton_server.app.config["RATE_LIMIT_PER_MIN"]
    orig_max_bytes = craton_server.app.config["MAX_CONTENT_LENGTH"]
    orig_max_chars = craton_server.app.config["MAX_MESSAGE_CHARS"]
    orig_auto_persist = craton_server.RUNTIME.auto_persist
    orig_state_dir = craton_server.RUNTIME.state_dir
    orig_store = craton_server.RUNTIME.store
    limiter = craton_server.app.config["RATE_LIMITER"]

    try:
        limiter.reset()
        craton_server.app.config["ADMIN_TOKEN"] = "top-secret-test-token"
        craton_server.app.config["RATE_LIMIT_PER_MIN"] = 50
        craton_server.RUNTIME.configure_persistence(tmp_path / "srv_brain", auto_persist=False)

        # Public read-only health & status routes remain accessible with security headers
        rh = client.get("/healthz")
        assert rh.status_code == 200
        assert rh.get_json()["version"] == __version__
        assert rh.headers.get("X-Content-Type-Options") == "nosniff"
        assert rh.headers.get("X-Frame-Options") == "DENY"
        assert "Content-Security-Policy" in rh.headers
        assert rh.headers.get("X-Request-ID")

        rp = client.get("/api/v1/public/status")
        assert rp.status_code == 200
        assert rp.get_json()["security"]["admin_auth_configured"] is True

        # Admin routes fail closed without token or with wrong token
        assert client.post("/api/admin/evolve", json={"steps": 5}).status_code == 401
        assert client.post("/api/admin/evolve", json={"steps": 5}, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.post("/api/chat", json={"message": "/evolve 5"}).status_code == 401
        assert client.post("/api/chat", json={"message": "/verify-code c || int solve(int x){return x;}"}).status_code == 401

        # Authorized admin save & evolve succeed
        headers = {"Authorization": "Bearer top-secret-test-token"}
        rs = client.post("/api/admin/save", headers=headers)
        assert rs.status_code == 200 and (tmp_path / "srv_brain" / "brain_state.db").exists()

        re = client.post("/api/admin/evolve", json={"steps": 5}, headers=headers)
        assert re.status_code == 200 and re.get_json()["status"] == "ok"

        # Request size & message length caps
        craton_server.app.config["MAX_MESSAGE_CHARS"] = 20
        assert client.post("/api/chat", json={"message": "x" * 25}).status_code == 400
        craton_server.app.config["MAX_CONTENT_LENGTH"] = 64
        assert client.post("/api/chat", data="{" + " " * 120 + "}", content_type="application/json").status_code == 413

        # Non-loopback remote caller without ADMIN_TOKEN returns 403
        craton_server.app.config["ADMIN_TOKEN"] = ""
        craton_server.app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
        r_remote = client.post("/api/admin/save", environ_base={"REMOTE_ADDR": "203.0.113.10"})
        assert r_remote.status_code == 403

        # Rate limiter enforces 429 + Retry-After
        limiter.reset()
        craton_server.app.config["RATE_LIMIT_PER_MIN"] = 2
        assert client.get("/api/status").status_code == 200
        assert client.get("/api/status").status_code == 200
        r429 = client.get("/api/status")
        assert r429.status_code == 429 and int(r429.headers.get("Retry-After", "0")) >= 1
    finally:
        limiter.reset()
        craton_server.app.config["ADMIN_TOKEN"] = orig_token
        craton_server.app.config["RATE_LIMIT_PER_MIN"] = orig_limit
        craton_server.app.config["MAX_CONTENT_LENGTH"] = orig_max_bytes
        craton_server.app.config["MAX_MESSAGE_CHARS"] = orig_max_chars
        craton_server.RUNTIME.auto_persist = orig_auto_persist
        craton_server.RUNTIME.state_dir = orig_state_dir
        craton_server.RUNTIME.store = orig_store
