from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from unittest.mock import patch

import torch

from craton_v2.benchmarks.eval_card import build_eval_card, save_versioned_checkpoint
from craton_v2.benchmarks.external_eval import (
    BENCHMARK_SUITES,
    adapt_dm_math_record,
    adapt_gsm8k_record,
    adapt_olympiad_record,
    build_external_benchmark_suite,
    evaluate_external_benchmarks,
    extract_gsm8k_answer,
    load_jsonl_benchmark,
)
from craton_v2.core import (
    CratonV2Config,
    CratonV2Model,
    LorentzManifold,
    SphericalManifold,
)
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier
import kaggle_runner
import train_craton_v2_kaggle as trainer


def test_amp_fp16_bf16_stability_across_core():
    """Validate Lorentz clamping, FFT VSA, Tropical LogSumExp, and DeltaRule in fp16/bf16."""
    lor = LorentzManifold()
    sph = SphericalManifold()

    for scale in (0.0, 1e-4, 1.0, 12.0, 50.0):
        x = (torch.randn(2, 6, 8) * scale).to(torch.float16).requires_grad_(True)
        p = lor.exp_map0(x)
        d = lor.pairwise_squared_distance(p, p)
        l = lor.log_map0(p)
        w = torch.softmax(torch.randn(2, 6, 6, dtype=torch.float32), dim=-1).to(torch.float16)
        c = lor.lorentz_centroid(w, p)
        loss = d.float().sum() + l.float().sum() + c.float().sum()
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(x.grad).all(), f"Non-finite gradient at Lorentz scale={scale}"

        xs = (torch.randn(2, 6, 8) * max(scale, 1e-3)).to(torch.float16).requires_grad_(True)
        ps = sph.project(xs)
        ds = sph.pairwise_squared_distance(ps, ps)
        loss_s = ds.float().sum()
        assert torch.isfinite(loss_s)
        loss_s.backward()
        assert torch.isfinite(xs.grad).all()

    for dt in (torch.float16, torch.bfloat16):
        # Test non-power-of-2 d_model=48 (CUDA cuFFT fp16 edge case) and standard d_model=64
        for d_model in (48, 64):
            cfg = CratonV2Config(vocab_size=96, d_model=d_model, n_heads=4, n_layers=2, symplectic_steps=4)
            model = CratonV2Model(cfg).to(dt)
            idx = torch.randint(0, 96, (2, 18))
            tgt = torch.randint(0, 96, (2, 18))
            out = model(idx, tgt)
            assert torch.isfinite(out["loss"])
            out["loss"].backward()
            for name, p in model.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name} for {dt}, d_model={d_model}"

    # Verify CPU bfloat16 autocast end-to-end
    cfg = CratonV2Config(vocab_size=96, d_model=48, n_heads=4, n_layers=2, symplectic_steps=4)
    model = CratonV2Model(cfg)
    idx = torch.randint(0, 96, (2, 16))
    tgt = torch.randint(0, 96, (2, 16))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(idx, tgt)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_gradient_checkpointing_exact_parity():
    """Verify checkpointed training matches uncheckpointed loss & parameter gradients."""
    torch.manual_seed(1337)
    cfg_plain = CratonV2Config(
        vocab_size=96, d_model=48, n_heads=4, n_layers=3, symplectic_steps=4, gradient_checkpointing=False
    )
    cfg_ckpt = CratonV2Config(
        vocab_size=96, d_model=48, n_heads=4, n_layers=3, symplectic_steps=4, gradient_checkpointing=True
    )
    m_plain = CratonV2Model(cfg_plain)
    m_ckpt = CratonV2Model(cfg_ckpt)
    m_ckpt.load_state_dict(m_plain.state_dict())

    m_plain.train()
    m_ckpt.train()
    idx = torch.randint(0, 96, (2, 20))
    tgt = torch.randint(0, 96, (2, 20))

    out_plain = m_plain(idx, tgt)
    out_plain["loss"].backward()

    out_ckpt = m_ckpt(idx, tgt)
    out_ckpt["loss"].backward()

    assert abs(out_plain["loss"].item() - out_ckpt["loss"].item()) < 1e-6
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        if p1.grad is not None:
            max_diff = (p1.grad - p2.grad).abs().max().item()
            assert max_diff < 1e-5, f"Grad mismatch in {n1}: {max_diff}"


def test_cosine_warmup_scheduler_and_amp_resolution():
    """Verify linear warmup -> cosine decay LR curve and device AMP precision selector."""
    p = torch.nn.Parameter(torch.randn(4, 4))
    opt = torch.optim.AdamW([p], lr=1e-2)
    sched = trainer.build_cosine_warmup_scheduler(opt, total_steps=100, warmup_steps=10, min_lr_ratio=0.1)

    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    assert lrs[0] < lrs[9]
    assert abs(lrs[9] - 1e-2) < 1e-6
    assert abs(lrs[-1] - 1e-3) < 2e-4

    use_amp, dt = trainer.resolve_amp_dtype("off", torch.device("cpu"))
    assert use_amp is False and dt is None
    use_amp_bf, dt_bf = trainer.resolve_amp_dtype("bf16", torch.device("cpu"))
    assert use_amp_bf is True and dt_bf == torch.bfloat16


def test_external_math_benchmark_suite_and_adapters(tmp_path: Path):
    """Verify canonical adapters, JSONL loaders, verifier consistency, and scorecard eval."""
    verifier = SandboxedMathVerifier()
    suites = build_external_benchmark_suite(n_per_suite=8, seed=9001)
    assert tuple(suites.keys()) == BENCHMARK_SUITES

    for name, suite in suites.items():
        assert len(suite.tasks) == 8
        for t in suite.tasks:
            res = verifier.verify(t.target, t.target, mode=t.verify_mode, metadata=t.metadata)
            assert res.is_correct, f"Ground truth failed verifier in {name}: {t.prompt} -> {t.target} ({res.reason})"

    # JSONL overrides & dataset format adapters
    assert extract_gsm8k_answer("Step 1 <<2+3=5>> #### 1,250.") == "1250."[:-1]
    dm = adapt_dm_math_record({"question": "Solve -2*x + 8 = 2 for x.", "answer": "3", "module": "algebra__linear_1d"})
    assert dm.verify_mode == "equation" and dm.prompt == "SOLVE -2*x + 8 = 2"
    gs = adapt_gsm8k_record({"question": "Toys?", "answer": "Buy <<6*5-4=26>> #### 26"})
    assert gs.prompt == "EVAL (6*5-4)" and gs.target == "26"
    ol = adapt_olympiad_record({"prompt": "DIFF (x^2 + 3*x)", "target": "2*x + 3"})
    assert ol.verify_mode == "symbolic"

    jsonl_path = tmp_path / "dm_custom.jsonl"
    jsonl_path.write_text(
        json.dumps({"question": "Calculate 7 * 6 + 3.", "answer": "45"}) + "\n",
        encoding="utf-8",
    )
    loaded = load_jsonl_benchmark(jsonl_path, benchmark_kind="dm_mathematics")
    assert len(loaded) == 1 and loaded[0].prompt == "EVAL 7 * 6 + 3" and loaded[0].target == "45"

    tok = MathCharTokenizer()
    cfg = CratonV2Config(vocab_size=tok.vocab_size, d_model=32, n_heads=2, n_layers=1, symplectic_steps=2)
    model = CratonV2Model(cfg)
    small_suites = build_external_benchmark_suite(n_per_suite=4, seed=9001)
    report = evaluate_external_benchmarks(model, tok, verifier, suites=small_suites, max_new_tokens=8)
    assert set(report["suites"].keys()) == set(BENCHMARK_SUITES)
    assert len(report["suite_fingerprint"]) == 16


def test_versioned_checkpoint_and_eval_card(tmp_path: Path):
    """Verify versioned checkpoint payload, manifest, JSON card, and Markdown scorecard."""
    tok = MathCharTokenizer()
    cfg = CratonV2Config(vocab_size=tok.vocab_size, d_model=32, n_heads=2, n_layers=1, symplectic_steps=2)
    model = CratonV2Model(cfg)
    verifier = SandboxedMathVerifier()
    suites = build_external_benchmark_suite(n_per_suite=4, seed=9001)
    base_eval = evaluate_external_benchmarks(model, tok, verifier, suites=suites, max_new_tokens=6)

    card = build_eval_card(
        run_id="unit_test_run",
        model_name="CratonV2Model",
        config_dict={"d_model": 32, "n_layers": 1},
        param_count=model.count_parameters(),
        seed=42,
        generation=3,
        global_step=300,
        precision="fp16",
        device_name="Tesla T4",
        gradient_checkpointing=True,
        baseline_external_eval=base_eval,
        final_external_eval=base_eval,
        heldout_eval={"accuracy": 0.5, "mean_ce_loss": 0.8},
        sleep_stats={"total_episodes": 12, "total_lemmas": 2},
    )
    saved = save_versioned_checkpoint(
        output_dir=tmp_path,
        model_state_dict=model.state_dict(),
        cfg_obj=cfg,
        genome_obj={"learning_rate": 1.5e-3},
        tokenizer_vocab_size=tok.vocab_size,
        eval_card=card,
    )
    assert saved["best_pt"].exists()
    assert saved["eval_card_json"].exists()
    assert saved["eval_card_md"].exists()
    assert saved["manifest_json"].exists()

    loaded = torch.load(saved["best_pt"], map_location="cpu", weights_only=False)
    assert loaded["checkpoint_version"] == card["checkpoint_version"]
    assert loaded["config"]["d_model"] == 32
    assert "Craton v2 Evaluation Scorecard" in saved["eval_card_md"].read_text(encoding="utf-8")


def test_kaggle_runner_bundle_and_api_client_mocked(tmp_path: Path, monkeypatch):
    """Verify self-contained Kaggle bundle staging, NvidiaTeslaT4 metadata, and API client flow."""
    monkeypatch.setenv("KAGGLE_API_TOKEN", "test-ephemeral-token-value")
    spec = kaggle_runner.KaggleKernelSpec(
        owner="adityadevmahato",
        slug="craton-v2-math-test",
        title="Craton v2 Test Kernel",
        enable_gpu=True,
        enable_internet=False,
        machine_shape="NvidiaTeslaT4",
    )
    script = kaggle_runner.build_kaggle_kernel_script(generations=4, steps_per_gen=50)
    assert "test-ephemeral-token-value" not in script
    assert "_BUNDLE_B64" in script
    compile(script, "<kaggle_script>", "exec")

    staged = kaggle_runner.stage_kernel_bundle(tmp_path / "stage", spec, script)
    assert staged["entry_script"].exists()
    meta = json.loads(staged["metadata"].read_text(encoding="utf-8"))
    assert meta["id"] == "adityadevmahato/craton-v2-math-test"
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"

    staged_nb = kaggle_runner.stage_kernel_bundle(
        tmp_path / "stage_nb",
        kaggle_runner.KaggleKernelSpec(
            owner="adityadevmahato",
            slug="craton-v2-math-test",
            title="Craton v2 Test Kernel",
            kernel_type="notebook",
            machine_shape="NvidiaTeslaT4",
        ),
        script,
    )
    assert staged_nb["entry_script"].suffix == ".ipynb"
    nb_json = json.loads(staged_nb["entry_script"].read_text(encoding="utf-8"))
    assert nb_json["nbformat"] == 4 and len(nb_json["cells"]) == 1

    # Mock Kaggle REST endpoints + signed output URL fetch
    status_calls = []

    class _FakeResp:
        def __init__(self, body: bytes):
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def fake_urlopen(req, timeout=30):
        url = req.full_url
        auth = req.headers.get("Authorization")
        if url.startswith("https://api.kaggle.com/"):
            assert auth == "Bearer test-ephemeral-token-value"
        else:
            # Signed CDN links must NEVER receive the Kaggle Bearer token
            assert auth is None

        if url.endswith("/v1/hello"):
            return _FakeResp(json.dumps({"userName": "adityadevmahato"}).encode())
        if url.endswith("/v1/kernels/push"):
            body = json.loads(req.data.decode("utf-8"))
            assert body["machineShape"] == "NvidiaTeslaT4"
            return _FakeResp(
                json.dumps({"ref": "/code/adityadevmahato/craton-v2-test-kernel", "versionNumber": 1}).encode()
            )
        if "/v1/kernels/status" in url:
            assert "kernelSlug=craton-v2-test-kernel" in url or "kernelSlug=craton-v2-math-test" in url
            status_calls.append(url)
            st = "running" if len(status_calls) == 1 else "complete"
            return _FakeResp(json.dumps({"status": st}).encode())
        if "/v1/kernels/output" in url:
            return _FakeResp(
                json.dumps(
                    {
                        "log": json.dumps([{"stream_name": "stdout", "data": "DONE GPU RUN\n"}]),
                        "files": [
                            {"fileName": "eval_card.json", "url": "https://www.kaggleusercontent.com/signed/eval_card.json"}
                        ],
                    }
                ).encode()
            )
        if "kaggleusercontent.com" in url:
            return _FakeResp(json.dumps({"ok": True}).encode())
        raise AssertionError(f"Unexpected URL: {url}")

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        client = kaggle_runner.KaggleApiClient()
        assert client.who_am_i()["userName"] == "adityadevmahato"
        push_res = client.push_kernel(spec, script)
        assert push_res["versionNumber"] == 1
        st = client.wait_for_kernel("adityadevmahato", "craton-v2-math-test", poll_interval=0, timeout=10)
        assert st["status"] == "complete"
        dl = client.download_outputs("adityadevmahato", "craton-v2-math-test", tmp_path / "dl")
        assert dl["downloaded_files"] == ["eval_card.json"]
        assert (tmp_path / "dl" / "eval_card.json").exists()
        assert "DONE GPU RUN" in (tmp_path / "dl" / "kaggle_run.log").read_text(encoding="utf-8")

        status_calls.clear()
        rc = kaggle_runner.main(
            [
                "run",
                "--slug",
                "craton-v2-math-test",
                "--title",
                "Craton v2 Test Kernel",
                "--poll-interval",
                "0",
                "--output-dir",
                str(tmp_path / "dl_cli"),
            ]
        )
        assert rc == 0
        assert (tmp_path / "dl_cli" / "eval_card.json").exists()
