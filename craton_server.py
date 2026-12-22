import json
import os
from pathlib import Path
import random
from flask import Flask, render_template, request, jsonify
import torch

from craton_v2.core.models import CratonV2Config, CratonV2Model
from craton_v2.math_world.tokenizer import MathCharTokenizer
from craton_v2.math_world.verifier import SandboxedMathVerifier
from craton_v2.math_world.curriculum import MathWorld, OpenEndedMathCurriculum, MathTask
from craton_v2.math_world.sleep import WakeSleepConsolidator
from craton_v2.math_world.evolution import GodelSelfUpdater, LawGenome

app = Flask(__name__)

ROOT_DIR = Path(__file__).resolve().parent
SHOOTOUT_PATH = ROOT_DIR / "craton_v2" / "experiments" / "latest_shootout.json"
CHECKPOINT_PATH = ROOT_DIR / "checkpoints" / "craton_v2_math.pt"


class CratonRuntime:
    """In-process Craton v2 Math World Engine for the Omni-Dashboard."""

    def __init__(self):
        self.tokenizer = MathCharTokenizer()
        self.verifier = SandboxedMathVerifier()
        self.world = MathWorld(seed=42)
        self.curriculum = OpenEndedMathCurriculum(self.world, max_complexity=5, seed=42)
        self.sleep = WakeSleepConsolidator(vsa_dim=256, ewc_weight=40.0)
        self.updater = GodelSelfUpdater(self.tokenizer, self.verifier)
        self.genome = LawGenome()
        self.cfg = CratonV2Config(
            vocab_size=self.tokenizer.vocab_size,
            d_model=48,
            n_heads=4,
            n_layers=2,
            max_seq_len=160,
            symplectic_steps=4,
        )
        self.model = CratonV2Model(self.cfg)
        if CHECKPOINT_PATH.exists():
            try:
                self.model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True))
            except Exception:
                pass
        self.heldout = [self.world.sample_task(f, c) for f in self.world.FAMILIES for c in (1, 2)]
        self._bootstrapped = False

    def ensure_bootstrapped(self) -> None:
        if not self._bootstrapped:
            self.updater.try_promote(self.model, self.genome, self.heldout)
            self._bootstrapped = True

    @torch.no_grad()
    def infer(self, prompt: str, max_new_tokens: int = 24) -> tuple[str, float]:
        self.model.eval()
        p_ids = [self.tokenizer.bos_id] + self.tokenizer.encode(prompt) + [self.tokenizer.ans_id]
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

    def run_self_play_pulse(self, steps: int = 40) -> dict:
        self.ensure_bootstrapped()
        tasks = self.curriculum.sample_frontier_batch(batch_size=32)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.genome.learning_rate, weight_decay=1e-2)
        self.model.train()
        last_ce = 0.0
        for _ in range(max(5, min(200, steps))):
            batch = random.choices(tasks, k=8)
            x, y = self.tokenizer.collate_batch([(t.prompt, t.target) for t in batch], max_len=160)
            opt.zero_grad(set_to_none=True)
            out = self.model(x, y)
            loss = out["loss"] + self.sleep.ewc.penalty(self.model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            last_ce = float(out["ce_loss"].item())

        for t in tasks[:12]:
            pred, _ = self.infer(t.prompt)
            ver = self.verifier.verify(pred, t.target, mode=t.verify_mode, metadata=t.metadata)
            self.curriculum.record_outcome(t.family, t.complexity, ver.is_correct, last_ce)
            self.sleep.record_wake_win(t.prompt, t.target, t.family, t.complexity)

        anchors = [
            self.tokenizer.collate_batch([(t.prompt, t.target) for t in tasks[i : i + 8]], max_len=160)
            for i in range(0, 16, 8)
        ]
        sleep_stats = self.sleep.sleep_cycle(model=self.model, anchor_batches=anchors)
        promoted, report = self.updater.try_promote(self.model, self.genome, self.heldout)
        return {
            "train_ce": round(last_ce, 4),
            "promoted": promoted,
            "heldout_acc": round(report.accuracy, 4),
            "heldout_ce": round(report.mean_ce_loss, 4),
            "sleep": sleep_stats,
        }


RUNTIME = CratonRuntime()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def status():
    RUNTIME.ensure_bootstrapped()
    report_data = None
    if SHOOTOUT_PATH.exists():
        try:
            report_data = json.loads(SHOOTOUT_PATH.read_text(encoding="utf-8"))
        except Exception:
            report_data = None

    inc = RUNTIME.updater.incumbent_report
    return jsonify(
        {
            "engine": "Craton v2 Math-Physics Core",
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
                {"name": l.name, "pattern": l.pattern, "occurrences": l.occurrences, "savings_bits": l.mdl_savings_bits}
                for l in RUNTIME.sleep.library.lemmas
            ],
            "incumbent": {
                "accuracy": inc.accuracy if inc else 0.0,
                "ce_loss": inc.mean_ce_loss if inc else 0.0,
                "ponder_cost": inc.mean_ponder_cost if inc else 0.0,
            },
            "curriculum": RUNTIME.curriculum.summary(),
            "shootout": report_data,
        }
    )


@app.route("/api/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    user_message = str(payload.get("message", "")).strip()
    if not user_message:
        return jsonify({"response": "Empty prompt.", "type": "terminal_error"}), 400

    # Command: /verify <expr> == <target>
    if user_message.startswith("/verify "):
        body = user_message[len("/verify ") :]
        if "==" not in body:
            return jsonify({"response": "Usage: /verify <expr> == <target>", "type": "terminal_error"})
        left, right = body.split("==", 1)
        res = RUNTIME.verifier.verify(left.strip(), right.strip(), mode="symbolic")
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

    # Command: /challenge [family] [complexity]
    if user_message.startswith("/challenge"):
        parts = user_message.split()
        fam = parts[1] if len(parts) > 1 and parts[1] in MathWorld.FAMILIES else None
        comp = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 2
        task: MathTask = RUNTIME.world.sample_task(family=fam, complexity=comp)
        pred, ponder = RUNTIME.infer(task.prompt)
        ver = RUNTIME.verifier.verify(pred, task.target, mode=task.verify_mode, metadata=task.metadata)
        hits = RUNTIME.sleep.vsa_bank.retrieve(task.prompt, top_k=1)
        hit_note = f"\nVSA Recall: {hits[0]['prompt']} -> {hits[0]['solution']}" if hits else ""
        return jsonify(
            {
                "response": (
                    f"[MATH WORLD CHALLENGE: {task.family} | Tier {task.complexity}]\n"
                    f"Prompt: {task.prompt}\n"
                    f"Craton Neural Prediction: '{pred}' (ponder={ponder})\n"
                    f"SymPy Ground Truth: {task.target}\n"
                    f"Verifier Verdict: {'PASS' if ver.is_correct else 'FAIL'} ({ver.reason})"
                    f"{hit_note}"
                ),
                "type": "terminal" if ver.is_correct else "chat",
            }
        )

    # Command: /evolve [steps]
    if user_message.startswith("/evolve"):
        parts = user_message.split()
        steps = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 40
        res = RUNTIME.run_self_play_pulse(steps=steps)
        return jsonify(
            {
                "response": (
                    f"[SELF-PLAY PULSE COMPLETE]\n"
                    f"Train CE: {res['train_ce']} | Held-Out Acc: {res['heldout_acc']*100:.1f}% (CE={res['heldout_ce']})\n"
                    f"Godel Proof Gate Promoted: {res['promoted']}\n"
                    f"VSA Episodes: {res['sleep']['total_episodes']} | "
                    f"Lemmas: {res['sleep']['total_lemmas']} (MDL saved {res['sleep']['total_mdl_savings_bits']} bits)"
                ),
                "type": "terminal",
            }
        )

    # Command: /help
    if user_message == "/help":
        return jsonify(
            {
                "response": (
                    "Craton v2 Math Lab Commands:\n"
                    "  /challenge [family] [tier]  - Sample a math world problem & test Craton\n"
                    "     families: arith_tree, modular_ring, linear_eq, symbolic_calc, tropical_dp, custom_game\n"
                    "  /verify <expr> == <target>  - Run AST-sandboxed SymPy equivalence proof\n"
                    "  /evolve [steps]             - Run Wake -> Verify -> Sleep MDL -> Godel Proof Gate cycle\n"
                    "  Or type any math prompt (e.g. EVAL (3 + 4) * 2) to query neural inference + VSA memory."
                ),
                "type": "terminal",
            }
        )

    # Standard Neural + VSA Math Query
    pred, ponder = RUNTIME.infer(user_message)
    hits = RUNTIME.sleep.vsa_bank.retrieve(user_message, top_k=2)
    expr_to_check = user_message.replace("EVAL ", "").strip()
    parsed, parse_msg = RUNTIME.verifier.parse_safe_expr(expr_to_check)
    sympy_line = f"\nSymPy Exact Evaluation: {parsed}" if parsed is not None else ""
    vsa_line = (
        "\nVSA Episodic Recall:\n  " + "\n  ".join(f"{h['prompt']} => {h['solution']} (sim={h['similarity']:.2f})" for h in hits)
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
