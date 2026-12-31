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
from craton_v2.math_world.conjecture import AlgebraicOperator, ConjectureEngine
from craton_v2.code_world.tasks import CodeWorld
from craton_v2.code_world.verifier import SandboxedCodeVerifier
from craton_v2.bridge.cortex import (
    CratonCoreBackend,
    HybridNeuroSymbolicCortex,
    RuleGuidedPlannerBackend,
)

app = Flask(__name__)

ROOT_DIR = Path(__file__).resolve().parent
SHOOTOUT_PATH = ROOT_DIR / "craton_v2" / "experiments" / "latest_shootout.json"
TRANSFER_PATH = ROOT_DIR / "craton_v2" / "experiments" / "latest_cross_world_transfer.json"
CHECKPOINT_PATH = ROOT_DIR / "checkpoints" / "craton_v2_math.pt"


class CratonRuntime:
    """In-process Craton v2 Math World, Code World & Hybrid Cortex for the Omni-Dashboard."""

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
        return {
            "train_ce": round(last_ce, 4),
            "promoted": promoted,
            "heldout_acc": round(report.accuracy, 4),
            "heldout_ce": round(report.mean_ce_loss, 4),
            "mean_step_reward": round(sum(step_rewards) / max(1, len(step_rewards)), 4),
            "laws_proven": len(self.laws_proven),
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

    # Command: /evolve [steps]
    if user_message.startswith("/evolve"):
        parts = user_message.split()
        steps = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 40
        res = RUNTIME.run_self_play_pulse(steps=steps)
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
        res = RUNTIME.cortex.solve(ct.prompt, code_task=ct, max_repair_rounds=1)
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
        body = user_message[len("/verify-code ") :]
        if "||" not in body:
            return jsonify({"response": "Usage: /verify-code <c|py> || <code>", "type": "terminal_error"})
        lang_part, code_part = body.split("||", 1)
        lang_key = lang_part.strip().lower()
        lang = "python" if lang_key in ("py", "python") else ("c" if lang_key == "c" else "")
        if not lang:
            return jsonify({"response": "Supported languages: c, py", "type": "terminal_error"})
        vr = RUNTIME.code_verifier.verify(code_part.strip(), language=lang)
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
