from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

import torch

from craton_v2.math_world.curriculum import OpenEndedMathCurriculum
from craton_v2.math_world.evolution import EvaluationReport, GodelSelfUpdater, LawGenome
from craton_v2.math_world.sleep import LearnedLemma, WakeSleepConsolidator


SCHEMA_VERSION = "craton.brain_state.v1"


def _has_safetensors() -> bool:
    return importlib.util.find_spec("safetensors") is not None


def _save_tensor_dict(tensors: dict[str, torch.Tensor], target_stem: Path, prefer_safetensors: bool = True) -> tuple[Path, str]:
    """Atomically save a flat dict of tensors as .safetensors (preferred) or weights-only .pt."""
    cpu_tensors = {k: v.detach().cpu().clone().contiguous() for k, v in tensors.items() if isinstance(v, torch.Tensor)}
    target_stem.parent.mkdir(parents=True, exist_ok=True)
    if prefer_safetensors and _has_safetensors():
        from safetensors.torch import save_file

        final_path = target_stem.with_suffix(".safetensors")
        tmp_path = target_stem.with_suffix(".safetensors.tmp")
        save_file(cpu_tensors, str(tmp_path))
        os.replace(tmp_path, final_path)
        return final_path, "safetensors"

    final_path = target_stem.with_suffix(".pt")
    tmp_path = target_stem.with_suffix(".pt.tmp")
    torch.save(cpu_tensors, tmp_path)
    os.replace(tmp_path, final_path)
    return final_path, "pt"


def _load_tensor_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


class BrainStateStore:
    """Persistent SQLite + safetensors/PyTorch store for Craton v2's complete cognitive state.

    Persists across restarts:
      - `EpisodicVSABank` (episodes, deterministic key vectors, fixed-size hologram tensor)
      - `SymbolicLibrary` (`LearnedLemma` templates & `<M0>..<M15>` macro tokens)
      - `WakeSleepConsolidator.verified_buffer` & `EWCRegularizer` (normalized Fisher + anchors)
      - `OpenEndedMathCurriculum` MAP-Elites behavioral archive
      - `GodelSelfUpdater` incumbent genome, incumbent report, incumbent weights, and lineage
      - `ConjectureEngine` proven algebraic laws
      - Live model weights (`.safetensors` preferred, safe `weights_only=True` `.pt` fallback)
    """

    DB_NAME = "brain_state.db"

    def __init__(self, state_dir: str | Path):
        self.state_dir = Path(state_dir)
        self.db_path = self.state_dir / self.DB_NAME

    def exists(self) -> bool:
        return self.db_path.exists()

    def _connect(self) -> sqlite3.Connection:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema(conn)
        return conn

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS vsa_episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                problem TEXT NOT NULL,
                solution TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                key_vector BLOB NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS verified_buffer (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                solution TEXT NOT NULL,
                family TEXT NOT NULL,
                complexity INTEGER NOT NULL,
                derivation TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS lemmas (
                idx INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                pattern TEXT NOT NULL,
                occurrences INTEGER NOT NULL,
                mdl_savings_bits REAL NOT NULL,
                macro_token TEXT NOT NULL,
                params_json TEXT NOT NULL,
                size INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS curriculum_archive (
                family TEXT NOT NULL,
                complexity INTEGER NOT NULL,
                attempts REAL NOT NULL,
                solve_ema REAL NOT NULL,
                last_loss REAL NOT NULL,
                compression_progress REAL NOT NULL,
                PRIMARY KEY (family, complexity)
            );

            CREATE TABLE IF NOT EXISTS godel_lineage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                promoted INTEGER NOT NULL,
                reason TEXT NOT NULL,
                accuracy REAL,
                mean_ce_loss REAL,
                mean_ponder_cost REAL,
                mdl_penalty REAL,
                mean_step_reward REAL,
                solved_count INTEGER,
                total_count INTEGER,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS proven_laws (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                operator_sig TEXT NOT NULL,
                law_name TEXT NOT NULL,
                certificate TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

    def save(
        self,
        *,
        model: torch.nn.Module | None = None,
        config_dict: dict[str, Any] | None = None,
        sleep: WakeSleepConsolidator | None = None,
        curriculum: OpenEndedMathCurriculum | None = None,
        updater: GodelSelfUpdater | None = None,
        laws_proven: list[dict[str, str]] | None = None,
        prefer_safetensors: bool = True,
    ) -> dict[str, Any]:
        """Atomically persist Craton's weights, memory, lemmas, curriculum, and Gödel lineage."""
        now = datetime.now(timezone.utc).isoformat()
        meta_updates: dict[str, str] = {
            "schema_version": SCHEMA_VERSION,
            "updated_at": now,
        }
        if config_dict is not None:
            meta_updates["config_json"] = json.dumps(config_dict, sort_keys=True)

        if model is not None:
            model_path, fmt = _save_tensor_dict(
                model.state_dict(), self.state_dir / "model_weights", prefer_safetensors=prefer_safetensors
            )
            meta_updates["model_weights_file"] = model_path.name
            meta_updates["checkpoint_format"] = fmt
            meta_updates["param_count"] = str(sum(p.numel() for p in model.parameters()))

        if sleep is not None:
            holo_path, holo_fmt = _save_tensor_dict(
                {"hologram": sleep.vsa_bank.hologram},
                self.state_dir / "vsa_hologram",
                prefer_safetensors=prefer_safetensors,
            )
            meta_updates["vsa_hologram_file"] = holo_path.name
            meta_updates["vsa_hologram_format"] = holo_fmt
            meta_updates["vsa_dim"] = str(sleep.vsa_bank.dim)

            if sleep.ewc.fisher:
                ewc_tensors: dict[str, torch.Tensor] = {}
                for name, t in sleep.ewc.fisher.items():
                    ewc_tensors[f"fisher::{name}"] = t
                for name, t in sleep.ewc.anchor_params.items():
                    ewc_tensors[f"anchor::{name}"] = t
                ewc_path, ewc_fmt = _save_tensor_dict(
                    ewc_tensors, self.state_dir / "ewc_state", prefer_safetensors=prefer_safetensors
                )
                meta_updates["ewc_state_file"] = ewc_path.name
                meta_updates["ewc_state_format"] = ewc_fmt
                meta_updates["ewc_weight"] = str(sleep.ewc.penalty_weight)

        if updater is not None:
            meta_updates["incumbent_genome_json"] = json.dumps(asdict(updater.incumbent_genome), sort_keys=True)
            if updater.incumbent_report is not None:
                meta_updates["incumbent_report_json"] = json.dumps(asdict(updater.incumbent_report), sort_keys=True)
            if updater.incumbent_state is not None:
                inc_path, _ = _save_tensor_dict(
                    updater.incumbent_state,
                    self.state_dir / "godel_incumbent",
                    prefer_safetensors=prefer_safetensors,
                )
                meta_updates["godel_incumbent_file"] = inc_path.name

        counts = {
            "episodes": 0,
            "verified_buffer": 0,
            "lemmas": 0,
            "curriculum_cells": 0,
            "lineage": 0,
            "proven_laws": 0,
        }

        conn = self._connect()
        try:
            with conn:
                for k, v in meta_updates.items():
                    conn.execute(
                        "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (k, v),
                    )

                if sleep is not None:
                    conn.execute("DELETE FROM vsa_episodes")
                    for ep, kvec in zip(sleep.vsa_bank.episodes, sleep.vsa_bank._key_vectors):
                        kbytes = kvec.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
                        conn.execute(
                            "INSERT INTO vsa_episodes (problem, solution, metadata_json, key_vector, created_at) VALUES (?, ?, ?, ?, ?)",
                            (
                                str(ep.get("problem", "")),
                                str(ep.get("solution", "")),
                                json.dumps(ep.get("metadata", {})),
                                kbytes,
                                now,
                            ),
                        )
                    counts["episodes"] = len(sleep.vsa_bank.episodes)

                    conn.execute("DELETE FROM verified_buffer")
                    for item in sleep.verified_buffer:
                        conn.execute(
                            "INSERT INTO verified_buffer (prompt, solution, family, complexity, derivation) VALUES (?, ?, ?, ?, ?)",
                            (
                                str(item.get("prompt", "")),
                                str(item.get("solution", "")),
                                str(item.get("family", "")),
                                int(item.get("complexity", 1)),
                                str(item.get("derivation", "")),
                            ),
                        )
                    counts["verified_buffer"] = len(sleep.verified_buffer)

                    conn.execute("DELETE FROM lemmas")
                    for idx, lem in enumerate(sleep.library.lemmas):
                        conn.execute(
                            "INSERT INTO lemmas (idx, name, pattern, occurrences, mdl_savings_bits, macro_token, params_json, size) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                idx,
                                lem.name,
                                lem.pattern,
                                int(lem.occurrences),
                                float(lem.mdl_savings_bits),
                                lem.macro_token,
                                json.dumps(lem.params),
                                int(lem.size),
                            ),
                        )
                    counts["lemmas"] = len(sleep.library.lemmas)

                if curriculum is not None:
                    conn.execute("DELETE FROM curriculum_archive")
                    for (fam, tier), cell in curriculum.archive.items():
                        conn.execute(
                            "INSERT INTO curriculum_archive (family, complexity, attempts, solve_ema, last_loss, compression_progress) VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                str(fam),
                                int(tier),
                                float(cell["attempts"]),
                                float(cell["solve_ema"]),
                                float(cell["last_loss"]),
                                float(cell["compression_progress"]),
                            ),
                        )
                    counts["curriculum_cells"] = len(curriculum.archive)

                if updater is not None:
                    conn.execute("DELETE FROM godel_lineage")
                    for entry in updater.history:
                        rep = entry.get("report", {})
                        conn.execute(
                            """
                            INSERT INTO godel_lineage (
                                promoted, reason, accuracy, mean_ce_loss, mean_ponder_cost,
                                mdl_penalty, mean_step_reward, solved_count, total_count,
                                report_json, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                1 if entry.get("promoted") else 0,
                                str(entry.get("reason", "")),
                                rep.get("accuracy"),
                                rep.get("mean_ce_loss"),
                                rep.get("mean_ponder_cost"),
                                rep.get("mdl_penalty"),
                                rep.get("mean_step_reward"),
                                rep.get("solved_count"),
                                rep.get("total_count"),
                                json.dumps(rep),
                                now,
                            ),
                        )
                    counts["lineage"] = len(updater.history)

                if laws_proven is not None:
                    conn.execute("DELETE FROM proven_laws")
                    for law in laws_proven:
                        conn.execute(
                            "INSERT INTO proven_laws (operator_sig, law_name, certificate, created_at) VALUES (?, ?, ?, ?)",
                            (
                                str(law.get("operator", "")),
                                str(law.get("law", "")),
                                str(law.get("certificate", "")),
                                now,
                            ),
                        )
                    counts["proven_laws"] = len(laws_proven)
        finally:
            conn.close()

        return {
            "state_dir": str(self.state_dir),
            "db_path": str(self.db_path),
            "schema_version": SCHEMA_VERSION,
            "checkpoint_format": meta_updates.get("checkpoint_format", ""),
            "updated_at": now,
            "counts": counts,
        }

    def load(
        self,
        *,
        model: torch.nn.Module | None = None,
        sleep: WakeSleepConsolidator | None = None,
        curriculum: OpenEndedMathCurriculum | None = None,
        updater: GodelSelfUpdater | None = None,
    ) -> dict[str, Any]:
        """Restore Craton's weights, memory, lemmas, curriculum, Gödel lineage, and proven laws."""
        if not self.exists():
            return {"restored": False, "state_dir": str(self.state_dir), "reason": "no_database"}

        conn = self._connect()
        try:
            meta_rows = conn.execute("SELECT key, value FROM meta").fetchall()
            meta = {row["key"]: row["value"] for row in meta_rows}
            ep_rows = conn.execute("SELECT problem, solution, metadata_json, key_vector FROM vsa_episodes ORDER BY id ASC").fetchall()
            buf_rows = conn.execute("SELECT prompt, solution, family, complexity, derivation FROM verified_buffer ORDER BY id ASC").fetchall()
            lem_rows = conn.execute("SELECT * FROM lemmas ORDER BY idx ASC").fetchall()
            cur_rows = conn.execute("SELECT * FROM curriculum_archive").fetchall()
            lin_rows = conn.execute("SELECT * FROM godel_lineage ORDER BY id ASC").fetchall()
            law_rows = conn.execute("SELECT operator_sig, law_name, certificate FROM proven_laws ORDER BY id ASC").fetchall()
        finally:
            conn.close()

        model_loaded = False
        if model is not None and meta.get("model_weights_file"):
            mpath = self.state_dir / meta["model_weights_file"]
            if mpath.exists():
                state = _load_tensor_dict(mpath)
                model.load_state_dict(state)
                model_loaded = True

        if sleep is not None:
            saved_dim = int(meta.get("vsa_dim", sleep.vsa_bank.dim))
            sleep.vsa_bank.dim = saved_dim
            sleep.vsa_bank.episodes = []
            sleep.vsa_bank._key_vectors = []
            for row in ep_rows:
                kvec = torch.frombuffer(bytearray(row["key_vector"]), dtype=torch.float32).clone()
                sleep.vsa_bank._key_vectors.append(kvec)
                sleep.vsa_bank.episodes.append(
                    {
                        "problem": row["problem"],
                        "solution": row["solution"],
                        "metadata": json.loads(row["metadata_json"]),
                    }
                )

            if meta.get("vsa_hologram_file"):
                hpath = self.state_dir / meta["vsa_hologram_file"]
                if hpath.exists():
                    holo_dict = _load_tensor_dict(hpath)
                    if "hologram" in holo_dict:
                        sleep.vsa_bank.hologram = holo_dict["hologram"].clone()

            if meta.get("ewc_state_file"):
                epath = self.state_dir / meta["ewc_state_file"]
                if epath.exists():
                    ewc_dict = _load_tensor_dict(epath)
                    sleep.ewc.fisher = {}
                    sleep.ewc.anchor_params = {}
                    for k, v in ewc_dict.items():
                        if k.startswith("fisher::"):
                            sleep.ewc.fisher[k[len("fisher::") :]] = v.clone()
                        elif k.startswith("anchor::"):
                            sleep.ewc.anchor_params[k[len("anchor::") :]] = v.clone()
                    if "ewc_weight" in meta:
                        sleep.ewc.penalty_weight = float(meta["ewc_weight"])

            sleep.verified_buffer = [
                {
                    "prompt": row["prompt"],
                    "solution": row["solution"],
                    "family": row["family"],
                    "complexity": int(row["complexity"]),
                    "derivation": row["derivation"],
                }
                for row in buf_rows
            ]

            sleep.library.lemmas = [
                LearnedLemma(
                    name=row["name"],
                    pattern=row["pattern"],
                    occurrences=int(row["occurrences"]),
                    mdl_savings_bits=float(row["mdl_savings_bits"]),
                    macro_token=row["macro_token"],
                    params=json.loads(row["params_json"]),
                    size=int(row["size"]),
                )
                for row in lem_rows
            ]

        if curriculum is not None and cur_rows:
            for row in cur_rows:
                curriculum.archive[(row["family"], int(row["complexity"]))] = {
                    "attempts": float(row["attempts"]),
                    "solve_ema": float(row["solve_ema"]),
                    "last_loss": float(row["last_loss"]),
                    "compression_progress": float(row["compression_progress"]),
                }

        if updater is not None:
            if meta.get("incumbent_genome_json"):
                updater.incumbent_genome = LawGenome(**json.loads(meta["incumbent_genome_json"]))
            if meta.get("incumbent_report_json"):
                updater.incumbent_report = EvaluationReport(**json.loads(meta["incumbent_report_json"]))
            if meta.get("godel_incumbent_file"):
                ipath = self.state_dir / meta["godel_incumbent_file"]
                if ipath.exists():
                    updater.incumbent_state = _load_tensor_dict(ipath)
            updater.history = [
                {
                    "promoted": bool(row["promoted"]),
                    "reason": row["reason"],
                    "report": json.loads(row["report_json"]),
                }
                for row in lin_rows
            ]

        laws_proven = [
            {
                "operator": row["operator_sig"],
                "law": row["law_name"],
                "certificate": row["certificate"],
            }
            for row in law_rows
        ]

        return {
            "restored": True,
            "state_dir": str(self.state_dir),
            "schema_version": meta.get("schema_version", ""),
            "checkpoint_format": meta.get("checkpoint_format", ""),
            "updated_at": meta.get("updated_at", ""),
            "model_loaded": model_loaded,
            "counts": {
                "episodes": len(ep_rows),
                "verified_buffer": len(buf_rows),
                "lemmas": len(lem_rows),
                "curriculum_cells": len(cur_rows),
                "lineage": len(lin_rows),
                "proven_laws": len(law_rows),
            },
            "laws_proven": laws_proven,
        }

    def inspect_summary(self) -> dict[str, Any]:
        """Lightweight read-only status inspection without mutating in-memory objects."""
        if not self.exists():
            return {"exists": False, "state_dir": str(self.state_dir)}
        conn = self._connect()
        try:
            meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta").fetchall()}
            counts = {}
            for tbl in ("vsa_episodes", "verified_buffer", "lemmas", "curriculum_archive", "godel_lineage", "proven_laws"):
                counts[tbl] = int(conn.execute(f"SELECT COUNT(*) AS c FROM {tbl}").fetchone()["c"])
        finally:
            conn.close()
        return {
            "exists": True,
            "state_dir": str(self.state_dir),
            "schema_version": meta.get("schema_version", ""),
            "checkpoint_format": meta.get("checkpoint_format", ""),
            "updated_at": meta.get("updated_at", ""),
            "counts": counts,
        }
