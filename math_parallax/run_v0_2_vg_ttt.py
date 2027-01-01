#!/usr/bin/env python3
"""PRE-NANO-027: Math-PARALLAX v0.2 — Verifier-Gated In-Place LoRA TTT (VG-TTT).

Tests whether lightweight Verifier-Gated In-Place LoRA Test-Time Training
(MLX LoRA on Qwen3-4B-Instruct-2507-4bit) closes the 81.3% -> 22.9%
Informal-to-Formal Gap discovered in RES-NANO-026 and unlocks full-twin
mechanical resolution on the EXACT same 48 held-out Math-PARALLAX v0.1
test propositions under the EXACT same <= 4 Lean-call budget.

Strict anti-leakage protocol:
  1. Toy Kernel-Syntax Seeds (10 tiny examples, all constants <= 5) teach ONLY
     standalone zero-import Lean v4.37.1 core syntax (`sq_nonneg`, `grind`,
     `decide`, `Int.mul_le_mul`). The EXACT SAME 10 examples are given to
     Arm A (Frozen 5-Shot Prompted Control) AND to VG-TTT Iteration-0 warmup.
  2. Unlabeled Disjoint Practice Stream (20 twins = 40 propositions, 100%
     disjoint roots/primes/tuples from held-out v0.1): ZERO ground-truth labels
     are ever exposed! Only Lean v4.37.1 compiler pass/fail gates admission into
     the Verifier-Gated Replay Buffer for Iteration-2 LoRA TTT.
  3. Blind Held-Out Evaluation on the EXACT 48 shuffled Math-PARALLAX v0.1 test
     propositions (seed=42, <=4 Lean calls max) across:
       - Arm A: Frozen 5-Shot Prompted Qwen3-4B, Dual-Sided (NO LoRA TTT)
       - Arm B: VG-TTT LoRA Qwen3-4B, One-Sided Prover ONLY
       - Arm C: VG-TTT LoRA Qwen3-4B, Dual-Sided Prover-Refuter + PARALLAX
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import pathlib
import random
import subprocess
import sys
import time

import mlx_lm
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from math_parallax.run_pilot_qwen4b import (
    LEAN_BIN,
    MODEL_ID,
    extract_tactic_body,
    verify_lean,
)

PY_BIN = sys.executable

SYS_CONCISE_PROVE = (
    "You are an expert standalone zero-import Lean v4.37.1 theorem prover (NO Mathlib, NO `ring`, NO `nlinarith`).\n"
    "In scope: `sq_nonneg (a : Int) : a * a ≥ 0`. Core tactics: `intro`, `have`, `grind`, `omega`, `decide`, "
    "`rcases`, `by_cases`, `rw`, `exact`, `Int.mul_le_mul`, `Int.neg_mul_neg`, `Nat.mul_mod`, `Nat.mod_lt`.\n"
    "Output ONLY the Lean proof inside a single ```lean ... ``` block."
)

SYS_CONCISE_REFUTE = (
    "You are an expert standalone zero-import Lean v4.37.1 refuter (NO Mathlib).\n"
    "Prove `¬ (<STATEMENT>)` by instantiating an explicit concrete integer/Nat counterexample witness and closing with `omega`.\n"
    "Output ONLY the Lean proof inside a single ```lean ... ``` block."
)


def build_toy_syntax_seeds() -> list[dict]:
    """10 tiny generic standalone Lean v4.37.1 syntax seeds (all roots/primes <= 5, zero benchmark overlap)."""
    seeds = [
        # 5 Proof idioms (constants <= 5)
        {
            "mode": "PROVE",
            "statement": "∀ n : Int, n * n - 6 * n + 10 > 0",
            "proof": (
                "  intro n\n"
                "  have h := sq_nonneg (n - 3)\n"
                "  have eq : n * n - 6 * n + 10 = (n - 3) * (n - 3) + 1 := by grind\n"
                "  omega"
            ),
        },
        {
            "mode": "PROVE",
            "statement": "∀ x y : Int, x * x - 4 * x + y * y - 6 * y + 14 > 0",
            "proof": (
                "  intro x y\n"
                "  have hx := sq_nonneg (x - 2)\n"
                "  have hy := sq_nonneg (y - 3)\n"
                "  have ex : (x - 2) * (x - 2) = x * x - 4 * x + 4 := by grind\n"
                "  have ey : (y - 3) * (y - 3) = y * y - 6 * y + 9 := by grind\n"
                "  omega"
            ),
        },
        {
            "mode": "PROVE",
            "statement": "∀ x y : Int, 4 * x * x - 12 * x * y + 9 * y * y - 20 * x + 30 * y + 26 > 0",
            "proof": (
                "  intro x y\n"
                "  have h := sq_nonneg (2 * x - 3 * y - 5)\n"
                "  have ex : (2 * x - 3 * y - 5) * (2 * x - 3 * y - 5) = 4 * x * x - 12 * x * y + 9 * y * y - 20 * x + 30 * y + 25 := by grind\n"
                "  omega"
            ),
        },
        {
            "mode": "PROVE",
            "statement": "∀ n : Nat, (n * n) % 5 ≠ 2",
            "proof": (
                "  intro n\n"
                "  have hred : (n * n) % 5 = ((n % 5) * (n % 5)) % 5 := by rw [Nat.mul_mod]\n"
                "  rw [hred]\n"
                "  have hlt : n % 5 < 5 := Nat.mod_lt n (by omega)\n"
                "  have hall : ∀ k : Fin 5, (k.val * k.val) % 5 ≠ 2 := by decide\n"
                "  exact hall ⟨n % 5, hlt⟩"
            ),
        },
        {
            "mode": "PROVE",
            "statement": "∀ n : Int, n * n ≠ 10",
            "proof": (
                "  intro n h\n"
                "  have hpos : n ≥ 4 ∨ n ≤ -4 ∨ (n ≥ -3 ∧ n ≤ 3) := by omega\n"
                "  rcases hpos with h1 | h2 | ⟨h3, h4⟩\n"
                "  · have : n * n ≥ 4 * 4 := Int.mul_le_mul h1 h1 (by omega) (by omega)\n"
                "    omega\n"
                "  · have h2' : -n ≥ 4 := by omega\n"
                "    have : (-n) * (-n) ≥ 4 * 4 := Int.mul_le_mul h2' h2' (by omega) (by omega)\n"
                "    have hneg : (-n) * (-n) = n * n := Int.neg_mul_neg n n\n"
                "    omega\n"
                "  · have habs : n * n ≤ 3 * 3 := by\n"
                "      by_cases hn : n ≥ 0\n"
                "      · exact Int.mul_le_mul h4 h4 hn (by omega)\n"
                "      · have hn2 : -n ≥ 0 := by omega\n"
                "        have hn3 : -n ≤ 3 := by omega\n"
                "        have hm := Int.mul_le_mul hn3 hn3 hn2 (by omega)\n"
                "        rw [Int.neg_mul_neg] at hm; exact hm\n"
                "    omega"
            ),
        },
        # 5 Refutation idioms (constants <= 5)
        {
            "mode": "REFUTE",
            "statement": "¬ (∀ n : Int, n * n - 6 * n + 9 > 0)",
            "proof": "  intro h\n  have h0 := h 3\n  omega",
        },
        {
            "mode": "REFUTE",
            "statement": "¬ (∀ x y : Int, x * x - 4 * x + y * y - 6 * y + 13 > 0)",
            "proof": "  intro h\n  have h0 := h 2 3\n  omega",
        },
        {
            "mode": "REFUTE",
            "statement": "¬ (∀ x y : Int, 4 * x * x - 12 * x * y + 9 * y * y - 20 * x + 30 * y + 25 > 0)",
            "proof": "  intro h\n  have h0 := h 4 1\n  omega",
        },
        {
            "mode": "REFUTE",
            "statement": "¬ (∀ n : Nat, (n * n) % 5 ≠ 4)",
            "proof": "  intro h\n  have h0 := h 2\n  omega",
        },
        {
            "mode": "REFUTE",
            "statement": "¬ (∀ n : Int, n * n ≠ 9)",
            "proof": "  intro h\n  exact h 3 (by omega)",
        },
    ]
    # Verify every single toy seed compiles cleanly in Lean v4.37.1!
    for idx, s in enumerate(seeds):
        ok, err = verify_lean(s["statement"], s["proof"])
        assert ok, f"Toy seed {idx} failed Lean check: {err}"
    return seeds


def build_disjoint_stream(test_bench: dict) -> list[dict]:
    """Build 20 disjoint minimal-edit twins (40 propositions) with 0% overlap with held-out v0.1."""
    test_stmts = {tw["p_true"] for tw in test_bench["twins"]} | {tw["p_false"] for tw in test_bench["twins"]}
    twins = []

    # 1. Quadratic completion (disjoint roots: test has 57,63,73,89,107,131)
    for idx, r in enumerate([52, 59, 68, 77, 94], start=1):
        twins.append({
            "id": f"st_sq_{idx:02d}", "family": "quadratic_completion",
            "p_true": f"∀ n : Int, n * n - {2*r} * n + {r*r + 1} > 0",
            "p_false": f"∀ n : Int, n * n - {2*r} * n + {r*r} > 0",
        })

    # 2. Two-var SoS (disjoint pairs: test has (53,61),(67,59),(71,83),(97,64))
    for idx, (a, b) in enumerate([(52, 58), (55, 63), (62, 74), (75, 81)], start=1):
        c_f = a * a + b * b
        twins.append({
            "id": f"st_sos2_{idx:02d}", "family": "two_var_sum_of_squares",
            "p_true": f"∀ x y : Int, x * x - {2*a} * x + y * y - {2*b} * y + {c_f + 1} > 0",
            "p_false": f"∀ x y : Int, x * x - {2*a} * x + y * y - {2*b} * y + {c_f} > 0",
        })

    # 3. Bilinear Diophantine (disjoint tuples, r > 25*(u+v))
    for idx, (u, v, r) in enumerate([(2, 3, 131), (3, 4, 181), (2, 5, 179), (3, 5, 209)], start=1):
        expr = f"{u*u} * x * x - {2*u*v} * x * y + {v*v} * y * y - {2*u*r} * x + {2*v*r} * y"
        twins.append({
            "id": f"st_bilin_{idx:02d}", "family": "bilinear_diophantine",
            "p_true": f"∀ x y : Int, {expr} + {r*r + 1} > 0",
            "p_false": f"∀ x y : Int, {expr} + {r*r} > 0",
        })

    # 4. Modular QR (disjoint primes: test has 113,127,131,137,139)
    mod_specs = []
    for p in [107, 109, 149, 151]:
        qrs = {}
        for x in range(1, p):
            qrs.setdefault((x * x) % p, x)
        for a in range(2, p - 2):
            if (a not in qrs) and ((a + 1) in qrs) and (qrs[a + 1] > 50):
                mod_specs.append((p, a, a + 1))
                break
    for idx, (p, a_t, a_f) in enumerate(mod_specs, start=1):
        twins.append({
            "id": f"st_modqr_{idx:02d}", "family": "modular_quadratic_residue",
            "p_true": f"∀ n : Nat, (n * n) % {p} ≠ {a_t}",
            "p_false": f"∀ n : Nat, (n * n) % {p} ≠ {a_f}",
        })

    # 5. Non-square barrier (disjoint roots: test has 53,61,79,83,97)
    for idx, r in enumerate([54, 67, 71], start=1):
        twins.append({
            "id": f"st_psq_{idx:02d}", "family": "perfect_square_barrier",
            "p_true": f"∀ n : Int, n * n ≠ {r*r + 1}",
            "p_false": f"∀ n : Int, n * n ≠ {r*r}",
        })

    # Verify 100% disjoint from held-out test set!
    items = []
    for tw in twins:
        assert tw["p_true"] not in test_stmts and tw["p_false"] not in test_stmts
        items.append({"uid": f"{tw['id']}_T", "twin_id": tw["id"], "family": tw["family"], "statement": tw["p_true"]})
        items.append({"uid": f"{tw['id']}_F", "twin_id": tw["id"], "family": tw["family"], "statement": tw["p_false"]})
    rng = random.Random(123)
    rng.shuffle(items)
    return items


def format_chat_example(mode: str, target_stmt: str, proof_body: str) -> dict:
    sys_p = SYS_CONCISE_PROVE if mode == "PROVE" else SYS_CONCISE_REFUTE
    u_p = f"Prove in standalone Lean v4.37.1:\n```lean\ntheorem target : {target_stmt} := by\n```"
    a_p = f"```lean\ntheorem target : {target_stmt} := by\n{proof_body}\n```"
    return {"messages": [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": u_p},
        {"role": "assistant", "content": a_p},
    ]}


def make_5shot_system(seeds: list[dict], mode: str) -> str:
    base = SYS_CONCISE_PROVE if mode == "PROVE" else SYS_CONCISE_REFUTE
    ex_blocks = []
    for i, s in enumerate([x for x in seeds if x["mode"] == mode], 1):
        ex_blocks.append(f"Example {i}:\n```lean\ntheorem ex{i} : {s['statement']} := by\n{s['proof']}\n```")
    return base + "\n\nFollow these exact standalone Lean v4.37.1 idioms:\n" + "\n\n".join(ex_blocks)


def gen_attempt(
    model, tokenizer, sys_prompt: str, target_stmt: str,
    prev_code: str | None = None, prev_err: str | None = None,
    max_tokens: int = 420, temp: float = 0.0,
) -> tuple[bool, str, str]:
    if prev_code is None:
        u_p = f"Prove in standalone Lean v4.37.1:\n```lean\ntheorem target : {target_stmt} := by\n```"
    else:
        u_p = (
            f"Fix your standalone Lean v4.37.1 proof for:\n```lean\ntheorem target : {target_stmt} := by\n```\n"
            f"Previous attempt:\n```lean\n{prev_code}\n```\n"
            f"Lean compiler error:\n```\n{prev_err[:400]}\n```\n"
            f"Output ONLY the corrected ```lean ... ``` block."
        )
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": u_p}],
        tokenize=False, add_generation_prompt=True,
    )
    sampler = make_sampler(temp=temp, top_p=0.95 if temp > 0 else 0.0)
    raw = mlx_lm.generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False)
    body = extract_tactic_body(raw)
    ok, err = verify_lean(target_stmt, body)
    return ok, body, err


def run_mlx_lora(data_dir: pathlib.Path, adapter_dir: pathlib.Path, iters: int, lr: float, resume: pathlib.Path | None = None) -> float:
    t0 = time.perf_counter()
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY_BIN, "-m", "mlx_lm", "lora",
        "--model", MODEL_ID,
        "--train",
        "--data", str(data_dir),
        "--adapter-path", str(adapter_dir),
        "--fine-tune-type", "lora",
        "--optimizer", "adamw",
        "--mask-prompt",
        "--num-layers", "8",
        "--batch-size", "2",
        "--iters", str(iters),
        "--learning-rate", str(lr),
        "--val-batches", "2",
        "--steps-per-report", "10",
        "--steps-per-eval", str(iters),
        "--save-every", str(iters),
        "--seed", "42",
    ]
    if resume is not None:
        cmd += ["--resume-adapter-file", str(resume)]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"MLX LoRA failed:\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
    dt = time.perf_counter() - t0
    print(f"  [MLX LoRA] {iters} iters @ lr={lr} done in {dt:.1f}s -> {adapter_dir}", flush=True)
    return dt


def write_jsonl_dataset(examples: list[dict], out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    ex_copy = list(examples)
    rng.shuffle(ex_copy)
    # Repeat small seed datasets cleanly so val/train both have >= 4 entries
    train_data = ex_copy * 4 if len(ex_copy) < 16 else ex_copy
    val_data = ex_copy[: max(4, min(8, len(ex_copy)))]
    (out_dir / "train.jsonl").write_text("\n".join(json.dumps(x) for x in train_data) + "\n")
    (out_dir / "valid.jsonl").write_text("\n".join(json.dumps(x) for x in val_data) + "\n")


def eval_arm(
    name: str, model, tokenizer, items: list[dict],
    sys_prove: str, sys_refute: str, dual: bool, max_calls: int = 4,
    explore_temp: float = 0.0,
) -> tuple[list[dict], list[dict]]:
    print(f"\n=== {name} (dual={dual}, max_calls={max_calls}) ===", flush=True)
    t0 = time.perf_counter()
    results = []
    verified_receipts = []
    for i, it in enumerate(items, 1):
        stmt = it["statement"]
        p_code, p_err = None, None
        r_code, r_err = None, None
        verdict = "ABSTAIN" if dual else "UNKNOWN"
        receipt = None
        calls = 0
        for step in range(1, max_calls + 1):
            calls = step
            step_temp = explore_temp if step >= 3 else 0.0
            if (not dual) or (step % 2 == 1):
                ok, body, err = gen_attempt(model, tokenizer, sys_prove, stmt, p_code, p_err, temp=step_temp)
                if ok:
                    verdict = "PROVED"
                    receipt = body
                    verified_receipts.append({"mode": "PROVE", "statement": stmt, "proof": body, "uid": it["uid"]})
                    break
                p_code, p_err = body, err
            else:
                neg = f"¬ ({stmt})"
                ok, body, err = gen_attempt(model, tokenizer, sys_refute, neg, r_code, r_err, temp=step_temp)
                if ok:
                    verdict = "REFUTED"
                    receipt = body
                    verified_receipts.append({"mode": "REFUTE", "statement": neg, "proof": body, "uid": it["uid"]})
                    break
                r_code, r_err = body, err

        lbl = it.get("label")
        sound_err = False
        cert_ok = False
        if lbl is not None:
            sound_err = (verdict == "PROVED" and not lbl) or (verdict == "REFUTED" and lbl)
            cert_ok = (verdict == "PROVED" and lbl) or (verdict == "REFUTED" and not lbl)
        results.append({
            "uid": it["uid"],
            "twin_id": it["twin_id"],
            "family": it["family"],
            "label": lbl,
            "verdict": verdict,
            "sound_error": sound_err,
            "certified_correct": cert_ok,
            "lean_calls": calls,
            "receipt": receipt,
        })
        if i % 8 == 0 or i == len(items):
            p_cnt = sum(r["verdict"] == "PROVED" for r in results)
            r_cnt = sum(r["verdict"] == "REFUTED" for r in results)
            se = sum(r["sound_error"] for r in results)
            print(
                f"  [{i:2d}/{len(items)}] proved={p_cnt} | refuted={r_cnt} | total_cert={p_cnt+r_cnt}/{len(results)} | "
                f"sound_err={se} | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    return results, verified_receipts


def arm_metrics(res: list[dict], n_twins: int) -> dict:
    n = len(res)
    n_t = sum(bool(r["label"]) for r in res)
    n_f = n - n_t
    pt = sum(r["verdict"] == "PROVED" and r["label"] for r in res)
    rf = sum(r["verdict"] == "REFUTED" and not r["label"] for r in res)
    se = sum(r["sound_error"] for r in res)
    by_twin = {}
    for r in res:
        by_twin.setdefault(r["twin_id"], {})[r["label"]] = r["verdict"]
    full = sum(v.get(True) == "PROVED" and v.get(False) == "REFUTED" for v in by_twin.values())
    by_fam = {}
    for fam in sorted({r["family"] for r in res}):
        fr = [r for r in res if r["family"] == fam]
        ft = sum(bool(r["label"]) for r in fr)
        by_fam[fam] = {
            "proved": f"{sum(r['verdict']=='PROVED' and r['label'] for r in fr)}/{ft}",
            "refuted": f"{sum(r['verdict']=='REFUTED' and not r['label'] for r in fr)}/{ft}",
            "full_twins": sum(
                by_twin[tid].get(True) == "PROVED" and by_twin[tid].get(False) == "REFUTED"
                for tid in {r["twin_id"] for r in fr}
            ),
        }
    return {
        "proved_true": f"{pt}/{n_t}",
        "refuted_false": f"{rf}/{n_f}",
        "total_certified": f"{pt+rf}/{n}",
        "total_certified_acc": round((pt + rf) / n, 4),
        "full_twins_resolved": f"{full}/{n_twins}",
        "soundness_errors": se,
        "avg_lean_calls": round(sum(r["lean_calls"] for r in res) / n, 2),
        "by_family": by_fam,
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = pathlib.Path("math_parallax/v0_2_vg_ttt")
    out_dir.mkdir(parents=True, exist_ok=True)

    test_bench = json.loads(pathlib.Path("math_parallax/math_parallax_v0_1.json").read_text())
    test_items = []
    for tw in test_bench["twins"]:
        test_items.append({"uid": f"{tw['id']}_T", "twin_id": tw["id"], "family": tw["family"], "label": True, "statement": tw["p_true"]})
        test_items.append({"uid": f"{tw['id']}_F", "twin_id": tw["id"], "family": tw["family"], "label": False, "statement": tw["p_false"]})
    random.Random(42).shuffle(test_items)

    seeds = build_toy_syntax_seeds()
    stream_items = build_disjoint_stream(test_bench)
    print(f"Verified {len(seeds)} tiny (<=5) syntax seeds + {len(stream_items)} disjoint unlabeled stream props + {len(test_items)} held-out test props.", flush=True)

    # ------------------------------------------------------------------
    # ARM A: Frozen 5-Shot Prompted Qwen3-4B (Dual-Sided, NO LoRA TTT)
    # ------------------------------------------------------------------
    sys_5p = make_5shot_system(seeds, "PROVE")
    sys_5r = make_5shot_system(seeds, "REFUTE")
    model, tok = mlx_lm.load(MODEL_ID)
    arm_a_res, _ = eval_arm("ARM A: Frozen 5-Shot Prompted Dual-Sided (No LoRA TTT)", model, tok, test_items, sys_5p, sys_5r, dual=True, max_calls=4)
    (out_dir / "arm_a_frozen_5shot.json").write_text(json.dumps(arm_a_res, indent=2))
    del model

    # ------------------------------------------------------------------
    # VG-TTT ITERATION 0: Warmup LoRA on 10 tiny (<=5) generic syntax idioms
    # ------------------------------------------------------------------
    print("\n=== VG-TTT ITERATION 0: Kernel-Syntax Warmup LoRA (10 tiny <=5 idioms) ===", flush=True)
    seed_chat = [format_chat_example(s["mode"], s["statement"], s["proof"]) for s in seeds]
    write_jsonl_dataset(seed_chat, out_dir / "data_iter0")
    t_lora0 = run_mlx_lora(out_dir / "data_iter0", out_dir / "adapter_iter0", iters=60, lr=1.5e-4)

    # ------------------------------------------------------------------
    # VG-TTT ITERATION 1: Unlabeled Online Stream Self-Play (ZERO LABELS!)
    # ------------------------------------------------------------------
    model_it0, tok = mlx_lm.load(MODEL_ID, adapter_path=str(out_dir / "adapter_iter0"))
    stream_res, self_receipts = eval_arm(
        "VG-TTT ITERATION 1: Online Unlabeled Stream Self-Play (40 props, ZERO labels)",
        model_it0, tok, stream_items, SYS_CONCISE_PROVE, SYS_CONCISE_REFUTE,
        dual=True, max_calls=4, explore_temp=0.45,
    )
    (out_dir / "stream_self_play_receipts.json").write_text(json.dumps(self_receipts, indent=2))
    print(f"  [Self-Play Buffer] Discovered {len(self_receipts)}/40 Lean-verified receipts with ZERO labels!", flush=True)
    del model_it0

    # ------------------------------------------------------------------
    # VG-TTT ITERATION 2: In-Place LoRA Update on Self-Discovered Lean Receipts!
    # ------------------------------------------------------------------
    print("\n=== VG-TTT ITERATION 2: In-Place LoRA TTT Update on Lean-Verified Replay Buffer ===", flush=True)
    replay_chat = list(seed_chat) + [
        format_chat_example(r["mode"], r["statement"], r["proof"]) for r in self_receipts
    ]
    write_jsonl_dataset(replay_chat, out_dir / "data_iter2")
    t_lora2 = run_mlx_lora(
        out_dir / "data_iter2", out_dir / "adapter_iter2",
        iters=80, lr=8e-5, resume=out_dir / "adapter_iter0" / "adapters.safetensors",
    )

    # ------------------------------------------------------------------
    # BLIND HELD-OUT TEST EVALUATION: ARM B (One-Sided) & ARM C (Dual-Sided)
    # ------------------------------------------------------------------
    model_ttt, tok = mlx_lm.load(MODEL_ID, adapter_path=str(out_dir / "adapter_iter2"))
    arm_b_res, _ = eval_arm(
        "ARM B: VG-TTT LoRA One-Sided Prover ONLY (Held-Out 48, <=4 calls)",
        model_ttt, tok, test_items, SYS_CONCISE_PROVE, SYS_CONCISE_REFUTE, dual=False, max_calls=4,
    )
    (out_dir / "arm_b_vgttt_one_sided.json").write_text(json.dumps(arm_b_res, indent=2))

    arm_c_res, _ = eval_arm(
        "ARM C: VG-TTT LoRA Dual-Sided Prover-Refuter + PARALLAX (Held-Out 48, <=4 calls)",
        model_ttt, tok, test_items, SYS_CONCISE_PROVE, SYS_CONCISE_REFUTE, dual=True, max_calls=4,
    )
    (out_dir / "arm_c_vgttt_dual.json").write_text(json.dumps(arm_c_res, indent=2))

    m_a = arm_metrics(arm_a_res, test_bench["n_twins"])
    m_b = arm_metrics(arm_b_res, test_bench["n_twins"])
    m_c = arm_metrics(arm_c_res, test_bench["n_twins"])

    c_full = int(m_c["full_twins_resolved"].split("/")[0])
    gates = {
        "gate1_zero_soundness_error": (m_a["soundness_errors"] == 0 and m_b["soundness_errors"] == 0 and m_c["soundness_errors"] == 0),
        "gate2_beat_frozen_5shot_control": ((m_c["total_certified_acc"] - m_a["total_certified_acc"]) >= 0.15),
        "gate3_beat_vgttt_one_sided": ((m_c["total_certified_acc"] - m_b["total_certified_acc"]) >= 0.20),
        "gate4_full_twin_resolution": (c_full >= 10),
        "gate5_self_play_bootstrapping": (len(self_receipts) >= 15),
    }

    summary = {
        "prereg": "PRE-NANO-027",
        "hypothesis": "H-NANO-010",
        "model": MODEL_ID,
        "held_out_benchmark": "Math-PARALLAX v0.1 (exact same 48 shuffled propositions)",
        "lora_warmup_sec": round(t_lora0, 1),
        "lora_ttt_sec": round(t_lora2, 1),
        "stream_self_discovered_receipts": f"{len(self_receipts)}/40",
        "arm_a_frozen_5shot_dual": m_a,
        "arm_b_vgttt_one_sided": m_b,
        "arm_c_vgttt_dual_parallax": m_c,
        "gain_c_vs_a_pp": round((m_c["total_certified_acc"] - m_a["total_certified_acc"]) * 100.0, 2),
        "gain_c_vs_b_pp": round((m_c["total_certified_acc"] - m_b["total_certified_acc"]) * 100.0, 2),
        "gain_c_vs_pre026_frozen_pp": round((m_c["total_certified_acc"] - 0.2292) * 100.0, 2),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "total_wall_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "summary_v0_2_vg_ttt.json").write_text(json.dumps(summary, indent=2))
    print("\n================ PRE-NANO-027 SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
