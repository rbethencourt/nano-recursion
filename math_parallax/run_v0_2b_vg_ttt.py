#!/usr/bin/env python3
"""PRE-NANO-027b: Math-PARALLAX v0.2b — Clean Parser + Gentle Online Self-Play VG-TTT.

Strictly controlled A/B test on the EXACT 48 held-out shuffled Math-PARALLAX v0.1
propositions (<=4 Lean v4.37.1 calls max across all arms, 0% test leakage):
  - Arm A: Frozen 5-Shot Qwen3-4B (Dual-Sided Prover-Refuter, ZERO weight updates)
  - Online Unlabeled Stream (38 disjoint props, ZERO ground-truth labels):
      Frozen 5-Shot explores and collects ONLY Lean-v4.37.1-verified self-discovered
      receipts (`0` sorry/axiom), then runs gentle regularized MLX LoRA TTT
      (4 layers, 25 steps, lr=3e-5, --mask-prompt) keeping the identical 5-shot prompt.
  - Arm B: VG-TTT LoRA Qwen3-4B, One-Sided Prover ONLY (<=4 calls)
  - Arm C: VG-TTT LoRA Qwen3-4B, Dual-Sided Prover-Refuter + PARALLAX (<=4 calls)
"""
from __future__ import annotations

import json
import pathlib
import random
import subprocess
import sys
import time

import mlx_lm
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from math_parallax.run_pilot_qwen4b import MODEL_ID, extract_tactic_body, verify_lean
from math_parallax.run_v0_2_vg_ttt import (
    PY_BIN,
    arm_metrics,
    build_disjoint_stream,
    build_toy_syntax_seeds,
    make_5shot_system,
    write_jsonl_dataset,
)


def gen_attempt_clean(
    model, tokenizer, sys_prompt: str, target_stmt: str,
    prev_code: str | None = None, prev_err: str | None = None,
    max_tokens: int = 512, temp: float = 0.0,
) -> tuple[bool, str, str]:
    if prev_code is None:
        u_p = f"Prove in standalone Lean v4.37.1 (be concise, close immediately with `omega` or `exact`):\n```lean\ntheorem target : {target_stmt} := by\n```"
    else:
        hint = ""
        if "unknown tactic" in prev_err.lower():
            hint = "\nReminder: standalone zero-import Lean v4.37.1 has NO `ring`/`linarith`/`nlinarith` — use `by grind` for polynomial identities and `by omega` for linear/constant arithmetic!"
        u_p = (
            f"Fix your standalone Lean v4.37.1 proof for:\n```lean\ntheorem target : {target_stmt} := by\n```\n"
            f"Previous attempt:\n```lean\n{prev_code}\n```\n"
            f"Lean compiler error:\n```\n{prev_err[:420]}\n```{hint}\n"
            f"Output ONLY the short corrected ```lean ... ``` block."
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


def eval_arm_clean(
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
                ok, body, err = gen_attempt_clean(model, tokenizer, sys_prove, stmt, p_code, p_err, temp=step_temp)
                if ok:
                    verdict = "PROVED"
                    receipt = body
                    verified_receipts.append({"mode": "PROVE", "statement": stmt, "proof": body, "uid": it["uid"]})
                    break
                p_code, p_err = body, err
            else:
                neg = f"¬ ({stmt})"
                ok, body, err = gen_attempt_clean(model, tokenizer, sys_refute, neg, r_code, r_err, temp=step_temp)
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


def run_gentle_lora(data_dir: pathlib.Path, adapter_dir: pathlib.Path, iters: int = 25, lr: float = 3e-5) -> float:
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
        "--num-layers", "4",
        "--batch-size", "2",
        "--iters", str(iters),
        "--learning-rate", str(lr),
        "--val-batches", "2",
        "--steps-per-report", "5",
        "--steps-per-eval", str(iters),
        "--save-every", str(iters),
        "--seed", "42",
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Gentle MLX LoRA failed:\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
    dt = time.perf_counter() - t0
    print(f"  [Gentle VG-TTT LoRA] {iters} iters @ lr={lr} (4 layers) done in {dt:.1f}s", flush=True)
    return dt


def main() -> None:
    t0 = time.perf_counter()
    out_dir = pathlib.Path("math_parallax/v0_2b_vg_ttt")
    out_dir.mkdir(parents=True, exist_ok=True)

    test_bench = json.loads(pathlib.Path("math_parallax/math_parallax_v0_1.json").read_text())
    test_items = []
    for tw in test_bench["twins"]:
        test_items.append({"uid": f"{tw['id']}_T", "twin_id": tw["id"], "family": tw["family"], "label": True, "statement": tw["p_true"]})
        test_items.append({"uid": f"{tw['id']}_F", "twin_id": tw["id"], "family": tw["family"], "label": False, "statement": tw["p_false"]})
    random.Random(42).shuffle(test_items)

    seeds = build_toy_syntax_seeds()
    stream_items = build_disjoint_stream(test_bench)
    sys_5p = make_5shot_system(seeds, "PROVE")
    sys_5r = make_5shot_system(seeds, "REFUTE")

    # ------------------------------------------------------------------
    # ARM A: Frozen 5-Shot Prompted Qwen3-4B (Dual-Sided, NO LoRA TTT)
    # ------------------------------------------------------------------
    model, tok = mlx_lm.load(MODEL_ID)
    arm_a_res, _ = eval_arm_clean(
        "ARM A: Frozen 5-Shot Dual-Sided (Held-Out 48, ZERO LoRA TTT)",
        model, tok, test_items, sys_5p, sys_5r, dual=True, max_calls=4,
    )
    (out_dir / "arm_a_frozen_5shot.json").write_text(json.dumps(arm_a_res, indent=2))

    # ------------------------------------------------------------------
    # ONLINE UNLABELED STREAM SELF-PLAY (38 disjoint props, ZERO labels!)
    # ------------------------------------------------------------------
    stream_res, self_receipts = eval_arm_clean(
        "ONLINE SELF-PLAY: Disjoint Unlabeled Stream (38 props, ZERO labels)",
        model, tok, stream_items, sys_5p, sys_5r, dual=True, max_calls=4, explore_temp=0.35,
    )
    (out_dir / "stream_self_play_receipts.json").write_text(json.dumps(self_receipts, indent=2))
    print(f"  [Self-Play Buffer] Discovered {len(self_receipts)}/{len(stream_items)} Lean-verified receipts with ZERO labels!", flush=True)
    del model

    # ------------------------------------------------------------------
    # GENTLE IN-PLACE VERIFIER-GATED LoRA TTT (strictly on self-discovered receipts!)
    # ------------------------------------------------------------------
    chat_examples = []
    for r in self_receipts:
        sp = sys_5p if r["mode"] == "PROVE" else sys_5r
        u_p = f"Prove in standalone Lean v4.37.1 (be concise, close immediately with `omega` or `exact`):\n```lean\ntheorem target : {r['statement']} := by\n```"
        a_p = f"```lean\ntheorem target : {r['statement']} := by\n{r['proof']}\n```"
        chat_examples.append({"messages": [{"role": "system", "content": sp}, {"role": "user", "content": u_p}, {"role": "assistant", "content": a_p}]})
    assert len(chat_examples) >= 4, f"Too few self-discovered receipts ({len(chat_examples)}) for LoRA TTT!"
    write_jsonl_dataset(chat_examples, out_dir / "data_ttt")
    t_lora = run_gentle_lora(out_dir / "data_ttt", out_dir / "adapter_ttt", iters=25, lr=3e-5)

    # ------------------------------------------------------------------
    # BLIND HELD-OUT TEST EVALUATION: ARM B (One-Sided) & ARM C (Dual-Sided)
    # ------------------------------------------------------------------
    model_ttt, tok = mlx_lm.load(MODEL_ID, adapter_path=str(out_dir / "adapter_ttt"))
    arm_b_res, _ = eval_arm_clean(
        "ARM B: VG-TTT LoRA One-Sided Prover ONLY (Held-Out 48, <=4 calls)",
        model_ttt, tok, test_items, sys_5p, sys_5r, dual=False, max_calls=4,
    )
    (out_dir / "arm_b_vgttt_one_sided.json").write_text(json.dumps(arm_b_res, indent=2))

    arm_c_res, _ = eval_arm_clean(
        "ARM C: VG-TTT LoRA Dual-Sided Prover-Refuter + PARALLAX (Held-Out 48, <=4 calls)",
        model_ttt, tok, test_items, sys_5p, sys_5r, dual=True, max_calls=4,
    )
    (out_dir / "arm_c_vgttt_dual.json").write_text(json.dumps(arm_c_res, indent=2))

    m_a = arm_metrics(arm_a_res, test_bench["n_twins"])
    m_b = arm_metrics(arm_b_res, test_bench["n_twins"])
    m_c = arm_metrics(arm_c_res, test_bench["n_twins"])
    c_full = int(m_c["full_twins_resolved"].split("/")[0])

    gates = {
        "gate1_zero_soundness_error": (m_a["soundness_errors"] == 0 and m_b["soundness_errors"] == 0 and m_c["soundness_errors"] == 0),
        "gate2_self_play_bootstrapping": (len(self_receipts) >= 15),
        "gate3_beat_vgttt_one_sided": ((m_c["total_certified_acc"] - m_b["total_certified_acc"]) >= 0.20),
        "gate4_full_twin_resolution": (c_full >= 10),
        "gate5_vgttt_improves_or_accelerates_frozen": (
            (m_c["total_certified_acc"] > m_a["total_certified_acc"])
            or (m_c["total_certified_acc"] >= m_a["total_certified_acc"] and m_c["avg_lean_calls"] < m_a["avg_lean_calls"])
        ),
    }

    summary = {
        "prereg": "PRE-NANO-027b",
        "hypothesis": "H-NANO-010",
        "model": MODEL_ID,
        "held_out_benchmark": "Math-PARALLAX v0.1 (exact same 48 shuffled propositions)",
        "stream_self_discovered_receipts": f"{len(self_receipts)}/{len(stream_items)}",
        "lora_ttt_sec": round(t_lora, 1),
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
    (out_dir / "summary_v0_2b_vg_ttt.json").write_text(json.dumps(summary, indent=2))
    print("\n================ PRE-NANO-027b SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
