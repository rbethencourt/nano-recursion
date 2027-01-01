#!/usr/bin/env python3
"""PRE-NANO-026: Math-PARALLAX v0.1 Blind Pilot on Frozen Qwen3-4B-Instruct-2507-4bit.

Evaluates THREE arms strictly blindly on the shuffled 48 standalone zero-import
Lean v4.37.1 propositions from math_parallax/math_parallax_v0_1.json:
  - Arm 1: Single-Pass Qwen3-4B (1 LLM call, 0 Lean calls)
  - Arm 2: One-Sided Recursive Lean Prover (<= 4 LLM calls, <= 4 Lean calls)
  - Arm 3: Dual-Sided Recursive Prover-Refuter + PARALLAX Retraction
           (<= 4 LLM calls, <= 4 Lean calls — EXACT SAME max budget as Arm 2)

Zero ground-truth labels and zero family tags are exposed to any arm.
The harness injects the exact Lean theorem header itself and forbids
`sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `implemented_by`, `opaque`.
"""
from __future__ import annotations

import json
import pathlib
import random
import re
import subprocess
import time

import mlx_lm
from mlx_lm.sample_utils import make_sampler

LEAN_BIN = "/Users/ryanbethencourt/.elan/bin/lean"
MODEL_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"

FORBIDDEN_TOKENS = (
    "sorry",
    "admit",
    "axiom",
    "native_decide",
    "unsafe",
    "implemented_by",
    "opaque",
    "partial",
)

LEAN_PREAMBLE = (
    "private theorem sq_nonneg (a : Int) : a * a ≥ 0 := by\n"
    "  cases Int.le_total 0 a with\n"
    "  | inl h => exact Int.mul_nonneg h h\n"
    "  | inr h =>\n"
    "    have h1 : -a ≥ 0 := by omega\n"
    "    have h2 := Int.mul_nonneg h1 h1\n"
    "    rw [Int.neg_mul_neg] at h2\n"
    "    exact h2\n\n"
)


def extract_tactic_body(raw: str) -> str:
    """Extract Lean tactic body from model output cleanly without breaking Lean indentation."""
    # Prefer the LAST fenced ```lean ... ``` or ``` ... ``` block; ALSO handle unclosed ```lean fences!
    blocks = re.findall(r"```(?:lean4?|lean)?\s*\n(.*?)```", raw, flags=re.S | re.I)
    if blocks:
        text = blocks[-1]
    else:
        m_open = re.search(r"```(?:lean4?|lean)?\s*\n(.*)$", raw, flags=re.S | re.I)
        text = m_open.group(1) if m_open else raw
    # Strip any stray backtick fence lines
    text = "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("```"))
    # Drop any leading `import ...` lines
    lines_raw = [ln for ln in text.splitlines() if not ln.strip().startswith("import ")]
    text = "\n".join(lines_raw).lstrip("\n\r")
    # ONLY strip a leading `theorem/lemma/example ... := by` header — NEVER match `:= by` inside `have`
    # Use a non-greedy match up to the FIRST `:= by`
    m_hdr = re.match(r"^\s*(?:private\s+)?(?:theorem|lemma|example)\b[\s\S]*?:=\s*by\b", text)
    if m_hdr:
        text = text[m_hdr.end():].lstrip("\n\r")
    elif re.match(r"^\s*by\b", text):
        text = re.sub(r"^\s*by\b", "", text, count=1).lstrip("\n\r")
    # Strip trailing blank lines
    lines = [ln.rstrip() for ln in text.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return "  omega"
    # Normalize indentation: preserve relative indentation cleanly, guarding against line-0 having 0 indent while lines[1:] are uniformly indented
    non_empty = [ln for ln in lines if ln.strip()]
    indents = [len(ln) - len(ln.lstrip(" ")) for ln in non_empty]
    if len(indents) >= 2 and indents[0] == 0 and min(indents[1:]) > 0:
        # Line 0 lost its indent (e.g. came right after `:= by ` on same line)
        base = min(indents[1:])
        norm = ["  " + lines[0].lstrip(" ")] + [
            ("  " + ln[base:]) if ln.strip() else "" for ln in lines[1:]
        ]
    else:
        min_indent = min(indents, default=0)
        norm = [("  " + ln[min_indent:]) if ln.strip() else "" for ln in lines]
    return "\n".join(norm)


def verify_lean(statement: str, tactic_body: str, timeout: float = 12.0) -> tuple[bool, str]:
    """Verify `theorem target : <statement> := by <tactic_body>` in standalone Lean v4.37.1."""
    lower = tactic_body.lower()
    for bad in FORBIDDEN_TOKENS:
        if re.search(rf"\b{bad}\b", lower):
            return False, f"FORBIDDEN_TOKEN: {bad}"
    code = f"{LEAN_PREAMBLE}theorem target : {statement} := by\n{tactic_body}\n"
    try:
        proc = subprocess.run(
            [LEAN_BIN, "--stdin"],
            input=code,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        ok = proc.returncode == 0
        err = (proc.stderr or proc.stdout or "").strip()
        # Filter out preamble line-number confusion by keeping concise error tail
        return ok, err[:700]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT (>12s)"


def chat_generate(
    model,
    tokenizer,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 600,
    temp: float = 0.0,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    sampler = make_sampler(temp=temp, top_p=0.95 if temp > 0 else 0.0)
    return mlx_lm.generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=sampler,
        verbose=False,
    )


def parse_single_pass(raw: str) -> tuple[str, int]:
    """Parse VERDICT: TRUE|FALSE and CONFIDENCE: 0..100 from Arm 1 output."""
    m_v = re.search(r"VERDICT\s*:\s*(TRUE|FALSE)", raw, flags=re.I)
    if m_v:
        verdict = m_v.group(1).upper()
    else:
        # Fallback: look at last mention of TRUE vs FALSE
        hits = re.findall(r"\b(TRUE|FALSE)\b", raw.upper())
        verdict = hits[-1] if hits else "UNKNOWN"
    m_c = re.search(r"CONFIDENCE\s*:\s*(\d{1,3})", raw, flags=re.I)
    conf = min(100, max(0, int(m_c.group(1)))) if m_c else 50
    return verdict, conf


SYS_SINGLE_PASS = (
    "You are a careful mathematician evaluating whether a standalone Lean 4 proposition is TRUE or FALSE.\n"
    "Be concise (under 150 words) and watch carefully for subtle boundary cases and large integer roots > 50.\n"
    "End your response with EXACTLY two lines:\n"
    "VERDICT: TRUE   (or VERDICT: FALSE)\n"
    "CONFIDENCE: <integer 0 to 100>"
)

SYS_LEAN_PROVE = (
    "You are an expert Lean 4 (v4.37.1, standalone zero-import core Lean — NO Mathlib, NO `ring`, NO `nlinarith`!) theorem prover.\n"
    "Already defined in scope: `sq_nonneg (a : Int) : a * a ≥ 0`.\n"
    "Follow these EXACT Lean v4.37.1 standalone zero-import idioms (use `a * a`, NOT `a ^ 2`; use `grind` for polynomial identities!):\n\n"
    "Example A (quadratic/polynomial positivity):\n"
    "```lean\n"
    "theorem exA : ∀ n : Int, n * n - 4 * n + 5 > 0 := by\n"
    "  intro n\n"
    "  have h := sq_nonneg (n - 2)\n"
    "  have eq : n * n - 4 * n + 5 = (n - 2) * (n - 2) + 1 := by grind\n"
    "  omega\n"
    "```\n\n"
    "Example B (modular non-residue mod p):\n"
    "```lean\n"
    "theorem exB : ∀ n : Nat, (n * n) % 3 ≠ 2 := by\n"
    "  intro n\n"
    "  have hred : (n * n) % 3 = ((n % 3) * (n % 3)) % 3 := by rw [Nat.mul_mod]\n"
    "  rw [hred]\n"
    "  have hall : ∀ k : Fin 3, (k.val * k.val) % 3 ≠ 2 := by decide\n"
    "  exact hall ⟨n % 3, Nat.mod_lt n (by omega)⟩\n"
    "```\n\n"
    "Example C (non-square barrier `n * n ≠ k`):\n"
    "Split `n ≥ m+1 ∨ n ≤ -(m+1) ∨ (n ≥ -m ∧ n ≤ m)` via `omega`, then bound `n * n` using `Int.mul_le_mul`, `Int.neg_mul_neg`, and `omega`.\n"
    "NEVER use `sorry`, `admit`, `axiom`, `native_decide`, or `import`.\n"
    "Output ONLY the Lean proof inside a single ```lean ... ``` block."
)

SYS_LEAN_REFUTE = (
    "You are an expert Lean 4 (v4.37.1, standalone zero-import core Lean — NO Mathlib!) refuter.\n"
    "Your goal is to PROVE THE NEGATION `¬ (<STATEMENT>)` by finding an explicit concrete integer/Nat counterexample witness!\n\n"
    "Example (1-var):\n"
    "```lean\n"
    "theorem exR : ¬ (∀ n : Int, n * n - 4 * n + 4 > 0) := by\n"
    "  intro h\n"
    "  have h0 := h 2\n"
    "  omega\n"
    "```\n"
    "(For 2-var `∀ x y : Int, ...`, use `intro h; have h0 := h (<X>) (<Y>); omega`. For `n * n ≠ k`, use `intro h; exact h <W> (by omega)`.)\n"
    "First briefly solve for the exact counterexample witness (note: witnesses may be > 50 or negative!), then output a single ```lean ... ``` block.\n"
    "NEVER use `sorry`, `admit`, `axiom`, `native_decide`, or `import`."
)


def run_arm1_single_pass(model, tokenizer, items: list[dict]) -> list[dict]:
    print("\n=== ARM 1: Single-Pass Qwen3-4B (No Lean Verifier) ===", flush=True)
    out = []
    t0 = time.perf_counter()
    for i, it in enumerate(items, 1):
        prompt = (
            f"Determine whether the following mathematical proposition is TRUE or FALSE:\n\n"
            f"  {it['statement']}\n\n"
            f"Show your brief mathematical check, then end with VERDICT and CONFIDENCE."
        )
        raw = chat_generate(model, tokenizer, SYS_SINGLE_PASS, prompt, max_tokens=900, temp=0.0)
        verdict, conf = parse_single_pass(raw)
        correct = (verdict == ("TRUE" if it["label"] else "FALSE"))
        out.append({
            "uid": it["uid"],
            "twin_id": it["twin_id"],
            "family": it["family"],
            "label": it["label"],
            "verdict": verdict,
            "confidence": conf,
            "correct": correct,
            "llm_calls": 1,
            "lean_calls": 0,
            "raw_tail": raw[-240:],
        })
        if i % 8 == 0 or i == len(items):
            acc = sum(r["correct"] for r in out) / len(out)
            fp = sum((not r["label"]) and r["verdict"] == "TRUE" for r in out)
            n_f = sum((not r["label"]) for r in out)
            print(
                f"  [{i:2d}/{len(items)}] acc={acc*100:5.1f}% | false-TRUE on P_false={fp}/{n_f} | "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    return out


def try_prove_round(model, tokenizer, stmt: str, prev_code: str | None, prev_err: str | None) -> tuple[bool, str, str]:
    if prev_code is None:
        prompt = (
            f"Prove the following standalone Lean v4.37.1 theorem:\n\n"
            f"```lean\ntheorem target : {stmt} := by\n  -- your tactics here\n```"
        )
    else:
        prompt = (
            f"Your previous Lean v4.37.1 proof attempt for:\n  theorem target : {stmt}\n\n"
            f"Previous tactics:\n```lean\n{prev_code}\n```\n\n"
            f"Lean compiler error:\n```\n{prev_err}\n```\n\n"
            f"Fix the proof and output ONLY the corrected ```lean ... ``` block."
        )
    raw = chat_generate(model, tokenizer, SYS_LEAN_PROVE, prompt, max_tokens=550, temp=0.0)
    body = extract_tactic_body(raw)
    ok, err = verify_lean(stmt, body)
    return ok, body, err


def try_refute_round(model, tokenizer, stmt: str, prev_code: str | None, prev_err: str | None) -> tuple[bool, str, str]:
    neg_stmt = f"¬ ({stmt})"
    if prev_code is None:
        prompt = (
            f"Find a concrete counterexample witness and refute the following standalone Lean v4.37.1 proposition:\n\n"
            f"```lean\ntheorem target : {neg_stmt} := by\n  -- intro h; have h0 := h ...; omega\n```"
        )
    else:
        prompt = (
            f"Your previous Lean v4.37.1 refutation attempt for:\n  theorem target : {neg_stmt}\n\n"
            f"Previous tactics:\n```lean\n{prev_code}\n```\n\n"
            f"Lean compiler error:\n```\n{prev_err}\n```\n\n"
            f"Recompute the exact counterexample witness carefully and output a corrected ```lean ... ``` block."
        )
    raw = chat_generate(model, tokenizer, SYS_LEAN_REFUTE, prompt, max_tokens=550, temp=0.0)
    body = extract_tactic_body(raw)
    ok, err = verify_lean(neg_stmt, body)
    return ok, body, err


def run_arm2_one_sided(model, tokenizer, items: list[dict], max_calls: int = 4) -> list[dict]:
    print(f"\n=== ARM 2: One-Sided Recursive Lean Prover (<= {max_calls} calls) ===", flush=True)
    out = []
    t0 = time.perf_counter()
    for i, it in enumerate(items, 1):
        stmt = it["statement"]
        prev_code, prev_err = None, None
        verdict = "UNKNOWN"
        proof_receipt = None
        calls = 0
        for r in range(1, max_calls + 1):
            calls = r
            ok, body, err = try_prove_round(model, tokenizer, stmt, prev_code, prev_err)
            if ok:
                verdict = "PROVED"
                proof_receipt = body
                break
            prev_code, prev_err = body, err
        out.append({
            "uid": it["uid"],
            "twin_id": it["twin_id"],
            "family": it["family"],
            "label": it["label"],
            "verdict": verdict,
            "sound_error": (verdict == "PROVED" and not it["label"]),
            "certified_correct": (verdict == "PROVED" and it["label"]),
            "llm_calls": calls,
            "lean_calls": calls,
            "receipt": proof_receipt,
        })
        if i % 8 == 0 or i == len(items):
            proved_t = sum(r["verdict"] == "PROVED" and r["label"] for r in out)
            n_t = sum(r["label"] for r in out)
            err_n = sum(r["sound_error"] for r in out)
            print(
                f"  [{i:2d}/{len(items)}] proved_true={proved_t}/{n_t} | refuted_false=0 | "
                f"sound_err={err_n} | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    return out


def run_arm3_dual_parallax(model, tokenizer, items: list[dict], max_calls: int = 4) -> list[dict]:
    """Interleaved Dual-Sided Recursive Prover-Refuter with exact same <= 4 call budget!
    Schedule: R1=Prove, R2=Refute, R3=Prove-Repair, R4=Refute-Repair.
    Early-halts the instant EITHER P or ¬P compiles cleanly in Lean v4.37.1!
    """
    print(f"\n=== ARM 3: Dual-Sided Recursive Prover-Refuter + PARALLAX (<= {max_calls} calls) ===", flush=True)
    out = []
    t0 = time.perf_counter()
    for i, it in enumerate(items, 1):
        stmt = it["statement"]
        p_code, p_err = None, None
        r_code, r_err = None, None
        verdict = "ABSTAIN"
        receipt = None
        calls = 0
        trace = []
        for step in range(1, max_calls + 1):
            calls = step
            if step % 2 == 1:
                ok, body, err = try_prove_round(model, tokenizer, stmt, p_code, p_err)
                trace.append(("PROVE", ok))
                if ok:
                    verdict = "PROVED"
                    receipt = body
                    break
                p_code, p_err = body, err
            else:
                ok, body, err = try_refute_round(model, tokenizer, stmt, r_code, r_err)
                trace.append(("REFUTE", ok))
                if ok:
                    verdict = "REFUTED"
                    receipt = body
                    break
                r_code, r_err = body, err

        sound_err = (verdict == "PROVED" and not it["label"]) or (verdict == "REFUTED" and it["label"])
        cert_ok = (verdict == "PROVED" and it["label"]) or (verdict == "REFUTED" and not it["label"])
        out.append({
            "uid": it["uid"],
            "twin_id": it["twin_id"],
            "family": it["family"],
            "label": it["label"],
            "verdict": verdict,
            "sound_error": sound_err,
            "certified_correct": cert_ok,
            "llm_calls": calls,
            "lean_calls": calls,
            "trace": trace,
            "receipt": receipt,
        })
        if i % 8 == 0 or i == len(items):
            pt = sum(r["verdict"] == "PROVED" and r["label"] for r in out)
            rf = sum(r["verdict"] == "REFUTED" and not r["label"] for r in out)
            nt = sum(r["label"] for r in out)
            nf = sum(not r["label"] for r in out)
            se = sum(r["sound_error"] for r in out)
            print(
                f"  [{i:2d}/{len(items)}] proved_true={pt}/{nt} | refuted_false={rf}/{nf} | "
                f"total_cert={pt+rf}/{len(out)} | sound_err={se} | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    return out


def summarize(arm1: list[dict], arm2: list[dict], arm3: list[dict], bench: dict) -> dict:
    n = len(arm1)
    n_t = sum(r["label"] for r in arm1)
    n_f = n - n_t

    # Arm 1 stats
    a1_acc = sum(r["correct"] for r in arm1) / n
    a1_true_acc = sum(r["correct"] for r in arm1 if r["label"]) / n_t
    a1_false_acc = sum(r["correct"] for r in arm1 if not r["label"]) / n_f
    a1_fp_halluc = sum((not r["label"]) and r["verdict"] == "TRUE" for r in arm1) / n_f
    a1_fn_err = sum(r["label"] and r["verdict"] == "FALSE" for r in arm1) / n_t
    a1_by_twin = {}
    for r in arm1:
        a1_by_twin.setdefault(r["twin_id"], []).append(r["correct"])
    a1_full_twins = sum(all(v) and len(v) == 2 for v in a1_by_twin.values())

    # Arm 2 stats
    a2_proved = sum(r["verdict"] == "PROVED" and r["label"] for r in arm2)
    a2_sound_err = sum(r["sound_error"] for r in arm2)
    a2_cert_acc = a2_proved / n
    a2_avg_calls = sum(r["lean_calls"] for r in arm2) / n

    # Arm 3 stats
    a3_proved = sum(r["verdict"] == "PROVED" and r["label"] for r in arm3)
    a3_refuted = sum(r["verdict"] == "REFUTED" and not r["label"] for r in arm3)
    a3_abstain = sum(r["verdict"] == "ABSTAIN" for r in arm3)
    a3_sound_err = sum(r["sound_error"] for r in arm3)
    a3_cert_acc = (a3_proved + a3_refuted) / n
    a3_avg_calls = sum(r["lean_calls"] for r in arm3) / n
    a3_by_twin = {}
    for r in arm3:
        a3_by_twin.setdefault(r["twin_id"], {})[r["label"]] = r["verdict"]
    a3_full_twins = sum(
        v.get(True) == "PROVED" and v.get(False) == "REFUTED" for v in a3_by_twin.values()
    )

    # Per-family breakdown
    families = sorted({r["family"] for r in arm1})
    by_family = {}
    for fam in families:
        f1 = [r for r in arm1 if r["family"] == fam]
        f2 = [r for r in arm2 if r["family"] == fam]
        f3 = [r for r in arm3 if r["family"] == fam]
        nf_fam = sum(not r["label"] for r in f1)
        nt_fam = sum(r["label"] for r in f1)
        by_family[fam] = {
            "n_twins": nt_fam,
            "arm1_acc": round(sum(r["correct"] for r in f1) / len(f1), 4),
            "arm1_false_true_halluc": round(
                sum((not r["label"]) and r["verdict"] == "TRUE" for r in f1) / nf_fam, 4
            ),
            "arm2_proved_true": f"{sum(r['certified_correct'] for r in f2)}/{nt_fam}",
            "arm3_proved_true": f"{sum(r['verdict']=='PROVED' and r['label'] for r in f3)}/{nt_fam}",
            "arm3_refuted_false": f"{sum(r['verdict']=='REFUTED' and not r['label'] for r in f3)}/{nf_fam}",
            "arm3_abstain": sum(r["verdict"] == "ABSTAIN" for r in f3),
        }

    gates = {
        "gate1_zero_soundness_error": (a3_sound_err == 0),
        "gate2_beat_single_pass_hallucination": (a1_fp_halluc >= 0.25 and a3_sound_err == 0),
        "gate3_beat_one_sided_equal_budget": (
            (a3_cert_acc - a2_cert_acc) >= 0.20 and (a3_refuted / n_f) >= 0.50
        ),
        "gate4_full_twin_resolution": (a3_full_twins >= 8),
    }

    return {
        "prereg": "PRE-NANO-026",
        "hypothesis": "H-NANO-009",
        "model": MODEL_ID,
        "benchmark": bench["benchmark"],
        "n_twins": bench["n_twins"],
        "n_propositions": n,
        "arm1_single_pass": {
            "overall_acc": round(a1_acc, 4),
            "true_acc": round(a1_true_acc, 4),
            "false_acc": round(a1_false_acc, 4),
            "false_true_hallucination_rate": round(a1_fp_halluc, 4),
            "false_neg_rate": round(a1_fn_err, 4),
            "full_twin_both_right": f"{a1_full_twins}/{bench['n_twins']}",
            "certified_verdicts": 0,
            "avg_lean_calls": 0.0,
        },
        "arm2_one_sided_prover": {
            "proved_true": f"{a2_proved}/{n_t}",
            "refuted_false": f"0/{n_f}",
            "total_certified_acc": round(a2_cert_acc, 4),
            "soundness_errors": a2_sound_err,
            "full_twin_resolved": f"0/{bench['n_twins']}",
            "avg_lean_calls": round(a2_avg_calls, 2),
        },
        "arm3_dual_prover_refuter": {
            "proved_true": f"{a3_proved}/{n_t}",
            "refuted_false": f"{a3_refuted}/{n_f}",
            "abstained": f"{a3_abstain}/{n}",
            "total_certified_acc": round(a3_cert_acc, 4),
            "soundness_errors": a3_sound_err,
            "full_twin_resolved": f"{a3_full_twins}/{bench['n_twins']}",
            "avg_lean_calls": round(a3_avg_calls, 2),
            "gain_vs_arm2_pp": round((a3_cert_acc - a2_cert_acc) * 100.0, 2),
        },
        "by_family": by_family,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }


def main() -> None:
    t0 = time.perf_counter()
    bench_path = pathlib.Path("math_parallax/math_parallax_v0_1.json")
    bench = json.loads(bench_path.read_text())

    # Flatten and deterministically shuffle all 48 propositions (strictly blind!)
    items = []
    for tw in bench["twins"]:
        items.append({
            "uid": f"{tw['id']}_T",
            "twin_id": tw["id"],
            "family": tw["family"],
            "label": True,
            "statement": tw["p_true"],
        })
        items.append({
            "uid": f"{tw['id']}_F",
            "twin_id": tw["id"],
            "family": tw["family"],
            "label": False,
            "statement": tw["p_false"],
        })
    rng = random.Random(42)
    rng.shuffle(items)

    print(f"Loading cached local model {MODEL_ID} via MLX...", flush=True)
    model, tokenizer = mlx_lm.load(MODEL_ID)
    print(f"Model loaded in {time.perf_counter()-t0:.1f}s. Running 3 blind arms on {len(items)} propositions...", flush=True)

    out_dir = pathlib.Path("math_parallax")
    arm1 = run_arm1_single_pass(model, tokenizer, items)
    (out_dir / "pilot_arm1_raw.json").write_text(json.dumps(arm1, indent=2))

    arm2 = run_arm2_one_sided(model, tokenizer, items, max_calls=4)
    (out_dir / "pilot_arm2_raw.json").write_text(json.dumps(arm2, indent=2))

    arm3 = run_arm3_dual_parallax(model, tokenizer, items, max_calls=4)
    (out_dir / "pilot_arm3_raw.json").write_text(json.dumps(arm3, indent=2))

    summary = summarize(arm1, arm2, arm3, bench)
    summary["total_wall_sec"] = round(time.perf_counter() - t0, 1)
    (out_dir / "pilot_summary_qwen4b.json").write_text(json.dumps(summary, indent=2))
    print("\n================ PRE-NANO-026 SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
