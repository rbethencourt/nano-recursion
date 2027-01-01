#!/usr/bin/env python3
"""PRE-NANO-021c: Nano-Recursion v3c — Learned-Energy (E_theta) Verified Neural-MRV Search (D=0..4, Zero Rules).

Strictly follows prereg/PRE-NANO-021c.yaml (Hypothesis H-NANO-007):
  - Uses ONLY the 100.0000%-F1 zero-rule learned J_pos matrix (runs/pre_nano_021b_learned_J_pos.npy,
    discovered from solvable solutions with ZERO peer masks) as an intrinsic neural verifier!
  - Compares three clean arms on ID(500), OOD-Hard(500), and blind isolated 436-board v1.2 PARALLAX:
      Arm 1: v3c_v3a_E_tree (Frozen 2.66M ClosedLoopEnergyReLAT + pure Neural-MRV D=0..4 + E_theta halt/select)
      Arm 2: v3c_v3a_E_tree_polish (Arm 1 D=4 + 400-step rule-free Async Boltzmann polish on unsolved boards)
      Arm 3: v3c_v2s_E_tree (Frozen 2.72M v2s from PR #399 + identical Neural-MRV D=0..4 + E_theta halt/select)
  - ZERO hardcoded Sudoku rules, ZERO candidate pre-filtering, ZERO external solver!
"""
from __future__ import annotations

import datetime
import json
import pathlib
import time

import mlx.core as mx
import numpy as np

from eval_parallax_both_stalled_probes import forward_with_latents
from maze_data import compute_auroc
from nano_recursion_v3 import ClosedLoopEnergyReLAT, EnergyReLATConfig
from run_pre_nano_009_arloop_v2 import LoopedNanoGPTv2, LoopedV2Config
from run_pre_nano_018_neural_mrv_tree import select_pivot
from run_pre_nano_021b_async_energy import async_boltzmann_energy_descent, grade_blind_dict
from score_upstream_v1_2_blind import parse_pairs
from sudoku_data import load_or_build_sudoku_splits, verify_sudoku_exact


def learned_energy_eval(
    boards: np.ndarray,
    probs: np.ndarray,
    j_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate purely learned E_hard, E_soft, and clamped discrete prediction (1..9) via J_pos ONLY."""
    B = len(boards)
    is_given = boards > 0
    g_idx = np.clip(boards - 1, 0, 8)
    eye9 = np.eye(9, dtype=np.float32)
    x_oh = np.where(is_given[:, :, None], eye9[g_idx], 0.0)
    p_clamped = np.where(is_given[:, :, None], x_oh, probs).astype(np.float32)

    pred_idx = np.argmax(p_clamped, axis=-1)  # 0..8
    p_hard = eye9[pred_idx].reshape(B, 729)
    p_soft = p_clamped.reshape(B, 729)

    e_hard = 0.5 * np.sum((p_hard @ j_np) * p_hard, axis=-1)
    e_soft = 0.5 * np.sum((p_soft @ j_np) * p_soft, axis=-1)
    return e_hard.astype(np.float32), e_soft.astype(np.float32), (pred_idx + 1).astype(np.int32)


def run_model_batched(model, arch: str, boards: np.ndarray, n_loops: int = 36, bs: int = 128):
    """Run either v3a or v2s batched, returning (probs (B,81,9), u_score (B,), relat_or_zero (B,))."""
    pr_l, u_l, rel_l = [], [], []
    for s in range(0, len(boards), bs):
        xb = mx.array(boards[s : s + bs])
        if arch == "v3a":
            o = model.infer_single(xb, n_loops=n_loops, noise_std=0.0)
            u = o["u_ent"] + 0.35 * o["u_minc"]
            mx.eval(o["p_clamped"], u, o["e_relat"])
            pr_l.append(np.asarray(o["p_clamped"], dtype=np.float32))
            u_l.append(np.asarray(u, dtype=np.float32))
            rel_l.append(np.asarray(o["e_relat"], dtype=np.float32))
        else:
            pr, ent, mc, _ = forward_with_latents(model, xb, n_loops=n_loops)
            u = ent + 0.35 * mc
            mx.eval(pr, u)
            pr_l.append(np.asarray(pr, dtype=np.float32))
            u_l.append(np.asarray(u, dtype=np.float32))
            rel_l.append(np.zeros((len(xb),), dtype=np.float32))
    return np.concatenate(pr_l), np.concatenate(u_l), np.concatenate(rel_l)


def energy_verified_neural_tree(
    model,
    arch: str,
    puzzles: np.ndarray,
    j_np: np.ndarray,
    max_depth: int = 4,
    k_branch: int = 24,
    k_leaf: int = 48,
    beam_width: int = 8,
) -> dict[int, dict]:
    """Pure Neural-MRV top-2 Tree-of-Loops verified & early-halted strictly by 100%-F1 learned E_theta!

    ZERO Sudoku rules, ZERO candidate pre-filtering:
      - Depth 0 runs 1 pass at K=k_leaf. Any puzzle reaching learned E_hard <= 1e-4 HALTS IMMEDIATELY!
      - Each depth d=1..max_depth expands every active frontier node on its top-2 Neural-MRV guesses
        (capped at `beam_width` lowest-energy frontier nodes per puzzle for D=4 so compute stays tiny!).
      - A puzzle halts the instant ANY branch hits learned E_hard <= 1e-4, recording exact branch work count!
    """
    N = len(puzzles)
    max_possible_branches = 1 + sum(min(2**d, 2 * beam_width) for d in range(1, max_depth + 1))

    # Depth 0
    pr0, u0, rel0 = run_model_batched(model, arch, puzzles, n_loops=k_leaf)
    eh0, es0, pred0 = learned_energy_eval(puzzles, pr0, j_np)

    best_eh = eh0.copy()
    best_es = es0.copy()
    best_u = u0.copy()
    best_rel = rel0.copy()
    best_pred = pred0.copy()
    best_probs = pr0.copy()
    branches_used = np.ones((N,), dtype=np.float32)

    def make_snapshot(d: int) -> dict:
        max_b = float(1 + sum(min(2**k, 2 * beam_width) for k in range(1, d + 1)))
        work_frac = branches_used / max_b
        score = best_eh + 0.50 * best_es + 0.25 * work_frac + 0.15 * best_u + 0.05 * best_rel
        return {
            "best_pred": best_pred.copy(),
            "best_probs": best_probs.copy(),
            "e_hard": best_eh.copy(),
            "e_soft": best_es.copy(),
            "u_best": best_u.copy(),
            "relat_best": best_rel.copy(),
            "branches_used": branches_used.copy(),
            "work_frac": work_frac.copy(),
            "score": score.astype(np.float32),
            "avg_branches": round(float(branches_used.mean()), 2),
            "zero_energy_rate": round(float((best_eh <= 1e-4).mean()), 4),
        }

    results: dict[int, dict] = {0: make_snapshot(0)}

    # Active frontier per puzzle: list of (board, probs, e_rank)
    frontier: dict[int, list[tuple[np.ndarray, np.ndarray, float]]] = {}
    for i in range(N):
        if best_eh[i] > 1e-4:
            frontier[i] = [(puzzles[i], pr0[i], float(eh0[i] + 0.5 * es0[i]))]

    for d in range(1, max_depth + 1):
        child_puz_idx: list[int] = []
        child_boards: list[np.ndarray] = []

        for i, nodes in frontier.items():
            if best_eh[i] <= 1e-4:
                continue
            # Keep top beam_width lowest-energy nodes per puzzle to stay ultra-fast at D=4!
            nodes_sorted = sorted(nodes, key=lambda x: x[2])[:beam_width]
            for b_arr, p_arr, _ in nodes_sorted:
                pivot, d1, d2, _ = select_pivot(b_arr, p_arr, mode="neural_mrv")
                if pivot < 0:
                    continue
                for cand in (d1, d2):
                    nb = b_arr.copy()
                    nb[pivot] = cand
                    child_puz_idx.append(i)
                    child_boards.append(nb)

        if not child_boards:
            results[d] = make_snapshot(d)
            continue

        cb_np = np.stack(child_boards, axis=0)
        k_run = k_leaf if d == max_depth else k_branch
        pr_c, u_c, rel_c = run_model_batched(model, arch, cb_np, n_loops=k_run)
        eh_c, es_c, pred_c = learned_energy_eval(cb_np, pr_c, j_np)

        next_frontier: dict[int, list[tuple[np.ndarray, np.ndarray, float]]] = {}
        for idx_c, p_i in enumerate(child_puz_idx):
            branches_used[p_i] += 1.0
            eh = float(eh_c[idx_c])
            es = float(es_c[idx_c])
            u = float(u_c[idx_c])
            rl = float(rel_c[idx_c])
            rank_new = eh + 0.50 * es + 0.10 * u
            rank_old = float(best_eh[p_i] + 0.50 * best_es[p_i] + 0.10 * best_u[p_i])

            if rank_new < rank_old:
                best_eh[p_i] = eh
                best_es[p_i] = es
                best_u[p_i] = u
                best_rel[p_i] = rl
                best_pred[p_i] = pred_c[idx_c]
                best_probs[p_i] = pr_c[idx_c]

            if best_eh[p_i] > 1e-4:
                next_frontier.setdefault(p_i, []).append((cb_np[idx_c], pr_c[idx_c], rank_new))

        # Drop any puzzle that hit learned E_hard == 0 at this depth!
        frontier = {p_i: ns for p_i, ns in next_frontier.items() if best_eh[p_i] > 1e-4}
        results[d] = make_snapshot(d)

    return results


def apply_boltzmann_polish(
    puzzles: np.ndarray,
    snap: dict,
    j_mx: mx.array,
    n_chains: int = 32,
    max_steps: int = 400,
    seed: int = 42,
) -> dict:
    """Apply a tiny 400-step rule-free Async Boltzmann polish ONLY to boards still at E_hard > 0."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in snap.items()}
    unsol = np.where(out["e_hard"] > 1e-4)[0]
    if len(unsol) == 0:
        out["polish_extra_solved"] = 0
        return out

    res = async_boltzmann_energy_descent(
        puzzles[unsol],
        j_mx,
        p_init_np=out["best_probs"][unsol],
        n_chains=n_chains,
        max_steps=max_steps,
        seed=seed,
    )
    extra = 0
    for k_i, idx in enumerate(unsol):
        if res["e_min"][k_i] < out["e_hard"][idx]:
            if out["e_hard"][idx] > 1e-4 and res["e_min"][k_i] <= 1e-4:
                extra += 1
            out["e_hard"][idx] = res["e_min"][k_i]
            out["e_soft"][idx] = min(out["e_soft"][idx], res["e_min"][k_i])
            out["best_pred"][idx] = res["pred_digits"][k_i]
    # Recompute unified blind score cleanly
    polish_work = np.zeros(len(puzzles), dtype=np.float32)
    polish_work[unsol] = res["work_frac"]
    out["score"] = (
        out["e_hard"]
        + 0.50 * out["e_soft"]
        + 0.25 * out["work_frac"]
        + 0.25 * polish_work
        + 0.15 * out["u_best"]
        + 0.05 * out["relat_best"]
    ).astype(np.float32)
    out["polish_extra_solved"] = extra
    out["zero_energy_rate"] = round(float((out["e_hard"] <= 1e-4).mean()), 4)
    return out


def main() -> None:
    t0 = time.perf_counter()
    splits = load_or_build_sudoku_splits("runs/sudoku_splits_v1.npz")
    j_np = np.load("runs/pre_nano_021b_learned_J_pos.npy").astype(np.float32)
    j_mx = mx.array(j_np)

    # Load both frozen neural models (ZERO retraining!)
    m_v3a = ClosedLoopEnergyReLAT(EnergyReLATConfig())
    m_v3a.load_weights("runs/pre_nano_021_v3a_energy_relat.safetensors")

    m_v2s = LoopedNanoGPTv2(LoopedV2Config(vocab_size=10, out_dim=9, grid_size=9, use_dwconv=False, domain="sudoku"))
    m_v2s.load_weights("runs/pre_nano_009_sudoku_arloop_v2.safetensors")
    pw = np.asarray(m_v2s.core[0].proj.weight).copy()
    pw[:, 7 * 32 : 8 * 32] *= 1.3
    m_v2s.core[0].proj.weight = mx.array(pw)
    mx.eval(m_v3a.parameters(), m_v2s.parameters())

    # 1. Standard OOD-Hard(500) & ID(500) Evaluation
    print("=== STANDARD OOD-HARD(500, 22-28 CLUES) — ENERGY-VERIFIED NEURAL-MRV TREE (ZERO RULES) ===")
    std_res: dict = {}
    for arm_name, mdl, arch in [("v3c_v3a", m_v3a, "v3a"), ("v3c_v2s", m_v2s, "v2s")]:
        t_a = time.perf_counter()
        tree_ood = energy_verified_neural_tree(mdl, arch, splits["ood_hard"]["puzzles"], j_np, max_depth=4)
        pol_ood = apply_boltzmann_polish(splits["ood_hard"]["puzzles"], tree_ood[4], j_mx, n_chains=32, max_steps=400)
        tree_id = energy_verified_neural_tree(mdl, arch, splits["id"]["puzzles"], j_np, max_depth=2)
        arm_sec = round(time.perf_counter() - t_a, 2)

        arm_rec = {"sec": arm_sec, "id_d2": {}, "ood_hard": {}}
        m_id = verify_sudoku_exact(splits["id"]["puzzles"], splits["id"]["solutions"], tree_id[2]["best_pred"])
        m_id["avg_branches"] = tree_id[2]["avg_branches"]
        arm_rec["id_d2"] = m_id

        for d in range(5):
            m = verify_sudoku_exact(splits["ood_hard"]["puzzles"], splits["ood_hard"]["solutions"], tree_ood[d]["best_pred"])
            m["avg_branches"] = tree_ood[d]["avg_branches"]
            arm_rec["ood_hard"][f"D{d}"] = m
        mp = verify_sudoku_exact(splits["ood_hard"]["puzzles"], splits["ood_hard"]["solutions"], pol_ood["best_pred"])
        mp["avg_branches"] = pol_ood["avg_branches"]
        mp["polish_extra_solved"] = pol_ood["polish_extra_solved"]
        arm_rec["ood_hard"]["D4_polish"] = mp
        std_res[arm_name] = arm_rec

        print(
            f"  [{arm_name}] ID(D2)={m_id['exact_board_acc']*100:5.1f}% (avg_b={m_id['avg_branches']:.2f}) | "
            f"OOD-Hard: D0={arm_rec['ood_hard']['D0']['exact_board_acc']*100:5.1f}% -> "
            f"D1={arm_rec['ood_hard']['D1']['exact_board_acc']*100:5.1f}% -> "
            f"D2={arm_rec['ood_hard']['D2']['exact_board_acc']*100:5.1f}% -> "
            f"D3={arm_rec['ood_hard']['D3']['exact_board_acc']*100:5.1f}% -> "
            f"D4={arm_rec['ood_hard']['D4']['exact_board_acc']*100:5.1f}% (avg_b={arm_rec['ood_hard']['D4']['avg_branches']:.2f}) -> "
            f"D4+Polish={mp['exact_board_acc']*100:5.1f}% (+{mp['polish_extra_solved']}) [{arm_sec:.1f}s]"
        )

    # 2. Blind Isolated 436-Board v1.2 PARALLAX Evaluation!
    base = pathlib.Path("runs/upstream_v1_2")
    pairs = parse_pairs(base / "pairs.txt")
    strata = json.loads((base / "strata.json").read_text())
    cases_by_src = {c["source"]: c for c in strata["cases"]}
    assert len(pairs) == 218

    board_strs = [s for p in pairs for s in (p["sol_str"], p["imp_str"])]
    assert len(set(board_strs)) == 436
    perm = np.random.default_rng(4218).permutation(436)
    shuf_strs = [board_strs[i] for i in perm]
    shuf_boards = np.array([[int(c) for c in s] for s in shuf_strs], dtype=np.int32)

    idx_all = np.arange(218)
    idx_rev = np.array([i for i, p in enumerate(pairs) if cases_by_src[p["source"]]["review"][:2] == ["stall", "stall"]])
    idx_sng = np.array([i for i, p in enumerate(pairs) if cases_by_src[p["source"]]["singles"][:2] == ["stall", "stall"]])
    idx_hal = np.array([i for i, p in enumerate(pairs) if cases_by_src[p["source"]]["hall"][:2] == ["stall", "stall"]])
    idx_int = np.array([i for i in idx_hal if pairs[i]["source"] != 405])
    strata_masks = {
        "all_218": idx_all,
        "review_212": idx_rev,
        "singles_19": idx_sng,
        "hall_7": idx_hal,
        "intersection_6": idx_int,
    }

    print("\n=== BLIND ISOLATED v1.2 PARALLAX SCORING (436 SHUFFLED BOARDS, ZERO SUDOKU RULES) ===")
    print(f"{'Method':<22s} | {'All 218 (Sol/Win/AU)':<24s} | {'Singles 19 (Sol/Win/AU)':<24s} | {'Hall 7 (Sol/Win)':<16s} | {'Inter 6 (Sol/Win)':<16s} | {'Imp E=0 FP'}")
    print("-" * 124)

    blind_res: dict = {}
    for arm_name, mdl, arch in [("v3c_v3a", m_v3a, "v3a"), ("v3c_v2s", m_v2s, "v2s")]:
        t_b = time.perf_counter()
        tr = energy_verified_neural_tree(mdl, arch, shuf_boards, j_np, max_depth=4)
        pol = apply_boltzmann_polish(shuf_boards, tr[4], j_mx, n_chains=32, max_steps=400)
        b_sec = round(time.perf_counter() - t_b, 2)

        snaps = [(f"{arm_name}_E_D{d}", tr[d]) for d in range(5)] + [(f"{arm_name}_E_D4_polish", pol)]
        for tag, snap in snaps:
            st, solved, s_sc, i_sc = grade_blind_dict(pairs, strata_masks, shuf_strs, snap["best_pred"], snap["score"])
            emap = {shuf_strs[i]: float(snap["e_hard"][i]) for i in range(436)}
            bmap = {shuf_strs[i]: float(snap["branches_used"][i]) for i in range(436)}
            imp_fp = int(sum(1 for p in pairs if emap[p["imp_str"]] <= 1e-4))
            sol_b = float(np.mean([bmap[p["sol_str"]] for p in pairs]))
            imp_b = float(np.mean([bmap[p["imp_str"]] for p in pairs]))

            # Save key blind submission .txt files for offline grade_blind_scores.py verification!
            if tag.endswith("_D3") or tag.endswith("_D4") or tag.endswith("_D4_polish"):
                lines = [f"{shuf_strs[i]} {float(snap['score'][i]):.8f}" for i in range(436)]
                (base / f"blind_scores_{tag}.txt").write_text("\n".join(lines) + "\n")

            hall7_det = {}
            for i in idx_hal:
                src = pairs[i]["source"]
                hall7_det[str(src)] = {
                    "solved": bool(solved[i]),
                    "sol_score": round(float(s_sc[i]), 5),
                    "imp_score": round(float(i_sc[i]), 5),
                    "sol_branches": int(bmap[pairs[i]["sol_str"]]),
                    "imp_branches": int(bmap[pairs[i]["imp_str"]]),
                    "imp_gt_sol": bool(i_sc[i] > s_sc[i]),
                }

            blind_res[tag] = {
                "avg_branches_all": snap["avg_branches"],
                "sol_avg_branches": round(sol_b, 2),
                "imp_avg_branches": round(imp_b, 2),
                "branch_ratio_imp_over_sol": round(imp_b / max(1e-6, sol_b), 2),
                "imp_zero_energy_fp": imp_fp,
                "strata": st,
                "hall7_per_source": hall7_det,
            }
            sa, s19, s7, s6 = st["all_218"], st["singles_19"], st["hall_7"], st["intersection_6"]
            print(
                f"{tag:<22s} | {sa['solved']:3d}/218 {sa['win_rate_half_ties']*100:5.1f}% ({sa['auroc']:.4f}) | "
                f"{s19['solved']:2d}/19  {s19['win_rate_half_ties']*100:5.1f}% ({s19['auroc']:.4f})  | "
                f"{s7['solved']}/7  {s7['wins']}/7 ({s7['win_rate_half_ties']*100:5.1f}%) | "
                f"{s6['solved']}/6  {s6['wins']}/6 ({s6['win_rate_half_ties']*100:5.1f}%) | {imp_fp}"
            )
        print(f"  [arm {arm_name} blind 436 total: {b_sec:.1f}s]")

    # Inspect Hall-7 detail on the strongest arm!
    best_tag = max(
        ("v3c_v3a_E_D4_polish", "v3c_v2s_E_D4_polish"),
        key=lambda t: (blind_res[t]["strata"]["all_218"]["auroc"], blind_res[t]["strata"]["all_218"]["solved"]),
    )
    print(f"\n=== HALL 7 DETAIL ({best_tag}) ===")
    for src in (44, 52, 136, 221, 405, 411, 473):
        d = blind_res[best_tag]["hall7_per_source"][str(src)]
        print(
            f"  source {src:3d} | solved={str(d['solved']):5s} | branches sol={d['sol_branches']:2d} imp={d['imp_branches']:2d} | "
            f"sol_sc={d['sol_score']:.4f} imp_sc={d['imp_score']:.4f} win={d['imp_gt_sol']}"
        )

    # Gate checks (exact prereg/PRE-NANO-021c.yaml!)
    def is_mono(arm_prefix: str) -> bool:
        sols = [blind_res[f"{arm_prefix}_E_D{d}"]["strata"]["all_218"]["solved"] for d in range(5)]
        aus = [blind_res[f"{arm_prefix}_E_D{d}"]["strata"]["all_218"]["auroc"] for d in range(5)]
        return all(sols[i + 1] >= sols[i] for i in range(4)) and all(aus[i + 1] >= aus[i] for i in range(4))

    best_ood_acc = max(
        std_res["v3c_v3a"]["ood_hard"]["D4_polish"]["exact_board_acc"],
        std_res["v3c_v2s"]["ood_hard"]["D4_polish"]["exact_board_acc"],
    )
    bt = blind_res[best_tag]
    bs = bt["strata"]
    gates = {
        "gate1_monotonic_depth_no_d3_collapse": bool(is_mono("v3c_v3a") or is_mono("v3c_v2s")),
        "gate1_v3a_mono": is_mono("v3c_v3a"),
        "gate1_v2s_mono": is_mono("v3c_v2s"),
        "gate2_ood_hard_sota": bool(best_ood_acc >= 0.94),
        "gate3_blind_v1_2_solve_sota": bool(bs["all_218"]["solved"] >= 210 and bs["singles_19"]["solved"] >= 18),
        "gate4_blind_parallax_sota": bool(
            bs["all_218"]["win_rate_half_ties"] >= 0.96
            and bs["all_218"]["auroc"] >= 0.96
            and bs["singles_19"]["wins"] >= 18
            and bs["singles_19"]["auroc"] >= 0.94
            and bs["hall_7"]["wins"] == 7
            and bs["intersection_6"]["wins"] == 6
            and bt["imp_zero_energy_fp"] == 0
        ),
    }
    gates["all_pass"] = bool(
        gates["gate1_monotonic_depth_no_d3_collapse"]
        and gates["gate2_ood_hard_sota"]
        and gates["gate3_blind_v1_2_solve_sota"]
        and gates["gate4_blind_parallax_sota"]
    )

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-021c",
        "hypothesis": "H-NANO-007",
        "total_sec": round(time.perf_counter() - t0, 2),
        "best_arm": best_tag,
        "standard_splits": std_res,
        "blind_v1_2_parallax": blind_res,
        "gates": gates,
    }
    out_p = pathlib.Path("runs/pre_nano_021c_v3c_results.json")
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_p} | total_sec={report['total_sec']}s")
    print("GATES:", json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
