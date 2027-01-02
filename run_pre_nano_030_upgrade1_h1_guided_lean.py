#!/usr/bin/env python3
"""PRE-NANO-030 Upgrade 1: Active-H^1-Guided Standalone Lean v4.37.1 Refutation (Closing the Hermeneutic Circle!).

Tests whether the Active Hodge H^1 harmonic conflict vector `c_harm` from our frozen
3.02M JEPA-Dirac-Loop directly accelerates formal Lean v4.37.1 refutation on all 218
real Blind v1.2 impossible 9x9 Sudoku twins (especially the hardest Singles-19, Hall-7,
and Inter-6 strata)!

Fair, leak-free 3-way comparison (IDENTICAL J_pos peers, IDENTICAL Lean RefuteCert grammar!):
  1. `row_major_mrv`: Standard MRV (breaks ties by cell index 0..80 — our Track 2 baseline).
  2. `random_mrv_5seed`: Mean over 5 random MRV tie-breaking orders (controls for row-major luck!).
  3. `active_h1_guided`: Uses frozen JEPA-Dirac-Loop's per-cell Active Hodge H^1 harmonic energy
     `h1_node(u) = sum_{e ni u} ||c_harm(e)||_2` (plus soft-MRV tie-breaking over cells with
     minimum candidates) to branch FIRST on cells sitting directly on the active contradiction cycle!
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile
import time

import mlx.core as mx
import numpy as np

from run_pre_nano_030_lean_certifiers import LEAN_BIN, SUDOKU_REFUTE_LEAN_HEADER, build_jpos_peers
from run_pre_nano_030_track1_jepa_dirac_sudoku import DiracLoopSudoku, build_jpos_topology, eval_dirac_sudoku
from score_upstream_v1_2_blind import parse_pairs

ROOT = pathlib.Path(__file__).resolve().parent


def compute_node_h1_scores(boards: np.ndarray, P: np.ndarray, topo: dict[str, np.ndarray]) -> np.ndarray:
    """Compute per-cell Active Hodge H^1 harmonic intensity `h1_node(i, u)` strictly from learned J_pos."""
    N = boards.shape[0]
    src_idx = topo["src_idx"]
    dst_idx = topo["dst_idx"]
    p_u = P[:, src_idx, :]
    p_v = P[:, dst_idx, :]
    edge_clash = np.sum(p_u * p_v, axis=-1)
    cochain = (p_u - p_v) * np.sqrt(p_u * p_v + 1e-12)
    cell_unc = 1.0 - np.max(P, axis=-1)

    node_h1 = np.zeros((N, 81), dtype=np.float32)
    for i in range(N):
        act_e_mask = (edge_clash[i] > 0.03) | ((cell_unc[i, src_idx] > 0.10) & (cell_unc[i, dst_idx] > 0.10))
        e_ids = np.where(act_e_mask)[0]
        if len(e_ids) == 0:
            # Fallback to cell uncertainty if active edge mask is empty
            node_h1[i] = cell_unc[i]
            continue
        u_e = src_idx[e_ids]
        v_e = dst_idx[e_ids]
        nodes = np.unique(np.concatenate([u_e, v_e]))
        node_map = {int(v): k for k, v in enumerate(nodes)}
        B_act = np.zeros((len(e_ids), len(nodes)), dtype=np.float32)
        for row_k, (u_g, v_g) in enumerate(zip(u_e, v_e)):
            B_act[row_k, node_map[int(u_g)]] = 1.0
            B_act[row_k, node_map[int(v_g)]] = -1.0
        U_a, S_a, _ = np.linalg.svd(B_act, full_matrices=False)
        rank = int(np.sum(S_a > 1e-4))
        c_act = cochain[i, e_ids, :]
        c_harm = c_act - U_a[:, :rank] @ (U_a[:, :rank].T @ c_act) if rank > 0 else c_act
        e_mag = np.sqrt(np.sum(c_harm ** 2, axis=1) + 1e-12)  # (n_e,)
        for row_k, (u_g, v_g) in enumerate(zip(u_e, v_e)):
            node_h1[i, int(u_g)] += e_mag[row_k]
            node_h1[i, int(v_g)] += e_mag[row_k]
        # Small tie-breaker by cell uncertainty for cells outside active edges
        node_h1[i] += 1e-3 * cell_unc[i]
    return node_h1


def extract_cert_prioritized(
    board: list[int], peers: list[list[int]], priority: np.ndarray, max_nodes: int = 8192
) -> tuple[str | None, int]:
    """Bounded J_pos refutation search breaking MRV ties by `priority[u]` (higher priority branched first)."""
    nodes = [0]

    def dfs(grid: list[int]) -> str | None:
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return None
        for u in range(81):
            du = grid[u]
            if du > 0:
                for v in peers[u]:
                    if v > u and grid[v] == du:
                        return f"(.peerClash {u} {v})"
        best_u = -1
        best_cands: list[int] | None = None
        best_len = 10
        best_prio = -1e18
        for u in range(81):
            if grid[u] == 0:
                blocked = {grid[v] for v in peers[u] if grid[v] > 0}
                cands = [d for d in range(1, 10) if d not in blocked]
                lc = len(cands)
                if lc == 0:
                    return f"(.deadCell {u})"
                if lc == 1:
                    # Unit propagation (forced naked single — always zero branching cost!)
                    best_u = u
                    best_cands = cands
                    break
                pu = float(priority[u])
                if lc < best_len or (lc == best_len and pu > best_prio):
                    best_len = lc
                    best_prio = pu
                    best_u = u
                    best_cands = cands
        if best_u == -1:
            return None
        assert best_cands is not None
        sub_pairs = []
        for d in best_cands:
            grid[best_u] = d
            sub = dfs(grid)
            grid[best_u] = 0
            if sub is None:
                return None
            sub_pairs.append((d, sub))
        br = ".nil"
        for d, sub in reversed(sub_pairs):
            br = f"(.cons {d} {sub} {br})"
        return f"(.branch {best_u} {br})"

    cert = dfs(list(board))
    return cert, nodes[0]


def _check_lean(code: str, timeout: int = 120) -> tuple[bool, float]:
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as f:
        f.write(code)
        p = f.name
    try:
        proc = subprocess.run([LEAN_BIN, p], capture_output=True, text=True, timeout=timeout)
        return proc.returncode == 0, (time.perf_counter() - t0) * 1000.0
    finally:
        pathlib.Path(p).unlink(missing_ok=True)


def verify_certs_in_lean(certs_info: list[tuple[int, list[tuple[int, int]], str, int]]) -> tuple[int, float]:
    """Mechanically verify all extracted certificates in standalone zero-import Lean v4.37.1."""
    items = sorted(certs_info, key=lambda x: x[3])
    verified = 0
    total_ms = 0.0
    i = 0
    while i < len(items):
        chunk = []
        tot_n = 0
        while i < len(items) and len(chunk) < 20 and (not chunk or tot_n + items[i][3] <= 1500):
            chunk.append(items[i])
            tot_n += items[i][3]
            i += 1
        lines = [SUDOKU_REFUTE_LEAN_HEADER, ""]
        for src, givens, cert, _ in chunk:
            b_str = "[" + ", ".join(f"({u}, {d})" for u, d in givens) + "]"
            lines.append(f"""def board_{src} : List (Nat × Nat) := {b_str}
theorem refute_h1_src_{src} :
    ¬ (∃ sol : Nat → Nat, ValidSol sol ∧ MatchesBoard board_{src} sol) :=
  refute_board board_{src} {cert} (by decide)
""")
        ok, ms = _check_lean("\n".join(lines), timeout=120)
        total_ms += ms
        if ok:
            verified += len(chunk)
        else:
            for src, givens, cert, _ in chunk:
                b_str = "[" + ", ".join(f"({u}, {d})" for u, d in givens) + "]"
                code = SUDOKU_REFUTE_LEAN_HEADER + f"""
def board_{src} : List (Nat × Nat) := {b_str}
theorem refute_h1_src_{src} :
    ¬ (∃ sol : Nat → Nat, ValidSol sol ∧ MatchesBoard board_{src} sol) :=
  refute_board board_{src} {cert} (by decide)
"""
                ok_i, ms_i = _check_lean(code, timeout=60)
                total_ms += ms_i
                if ok_i:
                    verified += 1
    return verified, total_ms


def main() -> None:
    t0 = time.perf_counter()
    topo = build_jpos_topology()
    peers = build_jpos_peers()

    base = ROOT / "runs" / "upstream_v1_2"
    pairs = parse_pairs(base / "pairs.txt")
    strata = json.loads((base / "strata.json").read_text())
    cases = {c["source"]: c for c in strata["cases"]}
    s19_idx = [i for i, p in enumerate(pairs) if cases[p["source"]]["singles"][:2] == ["stall", "stall"]]
    h7_idx = [i for i, p in enumerate(pairs) if cases[p["source"]]["hall"][:2] == ["stall", "stall"]]
    i6_idx = [i for i, p in enumerate(pairs) if cases[p["source"]]["hall"][:2] == ["stall", "stall"] and p["source"] != 405]

    imp_boards = np.array([[int(c) for c in p["imp_str"]] for p in pairs], dtype=np.int32)
    sol_boards = np.array([[int(c) for c in p["sol_str"]] for p in pairs], dtype=np.int32)

    # Run frozen flagship JEPA-Dirac-Loop (seed 42) once at K=128 TAPS to get per-cell Active H^1!
    model = DiracLoopSudoku(topo=topo, d_model=256, n_heads=8, d_e=32)
    model.load_weights(str(ROOT / "runs" / "pre_nano_030_1b_24k_unique_mv_jepa_seed42.safetensors"))
    mx.eval(model.parameters())
    _, aux = eval_dirac_sudoku(model, imp_boards, None, ks=(128,), use_taps=True)
    node_h1 = compute_node_h1_scores(imp_boards, aux["probs"], topo)

    # Also test pure cell entropy (ablation: does Active H^1 beat plain neural entropy too?!)
    P = aux["probs"]
    pc = np.clip(P, 1e-6, 1.0)
    node_ent = -np.sum(pc * np.log(pc), axis=-1).astype(np.float32)

    def eval_strategy(name: str, prio_mat: np.ndarray, verify_lean: bool = False) -> dict:
        nodes_arr = []
        certs_info = []
        for idx, p in enumerate(pairs):
            b = imp_boards[idx].tolist()
            cert, nn = extract_cert_prioritized(b, peers, prio_mat[idx], max_nodes=8192)
            assert cert is not None, f"{name} failed on idx={idx}"
            nodes_arr.append(nn)
            givens = [(u, b[u]) for u in range(81) if b[u] > 0]
            certs_info.append((p["source"], givens, cert, nn))
        arr = np.array(nodes_arr, dtype=np.float64)
        res = {
            "all218_mean": round(float(arr.mean()), 1),
            "all218_median": round(float(np.median(arr)), 1),
            "all218_total_nodes": int(arr.sum()),
            "all218_max": int(arr.max()),
            "singles19_mean": round(float(arr[s19_idx].mean()), 1),
            "singles19_median": round(float(np.median(arr[s19_idx])), 1),
            "hall7_mean": round(float(arr[h7_idx].mean()), 1),
            "inter6_mean": round(float(arr[i6_idx].mean()), 1),
        }
        if verify_lean:
            n_ver, tot_ms = verify_certs_in_lean(certs_info)
            res["lean_verified"] = f"{n_ver}/218"
            res["lean_total_sec"] = round(tot_ms / 1000.0, 2)
            res["lean_avg_ms"] = round(tot_ms / max(1, n_ver), 1)
        return res

    # 1. Row-major MRV (Track 2 baseline: cell 0 highest priority -> -arange(81))
    row_prio = np.tile(-np.arange(81, dtype=np.float32), (218, 1))
    res_row = eval_strategy("row_major_mrv", row_prio, verify_lean=False)

    # 2. Random MRV (mean across 5 random tie-breaking seeds)
    rand_runs = []
    for sd in (1, 2, 3, 4, 5):
        rng = np.random.default_rng(sd)
        rp = rng.random((218, 81), dtype=np.float32)
        rand_runs.append(eval_strategy(f"random_mrv_s{sd}", rp, verify_lean=False))
    res_rand = {
        k: round(float(np.mean([r[k] for r in rand_runs])), 1)
        for k in ("all218_mean", "all218_median", "all218_total_nodes", "all218_max", "singles19_mean", "singles19_median", "hall7_mean", "inter6_mean")
    }

    # 3. Neural Cell Entropy Guided MRV (ablation!)
    res_ent = eval_strategy("neural_entropy_mrv", node_ent, verify_lean=False)

    # 4. Active Hodge H^1 Guided MRV (AND verify ALL 218/218 proofs mechanically in Lean v4.37.1!)
    res_h1 = eval_strategy("active_h1_guided_mrv", node_h1, verify_lean=True)

    # Soundness check: 0/218 on solvable twins
    sol_fp = 0
    for idx in range(218):
        cert, _ = extract_cert_prioritized(sol_boards[idx].tolist(), peers, node_h1[idx], max_nodes=8192)
        if cert is not None:
            sol_fp += 1
    assert sol_fp == 0

    print("\n================ [UPGRADE 1: ACTIVE-H^1-GUIDED LEAN v4.37.1 REFUTATION (218/218 BLIND v1.2)] ================", flush=True)
    for nm, r in [("Row-Major MRV (Track 2)", res_row), ("Random MRV (5-seed avg)", res_rand), ("Neural Entropy MRV", res_ent), ("Active H^1 Guided MRV", res_h1)]:
        print(
            f"  {nm:<25s} | All218 mean={r['all218_mean']:6.1f} (med={r['all218_median']:5.1f}, max={r['all218_max']:4.0f}) | "
            f"Sng19 mean={r['singles19_mean']:6.1f} | Hall7 mean={r['hall7_mean']:6.1f} | Inter6 mean={r['inter6_mean']:6.1f}",
            flush=True,
        )
    print(f"  Active-H^1 Lean v4.37.1 check: {res_h1['lean_verified']} in {res_h1['lean_total_sec']}s ({res_h1['lean_avg_ms']} ms/board; 0/218 solvable FP)", flush=True)

    out = {
        "row_major_mrv": res_row,
        "random_mrv_5seed": res_rand,
        "neural_entropy_mrv": res_ent,
        "active_h1_guided_mrv": res_h1,
        "solvable_fp": sol_fp,
        "speedup_vs_row_all218_nodes": round(res_row["all218_mean"] / res_h1["all218_mean"], 2),
        "speedup_vs_rand_all218_nodes": round(res_rand["all218_mean"] / res_h1["all218_mean"], 2),
        "speedup_vs_row_singles19_nodes": round(res_row["singles19_mean"] / res_h1["singles19_mean"], 2),
        "speedup_vs_row_hall7_nodes": round(res_row["hall7_mean"] / res_h1["hall7_mean"], 2),
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    p = ROOT / "runs" / "pre_nano_030_upgrade1_h1_guided_lean.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p} | Speedup vs Row-Major: All218={out['speedup_vs_row_all218_nodes']}x, Sng19={out['speedup_vs_row_singles19_nodes']}x, Hall7={out['speedup_vs_row_hall7_nodes']}x", flush=True)


if __name__ == "__main__":
    main()
