#!/usr/bin/env python3
"""Matched-wall-count paired twin control (default: uniform corridor sampling).

For each of 500 mazes per split (ID: 6..16, OOD-Med: 18..28, OOD-Hard: 30..50):
  - Copy A (Connected Twin, 129 walls): block an eligible open corridor cell
    OFF the unique shortest path (BFS verified connected, same shortest-path length).
  - Copy B (Disconnected Twin, 129 walls): block an eligible open corridor cell
    ON the unique shortest path (BFS verified disconnected).
Both copies have identical endpoints and EXACTLY 129 walls (wall-count AUROC = 0.500).
Default `--sampling uniform` removes the first-in-row-major-order rule from v1;
pass `--sampling row_major` to reproduce the exact original PR #270 numbers.
Evaluates the frozen PRE-NANO-004 checkpoints (2.50M Looped & 21.28M Flat) with ZERO retraining.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import deque

import mlx.core as mx
import numpy as np

from maze_data import GOAL, OPEN, START, WALL, compute_auroc, generate_split, verify_predictions_exact
from nano_recursion import NanoConfig, NanoRecursionModel


def bfs_path(grid: np.ndarray) -> list[tuple[int, int]] | None:
    """Return shortest path from START to GOAL on 15x15 token grid, or None if disconnected."""
    H, W = grid.shape
    starts = np.argwhere(grid == START)
    goals = np.argwhere(grid == GOAL)
    if len(starts) != 1 or len(goals) != 1:
        return None
    sr, sc = int(starts[0, 0]), int(starts[0, 1])
    gr, gc = int(goals[0, 0]), int(goals[0, 1])
    q = deque([(sr, sc)])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {(sr, sc): None}
    while q:
        r, c = q.popleft()
        if (r, c) == (gr, gc):
            path = []
            cur: tuple[int, int] | None = (gr, gc)
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] != WALL and (nr, nc) not in parent:
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))
    return None


def is_corridor_cell(r: int, c: int) -> bool:
    """In 15x15 spanning-tree mazes, rooms are (odd, odd); connecting corridors have exactly one odd coord."""
    return (r % 2) != (c % 2)


def build_matched_pairs(n: int, lo: int, hi: int, seed: int, sampling: str = "uniform") -> dict[str, np.ndarray]:
    if sampling not in ("uniform", "row_major"):
        raise ValueError(f"Unknown sampling mode: {sampling!r}")
    sp = generate_split(n, lo, hi, seed)
    toks = sp["tokens"]
    targs = sp["targets"]
    rng = np.random.default_rng(seed + 77777)
    conn_list, disc_list, targ_list = [], [], []

    for i in range(n):
        g = toks[i].reshape(15, 15)
        tgt = targs[i].reshape(15, 15)
        path = bfs_path(g)
        assert path is not None, f"Base maze {i} disconnected"
        path_set = set(path)

        on_cell = None
        off_cell = None
        on_cands: list[tuple[int, int]] = []
        off_cands: list[tuple[int, int]] = []
        for r in range(15):
            for c in range(15):
                if g[r, c] != OPEN or not is_corridor_cell(r, c):
                    continue
                if (r, c) in path_set:
                    if sampling == "row_major" and on_cell is not None:
                        continue
                    cand = g.copy()
                    cand[r, c] = WALL
                    if bfs_path(cand) is None:
                        if sampling == "row_major":
                            on_cell = (r, c)
                        else:
                            on_cands.append((r, c))
                else:
                    if sampling == "row_major" and off_cell is not None:
                        continue
                    cand = g.copy()
                    cand[r, c] = WALL
                    p2 = bfs_path(cand)
                    if p2 is not None and len(p2) == len(path):
                        if sampling == "row_major":
                            off_cell = (r, c)
                        else:
                            off_cands.append((r, c))
                if sampling == "row_major" and on_cell is not None and off_cell is not None:
                    break
            if sampling == "row_major" and on_cell is not None and off_cell is not None:
                break

        if sampling == "uniform":
            assert on_cands and off_cands, f"Missing eligible corridor pair for maze {i}"
            on_cell = on_cands[int(rng.integers(0, len(on_cands)))]
            off_cell = off_cands[int(rng.integers(0, len(off_cands)))]
        else:
            assert on_cell is not None and off_cell is not None, f"Missing corridor pair for maze {i}"

        g_conn = g.copy()
        g_conn[off_cell[0], off_cell[1]] = WALL
        g_disc = g.copy()
        g_disc[on_cell[0], on_cell[1]] = WALL

        assert int((g_conn == WALL).sum()) == 129
        assert int((g_disc == WALL).sum()) == 129
        conn_list.append(g_conn.reshape(-1))
        disc_list.append(g_disc.reshape(-1))
        targ_list.append(tgt.reshape(-1))

    return {
        "connected": np.asarray(conn_list, dtype=np.int32),
        "disconnected": np.asarray(disc_list, dtype=np.int32),
        "targets": np.asarray(targ_list, dtype=np.int32),
    }


def score_model_on_tokens(model: NanoRecursionModel, tokens: np.ndarray, arch: str, k_eval: int = 48, bs: int = 64) -> dict[str, np.ndarray]:
    late_dp_list, ent_list, empty_list, probs_list = [], [], [], []
    for s in range(0, len(tokens), bs):
        xb = mx.array(tokens[s : s + bs])
        n_loops = 1 if arch == "flat" else k_eval
        _, traj = model(xb, n_loops=n_loops, return_trajectory=True)
        p_last = mx.sigmoid(traj[-1])
        p_prev4 = mx.sigmoid(traj[-5]) if len(traj) >= 5 else p_last
        dp = mx.max(mx.abs(p_last - p_prev4), axis=-1)
        eps = 1e-6
        pc = mx.clip(p_last, eps, 1.0 - eps)
        ent_mx = -mx.mean(pc * mx.log(pc) + (1.0 - pc) * mx.log(1.0 - pc), axis=-1)
        open_only = (xb == OPEN).astype(mx.float32)
        p_sorted = mx.sort(p_last * open_only, axis=-1)
        empty_mx = 1.0 - mx.mean(p_sorted[:, -5:], axis=-1)
        mx.eval(dp, ent_mx, empty_mx, p_last)
        late_dp_list.append(np.asarray(dp, dtype=np.float32))
        ent_list.append(np.asarray(ent_mx, dtype=np.float32))
        empty_list.append(np.asarray(empty_mx, dtype=np.float32))
        probs_list.append(np.asarray(p_last, dtype=np.float32))

    return {
        "late_dp": np.concatenate(late_dp_list),
        "entropy": np.concatenate(ent_list),
        "empty_wf": np.concatenate(empty_list),
        "probs": np.concatenate(probs_list),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampling", choices=("uniform", "row_major"), default="uniform")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="Base seeds (defaults to [3001..3005] for uniform, [2001] for row_major)")
    ap.add_argument("--out", default=None, help="Output JSON path (defaults to runs/pre_nano_004_matched_twin_control[_uniform].json)")
    args = ap.parse_args()

    flat_cfg = NanoConfig(arch="flat", d_model=384, n_heads=8, n_layers=12, window_radius=1)
    loop_cfg = NanoConfig(arch="looped", d_model=256, n_heads=8, n_prelude=1, n_core=1, n_coda=1, window_radius=1)
    flat_model = NanoRecursionModel(flat_cfg)
    loop_model = NanoRecursionModel(loop_cfg)
    flat_model.load_weights("runs/pre_nano_004_flat.safetensors")
    loop_model.load_weights("runs/pre_nano_004_looped.safetensors")

    base_seeds = args.seeds if args.seeds else ([2001] if args.sampling == "row_major" else [3001, 3002, 3003, 3004, 3005])
    out = {"control": "matched_129_wall_twin_pairs", "sampling": args.sampling, "seeds": base_seeds, "k_eval": 48, "splits": {}}

    for name, lo, hi, offset in [("id", 6, 16, 0), ("ood_med", 18, 28, 1000 if args.sampling == "uniform" else 1), ("ood_hard", 30, 50, 2000 if args.sampling == "uniform" else 2)]:
        n_total = 500 * len(base_seeds)
        all_conn, all_disc, all_targ = [], [], []
        for sd in base_seeds:
            p = build_matched_pairs(500, lo, hi, sd + offset, sampling=args.sampling)
            all_conn.append(p["connected"])
            all_disc.append(p["disconnected"])
            all_targ.append(p["targets"])
        pairs = {
            "connected": np.concatenate(all_conn, axis=0),
            "disconnected": np.concatenate(all_disc, axis=0),
            "targets": np.concatenate(all_targ, axis=0),
        }
        labels = np.repeat([0, 1], n_total)
        both_toks = np.vstack([pairs["connected"], pairs["disconnected"]])
        walls = (both_toks == WALL).sum(axis=1)
        wall_auroc = float(compute_auroc(walls, labels))

        split_res = {
            "n_pairs": n_total,
            "connected_walls_unique": np.unique(walls[:n_total]).tolist(),
            "disconnected_walls_unique": np.unique(walls[n_total:]).tolist(),
            "wall_count_auroc": round(wall_auroc, 4),
        }

        for mname, model, arch in [("looped_2.5M", loop_model, "looped"), ("flat_21.3M", flat_model, "flat")]:
            sc_c = score_model_on_tokens(model, pairs["connected"], arch=arch, k_eval=48)
            sc_d = score_model_on_tokens(model, pairs["disconnected"], arch=arch, k_eval=48)
            conn_acc = verify_predictions_exact(pairs["connected"], pairs["targets"], sc_c["probs"])["exact_maze_acc"]

            def z(a, b):
                cat = np.concatenate([a, b])
                mu, sd = cat.mean(), cat.std() + 1e-8
                return (a - mu) / sd, (b - mu) / sd

            ec, ed = z(sc_c["entropy"], sc_d["entropy"])
            wc, wd = z(sc_c["empty_wf"], sc_d["empty_wf"])
            prim_c = wc + 0.5 * ec
            prim_d = wd + 0.5 * ed

            metrics = {}
            for sname, vc, vd in [
                ("primary", prim_c, prim_d),
                ("entropy", sc_c["entropy"], sc_d["entropy"]),
                ("empty_wf", sc_c["empty_wf"], sc_d["empty_wf"]),
                ("late_dp", sc_c["late_dp"], sc_d["late_dp"]),
            ]:
                auroc = float(compute_auroc(np.concatenate([vc, vd]), labels))
                gt = int((vd > vc).sum())
                eq = int((vd == vc).sum())
                lt = int((vd < vc).sum())
                win_rate = (gt + 0.5 * eq) / float(n_total)
                metrics[sname] = {
                    "auroc": round(auroc, 4),
                    "pair_win_rate": round(win_rate, 4),
                    "disc_higher": gt,
                    "tied": eq,
                    "conn_higher": lt,
                }

            split_res[mname] = {
                "connected_twin_129w_exact_acc": round(conn_acc, 4),
                "signals": metrics,
            }

        out["splits"][name] = split_res
        print(f"\n=== Split: {name} (L={lo}..{hi}, sampling={args.sampling}, n={n_total}, wall_auroc={wall_auroc:.3f}) ===")
        for mname in ("looped_2.5M", "flat_21.3M"):
            mr = split_res[mname]
            p = mr["signals"]["primary"]
            e = mr["signals"]["entropy"]
            w = mr["signals"]["empty_wf"]
            d = mr["signals"]["late_dp"]
            print(
                f"  {mname:11s} | 129w_conn_acc={mr['connected_twin_129w_exact_acc']*100:5.1f}% "
                f"| primary AUROC={p['auroc']:.4f} (pair win {p['pair_win_rate']*100:5.1f}%, {p['disc_higher']}/{n_total}) "
                f"| ent={e['auroc']:.4f} | empty={w['auroc']:.4f} | late_dp={d['auroc']:.4f}"
            )

    default_out = "runs/pre_nano_004_matched_twin_control.json" if args.sampling == "row_major" else "runs/pre_nano_004_matched_twin_control_uniform.json"
    path = pathlib.Path(args.out or default_out)
    path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
