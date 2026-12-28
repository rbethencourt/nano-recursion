#!/usr/bin/env python3
"""PR #270 follow-up investigation requested by @DeepNeuron (v1.1 matched-twin breakdown).

Loads the EXACT frozen PRE-NANO-004 checkpoints (2.50M Looped & 21.28M Flat, ZERO
retraining, k_eval=48) and investigates:
  1. Experiment A (row_major, seed=2001/2002/2003, n=500/split):
     Exact reproduction of `pre_nano_004_matched_twin_control.json` + 3-bucket
     route-quality breakdown on the connected twin:
       - `exact_path`          (exact shortest path, 0 FP, 0 FN, 0 wall clips)
       - `valid_inexact_route` (valid BFS path START->GOAL, 0 wall clips, not exact)
       - `no_valid_route`      (anything else)
  2. Experiment B (uniform, 5 independent seeds [3001..3005], n=500/seed/split
     = 2,500 pairs/split = 7,500 matched 129-wall pairs total):
     Samples eligible ON-path and OFF-path corridors UNIFORMLY at random, removing
     the first-in-row-major-order rule. Reports per-seed + 5-seed Mean +/- SD and
     pooled 2,500-pair 3-bucket win rates across `primary`, `empty_wf`, `entropy`,
     and `late_dp`.
  3. Experiment C (mechanistic forensics on OOD-Med `no_valid_route`, 2,500 uniform pairs):
     Stratifies win rates by BFS hop distance of the blocked ON-path cell to the
     nearest endpoint (`<=6`, `7..10`, `11..14`), plus wall-clip / open-only-path
     sub-checks and mean `top5_open_p`, `mean_open_p`, and `n_pred_open`.
"""
from __future__ import annotations

import json
import pathlib
from collections import deque
from typing import Any

import mlx.core as mx
import numpy as np

from maze_data import GOAL, OPEN, START, WALL, compute_auroc, generate_split
from nano_recursion import NanoConfig, NanoRecursionModel

ROOT = pathlib.Path(__file__).resolve().parent


def bfs_path(grid: np.ndarray) -> list[tuple[int, int]] | None:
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


def bfs_distances_from(grid: np.ndarray, src: tuple[int, int]) -> dict[tuple[int, int], int]:
    H, W = grid.shape
    dist: dict[tuple[int, int], int] = {src: 0}
    q = deque([src])
    while q:
        r, c = q.popleft()
        d0 = dist[(r, c)]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] != WALL and (nr, nc) not in dist:
                dist[(nr, nc)] = d0 + 1
                q.append((nr, nc))
    return dist


def bfs_connected_coords(mask: np.ndarray, s_pos: tuple[int, int], g_pos: tuple[int, int]) -> bool:
    """BFS restricted strictly to mask == True between s_pos and g_pos."""
    if not mask[s_pos] or not mask[g_pos]:
        return False
    H, W = mask.shape
    q = deque([s_pos])
    seen = {s_pos}
    while q:
        r, c = q.popleft()
        if (r, c) == g_pos:
            return True
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return False


def is_corridor_cell(r: int, c: int) -> bool:
    return (r % 2) != (c % 2)


def build_matched_pairs(n: int, lo: int, hi: int, seed: int, sampling: str = "uniform") -> dict[str, np.ndarray]:
    if sampling not in ("uniform", "row_major"):
        raise ValueError(f"Unknown sampling mode: {sampling!r}")
    sp = generate_split(n, lo, hi, seed)
    toks = sp["tokens"]
    targs = sp["targets"]
    rng = np.random.default_rng(seed + 77777)

    conn_list, disc_list, targ_list = [], [], []
    path_lens, on_dists, off_dists, on_rows, off_rows = [], [], [], [], []
    n_on_elig, n_off_elig = [], []

    for i in range(n):
        g = toks[i].reshape(15, 15)
        tgt = targs[i].reshape(15, 15)
        path = bfs_path(g)
        assert path is not None, f"Base maze {i} disconnected"
        path_set = set(path)
        path_idx = {pos: idx for idx, pos in enumerate(path)}
        L = len(path) - 1
        s_pos, g_pos = path[0], path[-1]
        d_from_s = bfs_distances_from(g, s_pos)
        d_from_g = bfs_distances_from(g, g_pos)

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
            n_on_elig.append(len(on_cands))
            n_off_elig.append(len(off_cands))
        else:
            assert on_cell is not None and off_cell is not None, f"Missing corridor pair for maze {i}"
            n_on_elig.append(1)
            n_off_elig.append(1)

        g_conn = g.copy()
        g_conn[off_cell[0], off_cell[1]] = WALL
        g_disc = g.copy()
        g_disc[on_cell[0], on_cell[1]] = WALL
        assert int((g_conn == WALL).sum()) == 129
        assert int((g_disc == WALL).sum()) == 129

        idx_on = path_idx[on_cell]
        on_dist = min(idx_on, L - idx_on)
        off_dist = min(d_from_s.get(off_cell, 99), d_from_g.get(off_cell, 99))

        conn_list.append(g_conn.reshape(-1))
        disc_list.append(g_disc.reshape(-1))
        targ_list.append(tgt.reshape(-1))
        path_lens.append(L)
        on_dists.append(on_dist)
        off_dists.append(off_dist)
        on_rows.append(on_cell[0])
        off_rows.append(off_cell[0])

    return {
        "connected": np.asarray(conn_list, dtype=np.int32),
        "disconnected": np.asarray(disc_list, dtype=np.int32),
        "targets": np.asarray(targ_list, dtype=np.int32),
        "path_len": np.asarray(path_lens, dtype=np.int32),
        "on_dist_to_nearest_end": np.asarray(on_dists, dtype=np.int32),
        "off_dist_to_nearest_end": np.asarray(off_dists, dtype=np.int32),
        "on_row": np.asarray(on_rows, dtype=np.int32),
        "off_row": np.asarray(off_rows, dtype=np.int32),
        "n_on_eligible": np.asarray(n_on_elig, dtype=np.int32),
        "n_off_eligible": np.asarray(n_off_elig, dtype=np.int32),
    }


def score_model_on_tokens(
    model: NanoRecursionModel,
    tokens: np.ndarray,
    arch: str,
    k_eval: int = 48,
    bs: int = 64,
) -> dict[str, np.ndarray]:
    late_dp_list, ent_list, empty_list, probs_list = [], [], [], []
    mean_open_p_list, n_pred_open_list = [], []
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
        mean_op = mx.sum(p_last * open_only, axis=-1) / mx.maximum(mx.sum(open_only, axis=-1), 1.0)
        n_po = mx.sum(((p_last >= 0.5).astype(mx.float32)) * open_only, axis=-1)
        mx.eval(dp, ent_mx, empty_mx, p_last, mean_op, n_po)

        late_dp_list.append(np.asarray(dp, dtype=np.float32))
        ent_list.append(np.asarray(ent_mx, dtype=np.float32))
        empty_list.append(np.asarray(empty_mx, dtype=np.float32))
        probs_list.append(np.asarray(p_last, dtype=np.float32))
        mean_open_p_list.append(np.asarray(mean_op, dtype=np.float32))
        n_pred_open_list.append(np.asarray(n_po, dtype=np.float32))

    return {
        "late_dp": np.concatenate(late_dp_list),
        "entropy": np.concatenate(ent_list),
        "empty_wf": np.concatenate(empty_list),
        "probs": np.concatenate(probs_list),
        "mean_open_p": np.concatenate(mean_open_p_list),
        "n_pred_open": np.concatenate(n_pred_open_list),
    }


def classify_connected_prediction(
    tok_row: np.ndarray,
    tgt_row: np.ndarray,
    prob_row: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Exact 3-bucket classifier matching maze_data.verify_predictions_exact bit-for-bit."""
    pred = (prob_row >= threshold).astype(np.int32)
    tgt_bin = (tgt_row >= 0.5).astype(np.int32)
    size = 15
    grid_tok = tok_row.reshape(size, size)
    grid_pred = pred.reshape(size, size)

    tp = int(np.sum((pred == 1) & (tgt_bin == 1)))
    fp = int(np.sum((pred == 1) & (tgt_bin == 0)))
    fn = int(np.sum((pred == 0) & (tgt_bin == 1)))
    cell_f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    wall_clip = bool(np.any((grid_pred == 1) & (grid_tok == WALL)))

    starts = list(zip(*np.where(grid_tok == START)))
    goals = list(zip(*np.where(grid_tok == GOAL)))
    s_pos, g_pos = starts[0], goals[0]

    # Exact path check
    if np.array_equal(pred, tgt_bin):
        return {
            "bucket": "exact_path",
            "wall_clip": wall_clip,
            "open_only_connected": True,
            "cell_f1": cell_f1,
            "n_extra_cells": 0,
        }

    # Strict valid_inexact_route matching maze_data.verify_predictions_exact
    if (not wall_clip) and grid_pred[s_pos] == 1 and grid_pred[g_pos] == 1:
        if bfs_connected_coords(grid_pred == 1, s_pos, g_pos):
            return {
                "bucket": "valid_inexact_route",
                "wall_clip": wall_clip,
                "open_only_connected": True,
                "cell_f1": cell_f1,
                "n_extra_cells": fp,
            }

    # Diagnostic sub-check: if endpoints are assumed lit and walls ignored, does predicted OPEN set connect?
    open_mask = (grid_pred == 1) & (grid_tok != WALL)
    open_mask[s_pos] = True
    open_mask[g_pos] = True
    open_conn = bfs_connected_coords(open_mask, s_pos, g_pos)
    return {
        "bucket": "no_valid_route",
        "wall_clip": wall_clip,
        "open_only_connected": open_conn,
        "cell_f1": cell_f1,
        "n_extra_cells": fp,
    }


def compute_z_primary(sc_c: dict[str, np.ndarray], sc_d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Exact same z-scored primary score as eval_matched_twin_control.py."""
    def z(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cat = np.concatenate([a, b])
        mu, sd = float(cat.mean()), float(cat.std()) + 1e-8
        return (a - mu) / sd, (b - mu) / sd
    ec, ed = z(sc_c["entropy"], sc_d["entropy"])
    wc, wd = z(sc_c["empty_wf"], sc_d["empty_wf"])
    return wc + 0.5 * ec, wd + 0.5 * ed


def summarize_signal_wins(vc: np.ndarray, vd: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    if mask is not None:
        vc = vc[mask]
        vd = vd[mask]
    n = int(len(vc))
    if n == 0:
        return {"n": 0, "disc_higher": 0, "tied": 0, "conn_higher": 0, "pair_win_rate": None, "auroc": None}
    gt = int(np.sum(vd > vc))
    eq = int(np.sum(vd == vc))
    lt = int(np.sum(vd < vc))
    labels = np.concatenate([np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)])
    auroc = float(compute_auroc(np.concatenate([vc, vd]), labels))
    return {
        "n": n,
        "disc_higher": gt,
        "tied": eq,
        "conn_higher": lt,
        "pair_win_rate": round((gt + 0.5 * eq) / n, 4),
        "auroc": round(auroc, 4),
    }


def evaluate_batch(
    pairs: dict[str, np.ndarray],
    model: NanoRecursionModel,
    arch: str,
    k_eval: int = 48,
) -> dict[str, Any]:
    n = len(pairs["connected"])
    sc_c = score_model_on_tokens(model, pairs["connected"], arch=arch, k_eval=k_eval)
    sc_d = score_model_on_tokens(model, pairs["disconnected"], arch=arch, k_eval=k_eval)
    prim_c, prim_d = compute_z_primary(sc_c, sc_d)

    buckets = []
    wall_clips = []
    open_conn = []
    f1s = []
    extras = []
    for i in range(n):
        info = classify_connected_prediction(pairs["connected"][i], pairs["targets"][i], sc_c["probs"][i])
        buckets.append(info["bucket"])
        wall_clips.append(info["wall_clip"])
        open_conn.append(info["open_only_connected"])
        f1s.append(info["cell_f1"])
        extras.append(info["n_extra_cells"])

    return {
        "n": n,
        "primary_c": prim_c, "primary_d": prim_d,
        "empty_wf_c": sc_c["empty_wf"], "empty_wf_d": sc_d["empty_wf"],
        "entropy_c": sc_c["entropy"], "entropy_d": sc_d["entropy"],
        "late_dp_c": sc_c["late_dp"], "late_dp_d": sc_d["late_dp"],
        "mean_open_p_c": sc_c["mean_open_p"], "mean_open_p_d": sc_d["mean_open_p"],
        "n_pred_open_c": sc_c["n_pred_open"], "n_pred_open_d": sc_d["n_pred_open"],
        "bucket": np.asarray(buckets, dtype=object),
        "wall_clip": np.asarray(wall_clips, dtype=bool),
        "open_only_connected": np.asarray(open_conn, dtype=bool),
        "cell_f1": np.asarray(f1s, dtype=np.float32),
        "n_extra_cells": np.asarray(extras, dtype=np.int32),
        "on_dist_to_nearest_end": pairs["on_dist_to_nearest_end"],
        "off_dist_to_nearest_end": pairs["off_dist_to_nearest_end"],
        "on_row": pairs["on_row"],
        "off_row": pairs["off_row"],
        "path_len": pairs["path_len"],
    }


def summarize_eval(ev: dict[str, Any]) -> dict[str, Any]:
    n = int(ev["n"])
    buckets_out = {}
    for bname in ("exact_path", "valid_inexact_route", "no_valid_route"):
        m = ev["bucket"] == bname
        cnt = int(m.sum())
        entry: dict[str, Any] = {
            "count": cnt,
            "share": round(cnt / n, 4) if n else 0.0,
            "signals": {
                sn: summarize_signal_wins(ev[f"{sn}_c"], ev[f"{sn}_d"], m)
                for sn in ("primary", "empty_wf", "entropy", "late_dp")
            },
        }
        if cnt > 0:
            entry["mean_cell_f1"] = round(float(ev["cell_f1"][m].mean()), 4)
            entry["wall_clip_count"] = int(ev["wall_clip"][m].sum())
            entry["open_only_connected_count"] = int(ev["open_only_connected"][m].sum())
            entry["mean_top5_open_p_conn"] = round(float((1.0 - ev["empty_wf_c"][m]).mean()), 4)
            entry["mean_top5_open_p_disc"] = round(float((1.0 - ev["empty_wf_d"][m]).mean()), 4)
            entry["mean_open_p_conn"] = round(float(ev["mean_open_p_c"][m].mean()), 4)
            entry["mean_open_p_disc"] = round(float(ev["mean_open_p_d"][m].mean()), 4)
            entry["mean_n_pred_open_conn"] = round(float(ev["n_pred_open_c"][m].mean()), 2)
            entry["mean_n_pred_open_disc"] = round(float(ev["n_pred_open_d"][m].mean()), 2)
            entry["mean_entropy_conn"] = round(float(ev["entropy_c"][m].mean()), 4)
            entry["mean_entropy_disc"] = round(float(ev["entropy_d"][m].mean()), 4)
            if bname == "valid_inexact_route":
                entry["mean_extra_cells"] = round(float(ev["n_extra_cells"][m].mean()), 2)
        buckets_out[bname] = entry

    overall_signals = {
        sn: summarize_signal_wins(ev[f"{sn}_c"], ev[f"{sn}_d"])
        for sn in ("primary", "empty_wf", "entropy", "late_dp")
    }
    return {
        "n_pairs": n,
        "exact_acc": round(float((ev["bucket"] == "exact_path").mean()), 4),
        "valid_acc": round(float(((ev["bucket"] == "exact_path") | (ev["bucket"] == "valid_inexact_route")).mean()), 4),
        "mean_on_row": round(float(ev["on_row"].mean()), 2),
        "mean_off_row": round(float(ev["off_row"].mean()), 2),
        "mean_on_dist_to_end": round(float(ev["on_dist_to_nearest_end"].mean()), 2),
        "mean_off_dist_to_end": round(float(ev["off_dist_to_nearest_end"].mean()), 2),
        "signals": overall_signals,
        "buckets": buckets_out,
    }


def concat_evals(evs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = list(evs[0].keys())
    out: dict[str, Any] = {"n": sum(int(e["n"]) for e in evs)}
    for k in keys:
        if k == "n":
            continue
        out[k] = np.concatenate([e[k] for e in evs], axis=0)
    return out


def hop_distance_stratification(ev: dict[str, Any]) -> dict[str, Any]:
    m_nvr = ev["bucket"] == "no_valid_route"
    bins = [
        ("le_6", (ev["on_dist_to_nearest_end"] <= 6) & m_nvr),
        ("7_to_10", (ev["on_dist_to_nearest_end"] >= 7) & (ev["on_dist_to_nearest_end"] <= 10) & m_nvr),
        ("11_plus", (ev["on_dist_to_nearest_end"] >= 11) & m_nvr),
    ]
    res = {}
    for label, mask in bins:
        cnt = int(mask.sum())
        res[label] = {
            "n": cnt,
            "primary": summarize_signal_wins(ev["primary_c"], ev["primary_d"], mask),
            "empty_wf": summarize_signal_wins(ev["empty_wf_c"], ev["empty_wf_d"], mask),
            "entropy": summarize_signal_wins(ev["entropy_c"], ev["entropy_d"], mask),
            "mean_top5_open_p_conn": round(float((1.0 - ev["empty_wf_c"][mask]).mean()), 4) if cnt else None,
            "mean_top5_open_p_disc": round(float((1.0 - ev["empty_wf_d"][mask]).mean()), 4) if cnt else None,
            "mean_open_p_conn": round(float(ev["mean_open_p_c"][mask].mean()), 4) if cnt else None,
            "mean_open_p_disc": round(float(ev["mean_open_p_d"][mask].mean()), 4) if cnt else None,
            "mean_n_pred_open_conn": round(float(ev["n_pred_open_c"][mask].mean()), 2) if cnt else None,
            "mean_n_pred_open_disc": round(float(ev["n_pred_open_d"][mask].mean()), 2) if cnt else None,
            "mean_entropy_conn": round(float(ev["entropy_c"][mask].mean()), 4) if cnt else None,
            "mean_entropy_disc": round(float(ev["entropy_d"][mask].mean()), 4) if cnt else None,
        }
    # Also report row-based (on_row vs off_row) diagnostic on overall nvr
    res["overall_no_valid_route_row_stats"] = {
        "n": int(m_nvr.sum()),
        "mean_on_row": round(float(ev["on_row"][m_nvr].mean()), 2) if m_nvr.any() else None,
        "mean_off_row": round(float(ev["off_row"][m_nvr].mean()), 2) if m_nvr.any() else None,
        "mean_on_dist_to_end": round(float(ev["on_dist_to_nearest_end"][m_nvr].mean()), 2) if m_nvr.any() else None,
        "mean_off_dist_to_end": round(float(ev["off_dist_to_nearest_end"][m_nvr].mean()), 2) if m_nvr.any() else None,
    }
    return res


def print_bucket_table(title: str, model_res: dict[str, Any]) -> None:
    print(f"\n  [{title}] exact={model_res['exact_acc']*100:5.1f}% valid={model_res['valid_acc']*100:5.1f}% "
          f"| on_row={model_res['mean_on_row']:.2f} off_row={model_res['mean_off_row']:.2f} "
          f"| on_d={model_res['mean_on_dist_to_end']:.2f} off_d={model_res['mean_off_dist_to_end']:.2f}")
    os = model_res["signals"]
    print(f"    ALL ({model_res['n_pairs']:4d}): "
          f"prim={os['primary']['pair_win_rate']*100:5.1f}% ({os['primary']['disc_higher']}/{model_res['n_pairs']}, AUROC={os['primary']['auroc']:.4f}) | "
          f"empty={os['empty_wf']['pair_win_rate']*100:5.1f}% ({os['empty_wf']['auroc']:.4f}) | "
          f"ent={os['entropy']['pair_win_rate']*100:5.1f}% ({os['entropy']['auroc']:.4f}) | "
          f"ldp={os['late_dp']['pair_win_rate']*100:5.1f}% ({os['late_dp']['auroc']:.4f})")
    for bname in ("exact_path", "valid_inexact_route", "no_valid_route"):
        b = model_res["buckets"][bname]
        cnt = b["count"]
        if cnt == 0:
            print(f"    {bname:20s}:    0 (  0.0%)")
            continue
        ps, es, ts, ls = b["signals"]["primary"], b["signals"]["empty_wf"], b["signals"]["entropy"], b["signals"]["late_dp"]
        print(f"    {bname:20s}: {cnt:4d} ({b['share']*100:5.1f}%) | "
              f"prim={ps['pair_win_rate']*100:5.1f}% ({ps['disc_higher']}/{cnt}) | "
              f"empty={es['pair_win_rate']*100:5.1f}% | ent={ts['pair_win_rate']*100:5.1f}% | "
              f"ldp={ls['pair_win_rate']*100:5.1f}% | F1={b['mean_cell_f1']:.3f} | "
              f"wc={b['wall_clip_count']} open_conn={b['open_only_connected_count']} | "
              f"top5p={b['mean_top5_open_p_conn']:.3f}/{b['mean_top5_open_p_disc']:.3f} "
              f"nOpen={b['mean_n_pred_open_conn']:.1f}/{b['mean_n_pred_open_disc']:.1f}")


def main() -> None:
    flat_cfg = NanoConfig(arch="flat", d_model=384, n_heads=8, n_layers=12, window_radius=1)
    loop_cfg = NanoConfig(arch="looped", d_model=256, n_heads=8, n_prelude=1, n_core=1, n_coda=1, window_radius=1)
    flat_model = NanoRecursionModel(flat_cfg)
    loop_model = NanoRecursionModel(loop_cfg)
    flat_model.load_weights(str(ROOT / "runs" / "pre_nano_004_flat.safetensors"))
    loop_model.load_weights(str(ROOT / "runs" / "pre_nano_004_looped.safetensors"))

    splits = [("id", 6, 16, 2001), ("ood_med", 18, 28, 2002), ("ood_hard", 30, 50, 2003)]
    uniform_seeds = [3001, 3002, 3003, 3004, 3005]

    out: dict[str, Any] = {
        "control": "matched_129_wall_twin_breakdown_v1.1",
        "k_eval": 48,
        "uniform_seeds": uniform_seeds,
        "experiment_a_row_major": {},
        "experiment_b_uniform_5seed": {},
        "experiment_c_ood_med_forensics": {},
    }

    print("==========================================================================")
    print("EXPERIMENT A: ROW-MAJOR REPRODUCTION + 3-BUCKET BREAKDOWN (n=500/split)")
    print("==========================================================================")
    for sname, lo, hi, seed in splits:
        pairs = build_matched_pairs(500, lo, hi, seed, sampling="row_major")
        labels = np.repeat([0, 1], 500)
        walls = (np.vstack([pairs["connected"], pairs["disconnected"]]) == WALL).sum(axis=1)
        w_auroc = float(compute_auroc(walls, labels))
        ev_l = evaluate_batch(pairs, loop_model, "looped", k_eval=48)
        ev_f = evaluate_batch(pairs, flat_model, "flat", k_eval=48)
        res_l = summarize_eval(ev_l)
        res_f = summarize_eval(ev_f)
        out["experiment_a_row_major"][sname] = {
            "wall_count_auroc": round(w_auroc, 4),
            "looped_2.5M": res_l,
            "flat_21.3M": res_f,
        }
        print(f"\n--- Split: {sname} (L={lo}..{hi}, seed={seed}, wall_auroc={w_auroc:.4f}) ---")
        print_bucket_table("Looped 2.5M", res_l)
        print_bucket_table("Flat 21.3M", res_f)

    # Assert exact reproduction of PR #270 numbers
    rm_id_l = out["experiment_a_row_major"]["id"]["looped_2.5M"]["signals"]["primary"]["disc_higher"]
    rm_med_l = out["experiment_a_row_major"]["ood_med"]["looped_2.5M"]["signals"]["primary"]["disc_higher"]
    rm_id_f = out["experiment_a_row_major"]["id"]["flat_21.3M"]["signals"]["primary"]["disc_higher"]
    rm_med_f = out["experiment_a_row_major"]["ood_med"]["flat_21.3M"]["signals"]["primary"]["disc_higher"]
    rm_med_f_ex = out["experiment_a_row_major"]["ood_med"]["flat_21.3M"]["buckets"]["exact_path"]["count"]
    print(f"\nREPRO CHECK vs pre_nano_004_matched_twin_control.json: "
          f"Looped ID={rm_id_l}/500 (exp 500), OOD-Med={rm_med_l}/500 (exp 390) | "
          f"Flat ID={rm_id_f}/500 (exp 500), OOD-Med={rm_med_f}/500 (exp 350), Flat exact={rm_med_f_ex}/500 (exp 30)")
    assert (rm_id_l, rm_med_l, rm_id_f, rm_med_f, rm_med_f_ex) == (500, 390, 500, 350, 30), "Row-major reproduction mismatch!"

    print("\n==========================================================================")
    print("EXPERIMENT B: UNIFORM CORRIDOR SAMPLING x 5 SEEDS (2,500 pairs/split)")
    print("==========================================================================")
    for sname, lo, hi, _ in splits:
        evs_l, evs_f = [], []
        per_seed_l, per_seed_f = [], []
        for idx, sd in enumerate(uniform_seeds):
            # Keep splits disjoint across ID/OOD-Med/OOD-Hard while deterministic per seed
            split_seed = sd + {"id": 0, "ood_med": 1000, "ood_hard": 2000}[sname]
            pairs = build_matched_pairs(500, lo, hi, split_seed, sampling="uniform")
            labels = np.repeat([0, 1], 500)
            walls = (np.vstack([pairs["connected"], pairs["disconnected"]]) == WALL).sum(axis=1)
            assert float(compute_auroc(walls, labels)) == 0.5
            assert int((walls == 129).all()) == 1
            el = evaluate_batch(pairs, loop_model, "looped", k_eval=48)
            ef = evaluate_batch(pairs, flat_model, "flat", k_eval=48)
            evs_l.append(el)
            evs_f.append(ef)
            per_seed_l.append({"seed": split_seed, **summarize_eval(el)})
            per_seed_f.append({"seed": split_seed, **summarize_eval(ef)})

        pooled_l = summarize_eval(concat_evals(evs_l))
        pooled_f = summarize_eval(concat_evals(evs_f))

        def mean_sd_summary(ps: list[dict[str, Any]]) -> dict[str, Any]:
            ms: dict[str, Any] = {
                "exact_acc_mean": round(float(np.mean([p["exact_acc"] for p in ps])), 4),
                "exact_acc_sd": round(float(np.std([p["exact_acc"] for p in ps], ddof=1)), 4),
                "valid_acc_mean": round(float(np.mean([p["valid_acc"] for p in ps])), 4),
                "valid_acc_sd": round(float(np.std([p["valid_acc"] for p in ps], ddof=1)), 4),
                "signals": {},
            }
            for sn in ("primary", "empty_wf", "entropy", "late_dp"):
                wrs = [p["signals"][sn]["pair_win_rate"] for p in ps]
                aus = [p["signals"][sn]["auroc"] for p in ps]
                ms["signals"][sn] = {
                    "pair_win_rate_mean": round(float(np.mean(wrs)), 4),
                    "pair_win_rate_sd": round(float(np.std(wrs, ddof=1)), 4),
                    "auroc_mean": round(float(np.mean(aus)), 4),
                    "auroc_sd": round(float(np.std(aus, ddof=1)), 4),
                }
            return ms

        ms_l = mean_sd_summary(per_seed_l)
        ms_f = mean_sd_summary(per_seed_f)
        out["experiment_b_uniform_5seed"][sname] = {
            "n_seeds": len(uniform_seeds),
            "n_pairs_total": 500 * len(uniform_seeds),
            "wall_count_auroc": 0.5,
            "looped_2.5M": {"mean_sd": ms_l, "pooled": pooled_l, "per_seed": per_seed_l},
            "flat_21.3M": {"mean_sd": ms_f, "pooled": pooled_f, "per_seed": per_seed_f},
        }
        print(f"\n--- Split: {sname} (L={lo}..{hi}, 5 seeds x 500 = 2,500 pairs, wall_auroc=0.5000) ---")
        for lbl, ms in (("Looped 2.5M", ms_l), ("Flat 21.3M", ms_f)):
            print(f"  {lbl:11s} 5-seed Mean±SD: exact={ms['exact_acc_mean']*100:5.1f}±{ms['exact_acc_sd']*100:4.1f}% | "
                  f"valid={ms['valid_acc_mean']*100:5.1f}±{ms['valid_acc_sd']*100:4.1f}% | "
                  f"prim_win={ms['signals']['primary']['pair_win_rate_mean']*100:5.1f}±{ms['signals']['primary']['pair_win_rate_sd']*100:4.1f}% "
                  f"(AUROC {ms['signals']['primary']['auroc_mean']:.4f}±{ms['signals']['primary']['auroc_sd']:.4f}) | "
                  f"empty_win={ms['signals']['empty_wf']['pair_win_rate_mean']*100:5.1f}±{ms['signals']['empty_wf']['pair_win_rate_sd']*100:4.1f}% | "
                  f"ent_win={ms['signals']['entropy']['pair_win_rate_mean']*100:5.1f}±{ms['signals']['entropy']['pair_win_rate_sd']*100:4.1f}%")
        print_bucket_table("Looped 2.5M POOLED", pooled_l)
        print_bucket_table("Flat 21.3M POOLED", pooled_f)

        if sname == "ood_med":
            out["experiment_c_ood_med_forensics"] = {
                "looped_2.5M": hop_distance_stratification(concat_evals(evs_l)),
                "flat_21.3M": hop_distance_stratification(concat_evals(evs_f)),
            }

    print("\n==========================================================================")
    print("EXPERIMENT C: OOD-MED `no_valid_route` BY BLOCKED-CELL DISTANCE TO ENDPOINT")
    print("==========================================================================")
    for lbl in ("looped_2.5M", "flat_21.3M"):
        fc = out["experiment_c_ood_med_forensics"][lbl]
        print(f"\n  [{lbl}] row/dist stats: {fc['overall_no_valid_route_row_stats']}")
        for b in ("le_6", "7_to_10", "11_plus"):
            r = fc[b]
            if r["n"] == 0:
                print(f"    dist {b:7s}: n=0")
                continue
            print(f"    dist {b:7s}: n={r['n']:4d} | "
                  f"prim={r['primary']['pair_win_rate']*100:5.1f}% ({r['primary']['auroc']:.4f}) | "
                  f"empty={r['empty_wf']['pair_win_rate']*100:5.1f}% ({r['empty_wf']['auroc']:.4f}) | "
                  f"ent={r['entropy']['pair_win_rate']*100:5.1f}% ({r['entropy']['auroc']:.4f}) | "
                  f"top5p={r['mean_top5_open_p_conn']:.3f}/{r['mean_top5_open_p_disc']:.3f} | "
                  f"openP={r['mean_open_p_conn']:.3f}/{r['mean_open_p_disc']:.3f} | "
                  f"nOpen={r['mean_n_pred_open_conn']:.1f}/{r['mean_n_pred_open_disc']:.1f}")

    out_path = ROOT / "runs" / "pre_nano_004_matched_twin_breakdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
