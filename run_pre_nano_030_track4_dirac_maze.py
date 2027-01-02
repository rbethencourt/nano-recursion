#!/usr/bin/env python3
"""PRE-NANO-030 Track 4: 3-Seed Sparse Dirac-Loop + InfiLoop + TAPS on 15x15 Mazes (ZERO Head Surgery!).

Directly tests whether co-evolving 0-cochains C^0 (225 cell potentials) <-> 1-cochains C^1
(420 2D grid edges, d_e=32) with InfiLoop content-gated streaming decay cures Paper 1's
3-seed OOD-Hard horizon-interference collapse (4.87% base 3-seed mean on L=30..50) WITHOUT
any post-hoc attention-head surgery!

Exact comparison parity with Paper 1 (PRE-NANO-004 / PRE-NANO-025):
  - Same 15x15 maze splits (runs/maze_splits_v1.npz), trained STRICTLY on solvable L<=16 only!
  - Same 3 seeds (42, 123, 777), same 1200 steps, batch_size=64, ~2.7M params.
  - Evaluates ZERO-SURGERY on ID(500), OOD-Med Held400 & All500 (L=18..28), OOD-Hard(500, L=30..50)
    under both Picard and TAPS inference, PLUS matched 129-wall twins (all splits)!
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from maze_data import OPEN, WALL, compute_auroc, verify_predictions_exact
from nano_recursion import (
    ModdedBlock,
    MuonAdamW,
    build_2d_rope_cache,
    build_local_window_mask,
    count_parameters,
    rms_norm,
)
from run_prereg import bce_with_logits, load_or_build_datasets

ROOT = pathlib.Path(__file__).resolve().parent


def build_grid_dirac_topology(G: int = 15) -> dict[str, np.ndarray]:
    """Build 2D 4-connected lattice incidence (225 nodes, 420 undirected edges, degree<=4)."""
    edges = []
    for r in range(G):
        for c in range(G):
            u = r * G + c
            if c + 1 < G:
                edges.append((u, u + 1))
            if r + 1 < G:
                edges.append((u, u + G))
    n_edges = len(edges)
    assert n_edges == 2 * G * (G - 1)  # 420 for G=15

    src_idx = np.array([u for u, _ in edges], dtype=np.int32)
    dst_idx = np.array([v for _, v in edges], dtype=np.int32)

    # Pad each node to 4 incident edges; use edge index n_edges (zero-padded slot) with sign=0, mask=0
    ne_idx = np.full((G * G, 4), n_edges, dtype=np.int32)
    ne_sgn = np.zeros((G * G, 4), dtype=np.float32)
    ne_msk = np.zeros((G * G, 4), dtype=np.float32)
    deg = np.zeros(G * G, dtype=np.int32)
    for e_i, (u, v) in enumerate(edges):
        ne_idx[u, deg[u]] = e_i
        ne_sgn[u, deg[u]] = 1.0
        ne_msk[u, deg[u]] = 1.0
        deg[u] += 1
        ne_idx[v, deg[v]] = e_i
        ne_sgn[v, deg[v]] = -1.0
        ne_msk[v, deg[v]] = 1.0
        deg[v] += 1

    return {
        "n_edges": np.array(n_edges, dtype=np.int32),
        "src_idx": src_idx,
        "dst_idx": dst_idx,
        "ne_idx": ne_idx,
        "ne_sgn": ne_sgn,
        "ne_msk": ne_msk,
    }


class SparseGridDiracCoupling(nn.Module):
    """O(|E|) Discrete Dirac Operator D = d_0 + d_0^T on the 15x15 lattice (C^0: 225 <-> C^1: 420)."""

    def __init__(self, d_model: int = 256, d_e: int = 32, topo: dict[str, np.ndarray] | None = None) -> None:
        super().__init__()
        assert topo is not None
        self.d_e = d_e
        self._src = mx.array(topo["src_idx"])
        self._dst = mx.array(topo["dst_idx"])
        self._ne_idx = mx.array(topo["ne_idx"])
        self._ne_sgn = mx.array(topo["ne_sgn"])[:, :, None]  # (225, 4, 1)
        self._ne_msk = mx.array(topo["ne_msk"])[:, :, None]  # (225, 4, 1)

        self.node_to_diff = nn.Linear(d_model, d_e, bias=False)
        self.node_to_sum = nn.Linear(d_model, d_e, bias=False)
        self.x0_to_edge = nn.Linear(d_model, d_e, bias=False)  # recalls static maze wall/corridor geometry on edges!
        self.edge_upd = nn.Linear(4 * d_e, d_e, bias=True)
        self.edge_gate = nn.Linear(4 * d_e, d_e, bias=True)
        self.edge_gate.bias = mx.full((d_e,), -0.3)

        self.edge_to_node = nn.Linear(2 * d_e, d_model, bias=False)
        self.edge_to_node.weight = mx.zeros_like(self.edge_to_node.weight)
        self.node_dirac_gate = nn.Linear(d_model, 1, bias=True)
        self.node_dirac_gate.bias = mx.array([0.0], dtype=mx.float32)

    def __call__(self, h: mx.array, e: mx.array, x0_norm: mx.array) -> tuple[mx.array, mx.array]:
        B = h.shape[0]
        hn = rms_norm(h)
        nd = self.node_to_diff(hn)
        ns = self.node_to_sum(hn)
        x0e = self.x0_to_edge(x0_norm)
        diff_e = nd[:, self._src, :] - nd[:, self._dst, :]
        sum_e = ns[:, self._src, :] + ns[:, self._dst, :]
        geom_e = x0e[:, self._src, :] + x0e[:, self._dst, :]

        e_in = mx.concatenate([e, diff_e, sum_e, geom_e], axis=-1)  # (B, 420, 4*d_e)
        e_cand = mx.tanh(self.edge_upd(e_in))
        g_e = mx.sigmoid(self.edge_gate(e_in))
        e_next = (1.0 - g_e) * e + g_e * e_cand

        # Pad 1 zero edge at index 420 for boundary cells with degree < 4
        zero_pad = mx.zeros((B, 1, self.d_e), dtype=e_next.dtype)
        e_pad = mx.concatenate([e_next, zero_pad], axis=1)  # (B, 421, d_e)
        e_inc = e_pad[:, self._ne_idx, :]                   # (B, 225, 4, d_e)
        div_u = mx.sum(e_inc * self._ne_sgn[None, :, :, :], axis=2) * 0.5
        load_u = mx.sum(e_inc * self._ne_msk[None, :, :, :], axis=2) * 0.5
        msg_u = self.edge_to_node(mx.concatenate([div_u, load_u], axis=-1))
        g_n = mx.sigmoid(self.node_dirac_gate(hn))
        return h + g_n * msg_u, e_next


class DiracLoopMaze(nn.Module):
    """~2.70M Sparse Dirac-Loop + InfiLoop Streaming Decay for 15x15 Mazes (1-hop window_radius=1)."""

    def __init__(self, topo: dict[str, np.ndarray], d_model: int = 256, n_heads: int = 8, d_e: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_e = d_e
        self.n_edges = int(topo["n_edges"])

        self.tok_emb = nn.Embedding(4, d_model)
        self.prelude = [ModdedBlock(d_model, n_heads, grid_size=15, mlp_mult=4)]
        self.dirac = SparseGridDiracCoupling(d_model=d_model, d_e=d_e, topo=topo)
        self.core = [ModdedBlock(d_model, n_heads, grid_size=15, mlp_mult=4)]
        self.recall_proj = nn.Linear(d_model * 2, d_model, bias=False)
        # InfiLoop content-gated streaming decay on C^0 node potentials (prevents horizon interference!)
        self.infiloop_gate = nn.Linear(d_model * 2, d_model, bias=True)
        self.infiloop_gate.bias = mx.full((d_model,), 1.0)

        self.coda = [ModdedBlock(d_model, n_heads, grid_size=15, mlp_mult=4)]
        self.head = nn.Linear(d_model, 1, bias=True)

        self._cos, self._sin = build_2d_rope_cache(15, d_model // n_heads)
        self._mask = build_local_window_mask(15, radius=1)

    def _encode_prelude(self, tokens: mx.array) -> mx.array:
        x = self.tok_emb(tokens)
        for blk in self.prelude:
            x = blk(x, self._cos, self._sin, self._mask)
        return rms_norm(x)

    def _readout(self, h: mx.array) -> mx.array:
        y = h
        for blk in self.coda:
            y = blk(y, self._cos, self._sin, self._mask)
        return self.head(rms_norm(y)).squeeze(-1)

    def _step(self, h: mx.array, e: mx.array, x0_norm: mx.array) -> tuple[mx.array, mx.array]:
        h_norm = rms_norm(h)
        u = h_norm + self.recall_proj(mx.concatenate([h_norm, x0_norm], axis=-1))
        u, e_next = self.dirac(u, e, x0_norm)
        for blk in self.core:
            u = blk(u, self._cos, self._sin, self._mask)
        h_cand = rms_norm(u)
        g_h = mx.sigmoid(self.infiloop_gate(mx.concatenate([h_norm, h_cand], axis=-1)))
        h_next = rms_norm((1.0 - g_h) * h_norm + g_h * h_cand)
        return h_next, e_next

    def __call__(
        self,
        tokens: mx.array,
        n_loops: int = 16,
        warmup_loops: int = 0,
        return_trajectory: bool = False,
        return_fp_diff: bool = False,
    ):
        B = tokens.shape[0]
        x0_norm = self._encode_prelude(tokens)
        h = x0_norm
        e = mx.zeros((B, self.n_edges, self.d_e), dtype=mx.float32)

        if warmup_loops > 0:
            for _ in range(warmup_loops):
                h, e = self._step(h, e, x0_norm)
            h = mx.stop_gradient(h)
            e = mx.stop_gradient(e)

        traj = []
        prev_h, prev_e = h, e
        for _ in range(n_loops):
            prev_h, prev_e = h, e
            h, e = self._step(h, e, x0_norm)
            if return_trajectory:
                traj.append(self._readout(h))

        logits = traj[-1] if return_trajectory else self._readout(h)
        if return_trajectory and return_fp_diff:
            fp = mx.mean((h - prev_h) ** 2) + 0.25 * mx.mean((e - prev_e) ** 2)
            return logits, traj, fp
        if return_trajectory:
            return logits, traj
        return logits


def eval_dirac_maze(
    model: DiracLoopMaze, toks: np.ndarray, tgts: np.ndarray, ks: tuple[int, ...], use_taps: bool = False
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    N = len(toks)
    bs = 125
    k_max = max(ks)
    exact_by_k = {k: 0 for k in ks}
    final_probs = []
    final_enorm = []

    for s in range(0, N, bs):
        tb = mx.array(toks[s : s + bs])
        tg = tgts[s : s + bs]
        B = tb.shape[0]
        x0_norm = model._encode_prelude(tb)
        h = x0_norm
        e = mx.zeros((B, model.n_edges, model.d_e), dtype=mx.float32)
        mx.eval(x0_norm)

        prev_dh: np.ndarray | None = None
        for step in range(1, k_max + 1):
            h_fx, e_fx = model._step(h, e, x0_norm)
            if use_taps:
                mx.eval(h, h_fx, e, e_fx)
                h_np = np.asarray(h, dtype=np.float32).reshape(B, -1)
                f_np = np.asarray(h_fx, dtype=np.float32).reshape(B, -1)
                dh_np = f_np - h_np
                if prev_dh is not None:
                    cos_sim = np.sum(dh_np * prev_dh, axis=1) / (
                        np.linalg.norm(dh_np, axis=1) * np.linalg.norm(prev_dh, axis=1) + 1e-8
                    )
                    eta = np.clip(1.0 + 0.30 * cos_sim, 0.55, 1.30)[:, None].astype(np.float32)
                    h = rms_norm(mx.array((h_np + eta * dh_np).reshape(B, 225, model.d_model)))
                    eta_e = np.clip(1.0 + 0.25 * cos_sim, 0.65, 1.25)[:, None, None].astype(np.float32)
                    e = mx.array(np.asarray(e, dtype=np.float32) + eta_e * (np.asarray(e_fx, dtype=np.float32) - np.asarray(e, dtype=np.float32)))
                else:
                    h, e = h_fx, e_fx
                prev_dh = dh_np
            else:
                h, e = h_fx, e_fx

            if step in exact_by_k:
                p = mx.sigmoid(model._readout(h))
                mx.eval(p, e)
                p_np = np.asarray(p, dtype=np.float32)
                exact_by_k[step] += int(np.all((p_np >= 0.5) == (tg >= 0.5), axis=1).sum())
                if step == k_max:
                    final_probs.append(p_np)
                    final_enorm.append(np.sqrt(np.mean(np.asarray(e, dtype=np.float32) ** 2, axis=(1, 2)) + 1e-12))

    return {str(k): round(exact_by_k[k] / N, 4) for k in ks}, np.concatenate(final_probs, axis=0), np.concatenate(final_enorm, axis=0)


def eval_dirac_twins_129w(model: DiracLoopMaze, toks: np.ndarray, tgts: np.ndarray, k: int = 128) -> dict:
    """Matched 129-wall twin PARALLAX evaluation (exact Paper 1 / DeepNeuron protocol!)."""
    coords = np.arange(225)
    is_corridor = ((coords // 15) % 2) != ((coords % 15) % 2)
    on_list, off_list = [], []
    for i in range(len(toks)):
        t = toks[i]
        y = tgts[i]
        path_cells = np.where((t == OPEN) & is_corridor & (y == 1))[0]
        off_cells = np.where((t == OPEN) & is_corridor & (y == 0))[0]
        if len(path_cells) == 0 or len(off_cells) == 0:
            continue
        t_on = t.copy()
        t_on[int(path_cells[0])] = WALL
        t_off = t.copy()
        t_off[int(off_cells[0])] = WALL
        on_list.append(t_on)
        off_list.append(t_off)
    imp_t = np.stack(on_list)
    sol_t = np.stack(off_list)
    assert np.all((imp_t == WALL).sum(axis=1) == 129) and np.all((sol_t == WALL).sum(axis=1) == 129)
    n = len(sol_t)

    def score_batch(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        empty_all, ent_all, en_all = [], [], []
        for s in range(0, len(arr), 125):
            xb = mx.array(arr[s : s + 125])
            B = xb.shape[0]
            x0_norm = model._encode_prelude(xb)
            h = x0_norm
            e = mx.zeros((B, model.n_edges, model.d_e), dtype=mx.float32)
            for _ in range(k):
                h, e = model._step(h, e, x0_norm)
            p = mx.sigmoid(model._readout(h))
            pc = mx.clip(p, 1e-6, 1.0 - 1e-6)
            ent = -mx.mean(pc * mx.log(pc) + (1.0 - pc) * mx.log(1.0 - pc), axis=-1)
            open_only = (xb == 1).astype(mx.float32)
            p_sorted = mx.sort(p * open_only, axis=-1)
            emp = 1.0 - mx.mean(p_sorted[:, -5:], axis=-1)
            en = mx.sqrt(mx.mean(e * e, axis=(1, 2)) + 1e-12)
            mx.eval(emp, ent, en)
            empty_all.append(np.asarray(emp, dtype=np.float32))
            ent_all.append(np.asarray(ent, dtype=np.float32))
            en_all.append(np.asarray(en, dtype=np.float32))
        emp_a = np.concatenate(empty_all)
        ent_a = np.concatenate(ent_all)
        en_a = np.concatenate(en_all)
        return emp_a + 0.5 * ent_a, en_a

    s_sol, e_sol = score_batch(sol_t)
    s_imp, e_imp = score_batch(imp_t)
    labels = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    au_prim = float(compute_auroc(np.concatenate([s_sol, s_imp]), labels))
    win_prim = float((s_imp > s_sol).mean() + 0.5 * (s_imp == s_sol).mean())
    # Also check native Dirac edge norm (note direction could be lower or higher flow -> report both)
    au_e = float(compute_auroc(np.concatenate([e_sol, e_imp]), labels))
    return {
        "n_pairs": n,
        "auroc": round(au_prim, 4),
        "pair_win": round(win_prim, 4),
        "dirac_e_norm_auroc": round(max(au_e, 1.0 - au_e), 4),
    }


def train_and_eval_seed(topo: dict[str, np.ndarray], splits: dict, steps: int, batch_size: int, seed: int) -> dict:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = DiracLoopMaze(topo=topo, d_model=256, n_heads=8, d_e=32)
    n_params = count_parameters(model)
    opt = MuonAdamW(muon_lr=0.02, adam_lr=1.5e-3, weight_decay=0.01)

    tokens_np = splits["train"]["tokens"]
    targets_np = splits["train"]["targets"]
    N = tokens_np.shape[0]
    warmup_steps = max(30, steps // 10)

    def loss_fn(m: DiracLoopMaze, x: mx.array, y: mx.array, wk: int) -> mx.array:
        _, traj, fp = m(x, n_loops=5, warmup_loops=wk, return_trajectory=True, return_fp_diff=True)
        task = 0.55 * bce_with_logits(traj[-1], y) + 0.30 * bce_with_logits(traj[-2], y) + 0.15 * bce_with_logits(traj[-3], y)
        return task + 0.05 * fp

    vg = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    print(f"\n================ [Track 4: Dirac-Loop Maze Seed {seed}] params={n_params:,} | steps={steps} ================", flush=True)
    final_loss = 0.0
    for step in range(1, steps + 1):
        idx = rng.integers(0, N, size=batch_size)
        xb = mx.array(tokens_np[idx])
        yb = mx.array(targets_np[idx])
        if step <= warmup_steps:
            lr_scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        wk = int(rng.integers(4, 19))
        loss, grads = vg(model, xb, yb, wk)
        opt.update(model, grads, lr_scale=lr_scale)
        mx.eval(loss, model.parameters())
        final_loss = float(loss.item())
        if step in (1, 300, 600, 900, steps):
            print(f"  [dirac-maze s={seed}] step {step:4d}/{steps} | loss={final_loss:.5f} | {time.perf_counter()-t0:.1f}s", flush=True)

    train_sec = round(time.perf_counter() - t0, 2)
    ckpt = ROOT / "runs" / f"pre_nano_030_dirac_maze_seed{seed}.safetensors"
    model.save_weights(str(ckpt))

    # ZERO-SURGERY evaluation on ID(500), OOD-Med(500 & Held400), OOD-Hard(500, L=30..50)!
    ks_med = (32, 64, 96, 128)
    ks_hard = (64, 96, 128, 192)
    id_pic, _, _ = eval_dirac_maze(model, splits["id"]["tokens"], splits["id"]["targets"], ks=(32, 64), use_taps=False)
    med_pic, _, _ = eval_dirac_maze(model, splits["ood_med"]["tokens"], splits["ood_med"]["targets"], ks=ks_med, use_taps=False)
    held_pic, _, _ = eval_dirac_maze(model, splits["ood_med"]["tokens"][100:], splits["ood_med"]["targets"][100:], ks=ks_med, use_taps=False)
    hard_pic, _, _ = eval_dirac_maze(model, splits["ood_hard"]["tokens"], splits["ood_hard"]["targets"], ks=ks_hard, use_taps=False)
    hard_taps, _, _ = eval_dirac_maze(model, splits["ood_hard"]["tokens"], splits["ood_hard"]["targets"], ks=ks_hard, use_taps=True)
    tw_med = eval_dirac_twins_129w(model, splits["ood_med"]["tokens"], splits["ood_med"]["targets"], k=128)
    tw_hard = eval_dirac_twins_129w(model, splits["ood_hard"]["tokens"], splits["ood_hard"]["targets"], k=128)

    print(
        f"  [SEED {seed} ZERO-SURGERY] ID(K64)={id_pic['64']*100:.1f}% | "
        f"OOD-Med(K128)={med_pic['128']*100:.1f}% (Held400={held_pic['128']*100:.1f}%) | "
        f"OOD-Hard Picard(K128/192)={hard_pic['128']*100:.1f}%/{hard_pic['192']*100:.1f}% | "
        f"TAPS(K128/192)={hard_taps['128']*100:.1f}%/{hard_taps['192']*100:.1f}% | "
        f"129w Twins Med={tw_med['auroc']:.4f} Hard={tw_hard['auroc']:.4f}",
        flush=True,
    )
    return {
        "seed": seed,
        "params": n_params,
        "steps": steps,
        "train_sec": train_sec,
        "final_loss": round(final_loss, 5),
        "ckpt": str(ckpt),
        "id_picard": id_pic,
        "ood_med_picard": med_pic,
        "ood_med_held400_picard": held_pic,
        "ood_hard_picard": hard_pic,
        "ood_hard_taps": hard_taps,
        "twins_129w_med": tw_med,
        "twins_129w_hard": tw_hard,
    }


def agg(vals: list[float]) -> dict:
    a = np.array(vals, dtype=np.float64)
    return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0, "values": [round(float(v), 4) for v in vals]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    args = ap.parse_args()

    t0 = time.perf_counter()
    topo = build_grid_dirac_topology(15)
    splits = load_or_build_datasets(ROOT / "runs" / "maze_splits_v1.npz")
    out_p = ROOT / "runs" / "pre_nano_030_track4_dirac_maze.json"

    per_seed = []
    for sd in args.seeds:
        per_seed.append(train_and_eval_seed(topo, splits, args.steps, args.batch_size, sd))
        out_p.write_text(
            json.dumps(
                {
                    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "prereg": "PRE-NANO-030-Track4",
                    "per_seed": {str(r["seed"]): r for r in per_seed},
                },
                indent=2,
            )
        )

    summary = {
        "id_k64": agg([r["id_picard"]["64"] for r in per_seed]),
        "ood_med_k128": agg([r["ood_med_picard"]["128"] for r in per_seed]),
        "ood_med_held400_k128": agg([r["ood_med_held400_picard"]["128"] for r in per_seed]),
        "ood_hard_picard_k128": agg([r["ood_hard_picard"]["128"] for r in per_seed]),
        "ood_hard_picard_k192": agg([r["ood_hard_picard"]["192"] for r in per_seed]),
        "ood_hard_taps_k128": agg([r["ood_hard_taps"]["128"] for r in per_seed]),
        "ood_hard_taps_k192": agg([r["ood_hard_taps"]["192"] for r in per_seed]),
        "twins_129w_med_auroc": agg([r["twins_129w_med"]["auroc"] for r in per_seed]),
        "twins_129w_hard_auroc": agg([r["twins_129w_hard"]["auroc"] for r in per_seed]),
    }
    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg": "PRE-NANO-030-Track4",
        "total_sec": round(time.perf_counter() - t0, 1),
        "per_seed": {str(r["seed"]): r for r in per_seed},
        "summary_3seed": summary,
    }
    out_p.write_text(json.dumps(report, indent=2))
    print("\n=== PRE-NANO-030 TRACK 4: 3-SEED ZERO-SURGERY DIRAC-LOOP MAZE SUMMARY ===", flush=True)
    print(f"  ID(K64)              : {summary['id_k64']['mean']*100:.2f}% +/- {summary['id_k64']['std']*100:.2f}%")
    print(f"  OOD-Med All500(K128) : {summary['ood_med_k128']['mean']*100:.2f}% +/- {summary['ood_med_k128']['std']*100:.2f}% (vs Paper 1 base 49.8%)")
    print(f"  OOD-Hard Picard(K128): {summary['ood_hard_picard_k128']['mean']*100:.2f}% +/- {summary['ood_hard_picard_k128']['std']*100:.2f}% (K192: {summary['ood_hard_picard_k192']['mean']*100:.2f}%) (vs Paper 1 base 4.87%!)")
    print(f"  OOD-Hard TAPS(K128)  : {summary['ood_hard_taps_k128']['mean']*100:.2f}% +/- {summary['ood_hard_taps_k128']['std']*100:.2f}% (K192: {summary['ood_hard_taps_k192']['mean']*100:.2f}%)")
    print(f"  129w Twins AUROC     : Med={summary['twins_129w_med_auroc']['mean']:.4f}, Hard={summary['twins_129w_hard_auroc']['mean']:.4f}")


if __name__ == "__main__":
    main()
