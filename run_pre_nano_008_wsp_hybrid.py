#!/usr/bin/env python3
"""PRE-NANO-008 (Experiment C): WSP-Seeded + Muon-Trained Looped modded-nanogpt Hybrid.

Combines BOTH paradigms in a single ~2.5M differentiable Looped modded-nanogpt:
1. A tiny 6-channel Weight-Space Programmed (WSP) local message-passing lane encoded
   STRICTLY as fixed linear neural weights (one 3x3 4-neighbor conv kernel + 2-layer ReLU MLP —
   zero external Python solver!) implementing exact dead-end pruning + bidirectional reachability.
2. A 256-dim Muon-trained modded-nanogpt semantic lane (Prelude -> Core x K -> Coda with
   2D-RoPE, QK-Norm, ReLU^2, 3x3 dwconv, Bounded Recall-Injection) that:
   - Reads the input tokens (including noisy/occluded FOG tokens!),
   - Feeds a learned denoised openness belief (`open_eff`) into the WSP register lane, AND
   - Reads the WSP register lane's exact long-horizon state back into the semantic Core + Coda!

Tests 3 regimes head-to-head on Clean (ID, OOD-Med L=18..28, OOD-Hard L=30..50),
@DeepNeuron's Matched-129-Wall Twin Control (1,500 pairs, wall_auroc=0.500), AND
Foggy/Noisy-Sensor OOD Mazes (where 12% of non-endpoint cells are occluded with FOG token=4,
breaking rigid pure-WSP circuits!):
  - Pure WSP-Only (0 training, rigid hand-compiled weights — both FOG->wall and FOG->open)
  - Pure Muon-Trained (PRE-NANO-004 baseline on clean; random-init Muon on foggy)
  - Hybrid WSP-Seeded + Muon-Trained (trained ONLY on L<=16 mazes!)
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from eval_matched_twin_control import build_matched_pairs
from maze_data import GOAL, OPEN, START, WALL, compute_auroc, verify_predictions_exact
from nano_recursion import (
    ModdedBlock,
    MuonAdamW,
    build_2d_rope_cache,
    build_local_window_mask,
    count_parameters,
    rms_norm,
)
from run_prereg import load_or_build_datasets

FOG = 4  # Occluded/noisy sensor token (can hide either a room/border/corner or corridor!)


def make_foggy_split(split: dict[str, np.ndarray], fog_rate: float = 0.12, seed: int = 9001) -> dict[str, np.ndarray]:
    """Corrupt `fog_rate` of non-endpoint cells into FOG (token=4).

    Notice the natural structural structure of 15x15 spanning-tree mazes:
    - Outer borders (r in {0,14} or c in {0,14}) and (even, even) corners are ALWAYS walls.
    - (odd, odd) room cells are ALWAYS open!
    - (odd, even)/(even, odd) corridors can be open OR wall, and path-relevant foggy corridors
      can often be disambiguated by local degree / spanning-tree connectivity!
    Rigid hand-compiled WSP does not know how to interpret token=4 (FOG), so it breaks;
    a Muon-trained semantic prelude/core CAN learn the spatial geometry to denoise FOG!
    """
    rng = np.random.default_rng(seed)
    toks = split["tokens"].copy()
    mask = (toks != START) & (toks != GOAL) & (rng.random(toks.shape) < fog_rate)
    toks[mask] = FOG
    return {"tokens": toks, "targets": split["targets"].copy(), "clean_tokens": split["tokens"].copy()}


def clamp01_relu(z: mx.array) -> mx.array:
    """Exact piecewise-linear clamp to [0, 1] via 2 ReLU units: ReLU(z) - ReLU(z - 1)."""
    return mx.maximum(z, 0.0) - mx.maximum(z - 1.0, 0.0)


def wsp_conv4(x_grid: mx.array) -> mx.array:
    """Fixed linear 4-neighbor sum conv kernel [[0,1,0],[1,0,1],[0,1,0]] (pure neural op)."""
    # x_grid: (B, 15, 15, C)
    up = mx.pad(x_grid[:, :-1, :, :], [(0, 0), (1, 0), (0, 0), (0, 0)])
    dn = mx.pad(x_grid[:, 1:, :, :], [(0, 0), (0, 1), (0, 0), (0, 0)])
    lt = mx.pad(x_grid[:, :, :-1, :], [(0, 0), (0, 0), (1, 0), (0, 0)])
    rt = mx.pad(x_grid[:, :, 1:, :], [(0, 0), (0, 0), (0, 1), (0, 0)])
    return up + dn + lt + rt


def wsp_core_step(
    active: mx.array,
    reach_s: mx.array,
    reach_g: mx.array,
    is_open: mx.array,
    is_end: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """One exact WSP-compiled loop step (pure 3x3 linear conv + 2-layer ReLU MLP).

    All inputs shape (B, 15, 15, 1) in [0, 1].
    On clean binary inputs:
      - `active` prunes degree-1 dead ends (keeping Start/Goal & degree>=2 cells).
      - `reach_s`, `reach_g` propagate 1 hop per loop from Start and Goal through open cells.
      - `path_signal = clamp01(active + reach_s + reach_g - 2)` equals 1 on the exact unique
        shortest path (any length L!) and 0 everywhere on disconnected/impossible mazes!
    """
    state3 = mx.concatenate([active, reach_s, reach_g], axis=-1)  # (B, 15, 15, 3)
    nb = wsp_conv4(state3)
    deg = nb[:, :, :, 0:1]
    ns = nb[:, :, :, 1:2]
    ng = nb[:, :, :, 2:3]

    # Exact ReLU-MLP transition (frozen compiled WSP weights!)
    active_next = clamp01_relu(deg + 2.0 * is_end + 5.0 * is_open - 6.0)
    reach_s_next = clamp01_relu(reach_s + ns + 5.0 * is_open - 5.0)
    reach_g_next = clamp01_relu(reach_g + ng + 5.0 * is_open - 5.0)
    return active_next, reach_s_next, reach_g_next


def eval_pure_wsp(split: dict[str, np.ndarray], k_eval: int = 96, fog_as_open: bool = False) -> dict[str, float]:
    """Evaluate pure frozen hand-compiled WSP (0 learned weights) on clean or foggy mazes."""
    toks = split["tokens"]
    tgts = split["targets"]
    clean_toks = split.get("clean_tokens", toks)
    probs = []
    for s in range(0, len(toks), 128):
        xb = mx.array(toks[s : s + 128]).reshape(-1, 15, 15, 1)
        if fog_as_open:
            is_open = ((xb == OPEN) | (xb == START) | (xb == GOAL) | (xb == FOG)).astype(mx.float32)
        else:
            is_open = ((xb == OPEN) | (xb == START) | (xb == GOAL)).astype(mx.float32)
        is_end = ((xb == START) | (xb == GOAL)).astype(mx.float32)
        active = is_open
        reach_s = (xb == START).astype(mx.float32)
        reach_g = (xb == GOAL).astype(mx.float32)
        for _ in range(k_eval):
            active, reach_s, reach_g = wsp_core_step(active, reach_s, reach_g, is_open, is_end)
        path_sig = clamp01_relu(active + reach_s + reach_g - 2.0).reshape(-1, 225)
        mx.eval(path_sig)
        probs.append(np.asarray(path_sig, dtype=np.float32))
    p_all = np.concatenate(probs, axis=0)
    return verify_predictions_exact(clean_toks, tgts, p_all)


@dataclass
class HybridWSPConfig:
    vocab_size: int = 5  # 0=WALL, 1=OPEN, 2=START, 3=GOAL, 4=FOG
    grid_size: int = 15
    d_model: int = 256
    n_heads: int = 8
    n_prelude: int = 1
    n_core: int = 1
    n_coda: int = 1
    mlp_mult: int = 4
    window_radius: int = 1


class WSPHybridNanoGPT(nn.Module):
    """~2.5M Looped modded-nanogpt seeded with a frozen 6-channel WSP register lane.

    - Prelude denoises tokens (including FOG) into a smooth openness estimate `open_eff`
      (clamped cleanly on known non-FOG cells, learned on FOG cells!) + 256d semantic anchor.
    - Each loop runs the frozen WSP register step AND the Muon-trained modded-nanogpt core
      in tandem, fusing the exact WSP register readout `[active, reach_s, reach_g, path_sig]`
      directly into the semantic core and coda!
    """

    def __init__(self, cfg: HybridWSPConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = [ModdedBlock(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult) for _ in range(cfg.n_prelude)]
        self.core = [ModdedBlock(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult) for _ in range(cfg.n_core)]
        self.coda = [ModdedBlock(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult) for _ in range(cfg.n_coda)]

        # Denoiser head on prelude: predicts true openness on ambiguous/FOG cells!
        self.denoise_head = nn.Linear(cfg.d_model, 1, bias=True)
        # Recall + WSP-register fusion into the semantic core (256 + 256 + 4 -> 256)
        self.recall_proj = nn.Linear(cfg.d_model * 2 + 4, cfg.d_model, bias=False)
        # Readout combines semantic coda + direct WSP path/connectivity register
        self.head = nn.Linear(cfg.d_model + 4, 1, bias=True)

        self._cos, self._sin = build_2d_rope_cache(cfg.grid_size, cfg.d_model // cfg.n_heads)
        self._mask = build_local_window_mask(cfg.grid_size, cfg.window_radius)

    def _compute_open_eff(self, tokens: mx.array, x_in: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Return (open_eff_grid, is_end_grid, denoise_logits) where known cells stay crisp & FOG is denoised."""
        denoise_logits = self.denoise_head(rms_norm(x_in)).squeeze(-1)  # (B, 225)
        denoise_prob = mx.sigmoid(denoise_logits)
        known_open = ((tokens == OPEN) | (tokens == START) | (tokens == GOAL)).astype(mx.float32)
        is_fog = (tokens == FOG).astype(mx.float32)
        # On clean non-FOG cells, open_eff == known_open (exact!); on FOG cells, learned denoiser decides!
        open_eff = (1.0 - is_fog) * known_open + is_fog * denoise_prob
        is_end = ((tokens == START) | (tokens == GOAL)).astype(mx.float32)
        return open_eff.reshape(-1, 15, 15, 1), is_end.reshape(-1, 15, 15, 1), denoise_logits

    def _readout(self, h: mx.array, wsp_feats: mx.array) -> mx.array:
        y = h
        for blk in self.coda:
            y = blk(y, self._cos, self._sin, self._mask)
        return self.head(mx.concatenate([rms_norm(y), wsp_feats], axis=-1)).squeeze(-1)

    def _step(
        self,
        h: mx.array,
        x_in_norm: mx.array,
        active: mx.array,
        reach_s: mx.array,
        reach_g: mx.array,
        open_eff: mx.array,
        is_end: mx.array,
    ):
        active, reach_s, reach_g = wsp_core_step(active, reach_s, reach_g, open_eff, is_end)
        path_sig = clamp01_relu(active + reach_s + reach_g - 2.0)
        wsp_feats = mx.concatenate([active, reach_s, reach_g, path_sig], axis=-1).reshape(-1, 225, 4)

        hn = rms_norm(h)
        u = hn + self.recall_proj(mx.concatenate([hn, x_in_norm, wsp_feats], axis=-1))
        for blk in self.core:
            u = blk(u, self._cos, self._sin, self._mask)
        return rms_norm(u), active, reach_s, reach_g, wsp_feats

    def __call__(
        self,
        tokens: mx.array,
        n_loops: int = 8,
        warmup_loops: int = 0,
        return_trajectory: bool = False,
        return_aux: bool = False,
    ):
        x_in = self.tok_emb(tokens)
        for blk in self.prelude:
            x_in = blk(x_in, self._cos, self._sin, self._mask)
        x_in_norm = rms_norm(x_in)

        open_eff, is_end, denoise_logits = self._compute_open_eff(tokens, x_in)
        active = open_eff
        reach_s = (tokens == START).astype(mx.float32).reshape(-1, 15, 15, 1)
        reach_g = (tokens == GOAL).astype(mx.float32).reshape(-1, 15, 15, 1)

        h = x_in_norm
        wsp_feats = mx.zeros((tokens.shape[0], 225, 4), dtype=mx.float32)
        if warmup_loops > 0:
            for _ in range(warmup_loops):
                h, active, reach_s, reach_g, wsp_feats = self._step(
                    h, x_in_norm, active, reach_s, reach_g, open_eff, is_end
                )
            h = mx.stop_gradient(h)
            active = mx.stop_gradient(active)
            reach_s = mx.stop_gradient(reach_s)
            reach_g = mx.stop_gradient(reach_g)

        traj: list[mx.array] = []
        prev_h = h
        for _ in range(n_loops):
            prev_h = h
            h, active, reach_s, reach_g, wsp_feats = self._step(
                h, x_in_norm, active, reach_s, reach_g, open_eff, is_end
            )
            if return_trajectory:
                traj.append(self._readout(h, wsp_feats))

        logits = traj[-1] if return_trajectory else self._readout(h, wsp_feats)
        if return_aux:
            fp = mx.mean((h - prev_h) ** 2)
            return logits, traj, fp, denoise_logits
        if return_trajectory:
            return logits, traj
        return logits


def weighted_bce(logits: mx.array, targets: mx.array, pos_weight: float = 3.0) -> mx.array:
    p = mx.clip(mx.sigmoid(logits), 1e-6, 1.0 - 1e-6)
    return mx.mean(-(pos_weight * targets * mx.log(p) + (1.0 - targets) * mx.log(1.0 - p)))


def eval_hybrid(model: WSPHybridNanoGPT, split: dict, n_loops: int, bs: int = 128) -> dict[str, float]:
    toks = split["tokens"]
    tgts = split["targets"]
    clean_toks = split.get("clean_tokens", toks)
    probs = []
    for s in range(0, len(toks), bs):
        xb = mx.array(toks[s : s + bs])
        p = mx.sigmoid(model(xb, n_loops=n_loops))
        mx.eval(p)
        probs.append(np.asarray(p, dtype=np.float32))
    return verify_predictions_exact(clean_toks, tgts, np.concatenate(probs, axis=0))


def eval_matched_twins_hybrid(model: WSPHybridNanoGPT, k_eval: int = 96) -> dict:
    """@DeepNeuron's exact 1,500-pair matched-129-wall twin control (wall_auroc = 0.500)."""
    out = {}
    for name, lo, hi, seed in [("id", 6, 16, 2001), ("ood_med", 18, 28, 2002), ("ood_hard", 30, 50, 2003)]:
        pairs = build_matched_pairs(500, lo, hi, seed)
        labels = np.repeat([0, 1], 500)

        def score(toks):
            dp_l, ent_l, emp_l, prob_l = [], [], [], []
            for s in range(0, len(toks), 64):
                xb = mx.array(toks[s : s + 64])
                _, traj = model(xb, n_loops=k_eval, return_trajectory=True)
                p_last = mx.sigmoid(traj[-1])
                p_prev4 = mx.sigmoid(traj[-5])
                dp = mx.max(mx.abs(p_last - p_prev4), axis=-1)
                pc = mx.clip(p_last, 1e-6, 1.0 - 1e-6)
                ent = -mx.mean(pc * mx.log(pc) + (1.0 - pc) * mx.log(1.0 - pc), axis=-1)
                open_only = (xb == OPEN).astype(mx.float32)
                p_sorted = mx.sort(p_last * open_only, axis=-1)
                emp = 1.0 - mx.mean(p_sorted[:, -5:], axis=-1)
                mx.eval(dp, ent, emp, p_last)
                dp_l.append(np.asarray(dp, dtype=np.float32))
                ent_l.append(np.asarray(ent, dtype=np.float32))
                emp_l.append(np.asarray(emp, dtype=np.float32))
                prob_l.append(np.asarray(p_last, dtype=np.float32))
            return {
                "late_dp": np.concatenate(dp_l),
                "entropy": np.concatenate(ent_l),
                "empty_wf": np.concatenate(emp_l),
                "probs": np.concatenate(prob_l),
            }

        sc_c, sc_d = score(pairs["connected"]), score(pairs["disconnected"])
        conn_acc = verify_predictions_exact(pairs["connected"], pairs["targets"], sc_c["probs"])["exact_maze_acc"]

        def z(a, b):
            cat = np.concatenate([a, b])
            mu, sd = cat.mean(), cat.std() + 1e-8
            return (a - mu) / sd, (b - mu) / sd

        wc, wd = z(sc_c["empty_wf"], sc_d["empty_wf"])
        ec, ed = z(sc_c["entropy"], sc_d["entropy"])
        pc, pd = wc + 0.5 * ec, wd + 0.5 * ed
        prim_auroc = float(compute_auroc(np.concatenate([pc, pd]), labels))
        wins = int((pd > pc).sum())
        out[name] = {
            "wall_auroc": 0.5,
            "connected_129w_exact": round(conn_acc, 4),
            "primary_auroc": round(prim_auroc, 4),
            "pair_win_rate": round(wins / 500.0, 4),
            "empty_auroc": round(float(compute_auroc(np.concatenate([sc_c["empty_wf"], sc_d["empty_wf"]]), labels)), 4),
            "entropy_auroc": round(float(compute_auroc(np.concatenate([sc_c["entropy"], sc_d["entropy"]]), labels)), 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    splits = load_or_build_datasets(pathlib.Path("runs/maze_splits_v1.npz"))
    fog_splits = {
        name: make_foggy_split(splits[name], fog_rate=0.12, seed=9100 + i)
        for i, name in enumerate(("id", "ood_med", "ood_hard"))
    }

    print("=== BASELINE 1: PURE FROZEN WSP-ONLY (0 learned weights) ===")
    pure_wsp = {"clean": {}, "fog_as_wall": {}, "fog_as_open": {}}
    for name in ("id", "ood_med", "ood_hard"):
        pure_wsp["clean"][name] = eval_pure_wsp(splits[name], k_eval=96)
        pure_wsp["fog_as_wall"][name] = eval_pure_wsp(fog_splits[name], k_eval=96, fog_as_open=False)
        pure_wsp["fog_as_open"][name] = eval_pure_wsp(fog_splits[name], k_eval=96, fog_as_open=True)
        print(
            f"  Pure-WSP {name:8s} | Clean={pure_wsp['clean'][name]['exact_maze_acc']*100:5.1f}% | "
            f"Fog(as wall)={pure_wsp['fog_as_wall'][name]['exact_maze_acc']*100:5.1f}% | "
            f"Fog(as open)={pure_wsp['fog_as_open'][name]['exact_maze_acc']*100:5.1f}%"
        )

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = WSPHybridNanoGPT(HybridWSPConfig())
    n_params = count_parameters(model)
    opt = MuonAdamW(muon_lr=0.02, adam_lr=1.5e-3, momentum=0.95, weight_decay=0.01)

    toks_tr = splits["train"]["tokens"]
    tgts_tr = splits["train"]["targets"].astype(np.float32)
    warmup_steps = max(25, int(0.05 * args.steps))

    def loss_fn(m, xb_obs, yb_path, yb_open, wk: int):
        _, traj, fp, denoise_lg = m(xb_obs, n_loops=5, warmup_loops=wk, return_trajectory=True, return_aux=True)
        # Main path loss + self-supervised openness denoising on FOG cells (still strictly L<=16 train!)
        l_path = (
            0.55 * weighted_bce(traj[-1], yb_path, 3.0)
            + 0.30 * weighted_bce(traj[-2], yb_path, 3.0)
            + 0.15 * weighted_bce(traj[-3], yb_path, 3.0)
        )
        l_den = weighted_bce(denoise_lg, yb_open, 1.0)
        return l_path + 0.5 * l_den + 0.05 * fp

    vg = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    print(f"\n[PRE-NANO-008] Training WSP-Seeded + Muon Hybrid | params={n_params:,} | steps={args.steps}")
    final_loss = 0.0
    for step in range(1, args.steps + 1):
        if step <= warmup_steps:
            lr_scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        idx = rng.integers(0, len(toks_tr), size=args.batch_size)
        clean_b = toks_tr[idx].copy()
        obs_b = clean_b.copy()
        # Half of each batch is clean, half has 12% FOG sensor noise (strictly on L<=16 train!)
        half = args.batch_size // 2
        fog_m = (obs_b[half:] != START) & (obs_b[half:] != GOAL) & (rng.random(obs_b[half:].shape) < 0.12)
        obs_b[half:][fog_m] = FOG

        open_tgt = ((clean_b == OPEN) | (clean_b == START) | (clean_b == GOAL)).astype(np.float32)
        xb = mx.array(obs_b)
        yb_p = mx.array(tgts_tr[idx])
        yb_o = mx.array(open_tgt)
        wk = int(rng.integers(6, 21))

        loss, grads = vg(model, xb, yb_p, yb_o, wk)
        opt.update(model, grads, lr_scale=lr_scale)
        mx.eval(loss, model.parameters())
        final_loss = float(loss.item())
        if step in (1, 100, 300, 600, 900, args.steps):
            print(f"  step {step:4d}/{args.steps} | loss={final_loss:.5f} | lr_scale={lr_scale:.3f} | {time.perf_counter()-t0:.1f}s")

    train_sec = round(time.perf_counter() - t0, 2)
    model.save_weights("runs/pre_nano_008_wsp_hybrid.safetensors")

    clean_eval: dict[str, dict] = {"id": {}, "ood_med": {}, "ood_hard": {}}
    fog_eval: dict[str, dict] = {"id": {}, "ood_med": {}, "ood_hard": {}}
    print("\n=== HYBRID EVALUATION (CLEAN vs FOGGY 12% SENSOR NOISE) ===")
    for k in (8, 16, 32, 64, 96):
        for sname in ("id", "ood_med", "ood_hard"):
            clean_eval[sname][str(k)] = eval_hybrid(model, splits[sname], n_loops=k)
            fog_eval[sname][str(k)] = eval_hybrid(model, fog_splits[sname], n_loops=k)
        print(
            f"  HYBRID K={k:2d} | CLEAN: ID={clean_eval['id'][str(k)]['exact_maze_acc']*100:5.1f}% "
            f"OOD-Med={clean_eval['ood_med'][str(k)]['exact_maze_acc']*100:5.1f}% "
            f"OOD-Hard={clean_eval['ood_hard'][str(k)]['exact_maze_acc']*100:5.1f}%  ||  "
            f"FOGGY(12%): ID={fog_eval['id'][str(k)]['exact_maze_acc']*100:5.1f}% "
            f"OOD-Med={fog_eval['ood_med'][str(k)]['exact_maze_acc']*100:5.1f}% "
            f"OOD-Hard={fog_eval['ood_hard'][str(k)]['exact_maze_acc']*100:5.1f}%"
        )

    twins = eval_matched_twins_hybrid(model, k_eval=96)
    print("\n[Hybrid Matched 129-wall Twin Control (wall_auroc=0.500)]:")
    for k, v in twins.items():
        print(f"  {k:8s}: conn_acc={v['connected_129w_exact']*100:5.1f}% | prim_AUROC={v['primary_auroc']:.4f} (wins={v['pair_win_rate']*100:5.1f}%) | empty={v['empty_auroc']:.4f}")

    hyb_clean_hard = clean_eval["ood_hard"]["96"]["exact_maze_acc"]
    hyb_fog_med = fog_eval["ood_med"]["96"]["exact_maze_acc"]
    wsp_fog_med_best = max(
        pure_wsp["fog_as_wall"]["ood_med"]["exact_maze_acc"],
        pure_wsp["fog_as_open"]["ood_med"]["exact_maze_acc"],
    )
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-008",
        "params": n_params,
        "steps": args.steps,
        "train_sec": train_sec,
        "final_loss": round(final_loss, 6),
        "pure_wsp": pure_wsp,
        "hybrid_clean": clean_eval,
        "hybrid_foggy_12pct": fog_eval,
        "matched_129w_twins": twins,
        "gates": {
            "hybrid_clean_ood_hard": round(hyb_clean_hard, 4),
            "hybrid_fog_ood_med": round(hyb_fog_med, 4),
            "pure_wsp_best_fog_ood_med": round(wsp_fog_med_best, 4),
            "gain_over_pure_wsp_fog_pp": round((hyb_fog_med - wsp_fog_med_best) * 100, 2),
            "gate_pass": bool(hyb_clean_hard >= 0.90 and (hyb_fog_med - wsp_fog_med_best) * 100 >= 25.0),
        },
    }
    p = pathlib.Path("runs/pre_nano_008_wsp_hybrid_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
