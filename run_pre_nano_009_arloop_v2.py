#!/usr/bin/env python3
"""PRE-NANO-009: 2026 Beyond-SOTA Pure-Learned Looped modded-nanogpt v2 (ZERO hand-compiled WSP).

Tests our full 2026 recursive modded-nanogpt upgrade stack on BOTH Mazes and Hard 9x9 Sudoku:
  - ARLoop Sliding-Window Depth Attention (W=4 + x_0 anchor) -> zero PreNorm dilution
  - MUDD Gated Value Embeddings -> direct input recall inside attention V
  - Sparse Per-Head Attention Gates -> dynamic per-token head throttling
  - PolarExpressANVIL optimizer (5-step Polar Express minimax + twin-rail momentum + CWD) + Tail EMA

Strictly preregistered:
  - Maze: trained strictly on L<=16 solvable mazes (1600 steps, seed=42), evaluated on
    ID, OOD-Med (L=18..28), OOD-Hard (L=30..50) across K=4..96 + 1,500-pair Matched-129-Wall Twins.
  - Hard 9x9 Sudoku: trained strictly on 32-44 clue solvable Sudokus (2000 steps, seed=42),
    evaluated on ID (32-42), OOD-Hard (22-28 clues) across K=4..64 + Zero-Shot Hidden-Contradiction AUROC.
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
from maze_data import OPEN, compute_auroc, verify_predictions_exact
from nano_recursion import build_2d_rope_cache, build_local_window_mask, count_parameters, rms_norm
from nano_recursion_v2 import ARLoopDepthAttention, ModdedBlockV2, PolarExpressANVIL, TailEMA
from run_prereg import load_or_build_datasets
from sudoku_data import load_or_build_sudoku_splits, verify_sudoku_exact
from sudoku_recursion import build_sudoku_peer_mask


@dataclass
class LoopedV2Config:
    vocab_size: int = 4
    out_dim: int = 1
    grid_size: int = 15
    d_model: int = 256
    n_heads: int = 8
    n_prelude: int = 1
    n_core: int = 1
    n_coda: int = 1
    mlp_mult: int = 4
    depth_window: int = 4
    use_dwconv: bool = True
    window_radius: int = 1
    domain: str = "maze"  # "maze" or "sudoku"


class LoopedNanoGPTv2(nn.Module):
    """~2.7M Pure-Learned 2026 Looped modded-nanogpt (ARLoop + MUDD + Sparse Head Gates)."""

    def __init__(self, cfg: LoopedV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = [
            ModdedBlockV2(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult, use_dwconv=cfg.use_dwconv)
            for _ in range(cfg.n_prelude)
        ]
        self.core = [
            ModdedBlockV2(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult, use_dwconv=cfg.use_dwconv)
            for _ in range(cfg.n_core)
        ]
        self.coda = [
            ModdedBlockV2(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult, use_dwconv=cfg.use_dwconv)
            for _ in range(cfg.n_coda)
        ]
        self.depth_attn = ARLoopDepthAttention(cfg.d_model, d_qk=32)
        self.head = nn.Linear(cfg.d_model, cfg.out_dim, bias=True)

        self._cos, self._sin = build_2d_rope_cache(cfg.grid_size, cfg.d_model // cfg.n_heads)
        self._mask = (
            build_sudoku_peer_mask()
            if cfg.domain == "sudoku"
            else build_local_window_mask(cfg.grid_size, cfg.window_radius)
        )

    def _readout(self, h: mx.array, x0_norm: mx.array) -> mx.array:
        y = h
        for blk in self.coda:
            y = blk(y, x0_norm, self._cos, self._sin, self._mask)
        out = self.head(rms_norm(y))
        return out.squeeze(-1) if self.cfg.out_dim == 1 else out

    def _step(self, h: mx.array, x0_norm: mx.array, hist: list[mx.array]) -> tuple[mx.array, list[mx.array]]:
        u = self.depth_attn(h, x0_norm, hist)
        for blk in self.core:
            u = blk(u, x0_norm, self._cos, self._sin, self._mask)
        h_next = rms_norm(u)
        return h_next, (hist + [h_next])[-self.cfg.depth_window :]

    def __call__(
        self,
        tokens: mx.array,
        n_loops: int = 8,
        warmup_loops: int = 0,
        return_trajectory: bool = False,
        return_fp_loss: bool = False,
    ):
        x0 = self.tok_emb(tokens)
        x0_init = rms_norm(x0)
        x_in = x0
        for blk in self.prelude:
            x_in = blk(x_in, x0_init, self._cos, self._sin, self._mask)
        x0_norm = rms_norm(x_in)

        h = x0_norm
        hist: list[mx.array] = [h]
        if warmup_loops > 0:
            for _ in range(warmup_loops):
                h, hist = self._step(h, x0_norm, hist)
            h = mx.stop_gradient(h)
            hist = [mx.stop_gradient(z) for z in hist]

        traj: list[mx.array] = []
        prev_h = h
        for _ in range(n_loops):
            prev_h = h
            h, hist = self._step(h, x0_norm, hist)
            if return_trajectory:
                traj.append(self._readout(h, x0_norm))

        logits = traj[-1] if return_trajectory else self._readout(h, x0_norm)
        if return_fp_loss:
            return logits, traj, mx.mean((h - prev_h) ** 2)
        if return_trajectory:
            return logits, traj
        return logits


def weighted_bce(logits: mx.array, targets: mx.array, pos_weight: float = 3.0) -> mx.array:
    p = mx.clip(mx.sigmoid(logits), 1e-6, 1.0 - 1e-6)
    return mx.mean(-(pos_weight * targets * mx.log(p) + (1.0 - targets) * mx.log(1.0 - p)))


def run_maze_track(steps: int, batch_size: int, seed: int) -> dict:
    splits = load_or_build_datasets(pathlib.Path("runs/maze_splits_v1.npz"))
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    cfg = LoopedV2Config(vocab_size=4, out_dim=1, grid_size=15, use_dwconv=True, domain="maze")
    model = LoopedNanoGPTv2(cfg)
    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.022, adam_lr=1.8e-3, weight_decay=0.015)
    ema = TailEMA(decay=0.985)

    toks_tr = splits["train"]["tokens"]
    tgts_tr = splits["train"]["targets"].astype(np.float32)
    warmup_steps = max(30, int(0.05 * steps))
    ema_start = int(0.75 * steps)

    def loss_fn(m, xb, yb, wk: int):
        _, traj, fp = m(xb, n_loops=6, warmup_loops=wk, return_trajectory=True, return_fp_loss=True)
        l = (
            0.50 * weighted_bce(traj[-1], yb, 3.0)
            + 0.30 * weighted_bce(traj[-2], yb, 3.0)
            + 0.20 * weighted_bce(traj[-3], yb, 3.0)
        )
        return l + 0.05 * fp

    vg = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    print(f"\n[PRE-NANO-009 MAZE] Training LoopedNanoGPTv2 (ARLoop+MUDD+ANVIL) | params={n_params:,} | steps={steps}")
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup_steps:
            lr_scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        idx = rng.integers(0, len(toks_tr), size=batch_size)
        wk = int(rng.integers(4, 25))
        loss, grads = vg(model, mx.array(toks_tr[idx]), mx.array(tgts_tr[idx]), wk)
        opt.update(model, grads, lr_scale=lr_scale)
        if step >= ema_start:
            ema.update(model)
        mx.eval(loss, model.parameters())
        final_loss = float(loss.item())
        if step in (1, 100, 400, 800, 1200, steps):
            print(f"  [MAZE] step {step:4d}/{steps} | loss={final_loss:.5f} | {time.perf_counter()-t0:.1f}s")

    ema.apply(model)
    mx.eval(model.parameters())
    train_sec = round(time.perf_counter() - t0, 2)
    model.save_weights("runs/pre_nano_009_maze_arloop_v2.safetensors")

    loop_eval: dict[str, dict] = {"id": {}, "ood_med": {}, "ood_hard": {}}
    for k in (8, 16, 32, 64, 96):
        for sname in ("id", "ood_med", "ood_hard"):
            probs = []
            toks = splits[sname]["tokens"]
            for s in range(0, len(toks), 128):
                p = mx.sigmoid(model(mx.array(toks[s : s + 128]), n_loops=k))
                mx.eval(p)
                probs.append(np.asarray(p, dtype=np.float32))
            loop_eval[sname][str(k)] = verify_predictions_exact(toks, splits[sname]["targets"], np.concatenate(probs))
        print(
            f"  [MAZE v2] K={k:2d} | ID={loop_eval['id'][str(k)]['exact_maze_acc']*100:5.1f}% | "
            f"OOD-Med={loop_eval['ood_med'][str(k)]['exact_maze_acc']*100:5.1f}% | "
            f"OOD-Hard={loop_eval['ood_hard'][str(k)]['exact_maze_acc']*100:5.1f}% (F1={loop_eval['ood_hard'][str(k)]['cell_f1']:.4f})"
        )

    # Matched 129-wall twins at K=64
    twins = {}
    for name, lo, hi, s_seed in [("id", 6, 16, 2001), ("ood_med", 18, 28, 2002), ("ood_hard", 30, 50, 2003)]:
        pairs = build_matched_pairs(500, lo, hi, s_seed)
        labels = np.repeat([0, 1], 500)

        def sc(toks):
            ent_l, emp_l, pr_l = [], [], []
            for s in range(0, len(toks), 64):
                xb = mx.array(toks[s : s + 64])
                pl = mx.sigmoid(model(xb, n_loops=64))
                pc = mx.clip(pl, 1e-6, 1.0 - 1e-6)
                ent = -mx.mean(pc * mx.log(pc) + (1 - pc) * mx.log(1 - pc), axis=-1)
                emp = 1.0 - mx.mean(mx.sort(pl * (xb == OPEN).astype(mx.float32), axis=-1)[:, -5:], axis=-1)
                mx.eval(ent, emp, pl)
                ent_l.append(np.asarray(ent))
                emp_l.append(np.asarray(emp))
                pr_l.append(np.asarray(pl))
            return np.concatenate(emp_l), np.concatenate(ent_l), np.concatenate(pr_l)

        ec, enc, pc = sc(pairs["connected"])
        ed, end, _ = sc(pairs["disconnected"])
        c_acc = verify_predictions_exact(pairs["connected"], pairs["targets"], pc)["exact_maze_acc"]

        def z(a, b):
            cat = np.concatenate([a, b])
            return (a - cat.mean()) / (cat.std() + 1e-8), (b - cat.mean()) / (cat.std() + 1e-8)

        zc, zd = z(ec, ed)
        zec, zed = z(enc, end)
        au = float(compute_auroc(np.concatenate([zc + 0.5 * zec, zd + 0.5 * zed]), labels))
        wins = float(((zd + 0.5 * zed) > (zc + 0.5 * zec)).mean())
        twins[name] = {"wall_auroc": 0.5, "connected_129w_exact": round(c_acc, 4), "primary_auroc": round(au, 4), "pair_win_rate": round(wins, 4)}
        print(f"  [MAZE v2 Twins] {name:8s}: conn={c_acc*100:5.1f}% | prim_AUROC={au:.4f} (wins={wins*100:5.1f}%)")

    best_med = max(loop_eval["ood_med"][str(k)]["exact_maze_acc"] for k in (16, 32, 64, 96))
    best_hard = max(loop_eval["ood_hard"][str(k)]["exact_maze_acc"] for k in (16, 32, 64, 96))
    return {
        "params": n_params,
        "steps": steps,
        "train_sec": train_sec,
        "final_loss": round(final_loss, 6),
        "loop_eval": loop_eval,
        "matched_129w_twins": twins,
        "best_ood_med": round(best_med, 4),
        "best_ood_hard": round(best_hard, 4),
        "gate_pass": bool(best_med >= 0.75 or best_hard >= 0.10),
    }


def run_sudoku_track(steps: int, batch_size: int, seed: int) -> dict:
    splits = load_or_build_sudoku_splits("runs/sudoku_splits_v1.npz")
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    cfg = LoopedV2Config(vocab_size=10, out_dim=9, grid_size=9, use_dwconv=False, domain="sudoku")
    model = LoopedNanoGPTv2(cfg)
    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.022, adam_lr=1.8e-3, weight_decay=0.015)
    ema = TailEMA(decay=0.985)

    puz_tr = splits["train"]["puzzles"]
    sol_tr = splits["train"]["solutions"] - 1  # 0..8 class targets
    warmup_steps = max(40, int(0.05 * steps))
    ema_start = int(0.75 * steps)

    def ce_blank_weighted(logits: mx.array, targets: mx.array, is_blank: mx.array) -> mx.array:
        ce = nn.losses.cross_entropy(logits, targets, reduction="none")  # (B, 81)
        w = 1.0 + 2.0 * is_blank
        return mx.mean(ce * w)

    def loss_fn(m, xb, yb, blank_m, wk: int):
        _, traj, fp = m(xb, n_loops=6, warmup_loops=wk, return_trajectory=True, return_fp_loss=True)
        l = (
            0.55 * ce_blank_weighted(traj[-1], yb, blank_m)
            + 0.30 * ce_blank_weighted(traj[-2], yb, blank_m)
            + 0.15 * ce_blank_weighted(traj[-3], yb, blank_m)
        )
        return l + 0.05 * fp

    vg = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    print(f"\n[PRE-NANO-009 SUDOKU] Training LoopedNanoGPTv2 (ARLoop+MUDD+ANVIL) | params={n_params:,} | steps={steps}")
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup_steps:
            lr_scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        idx = rng.integers(0, len(puz_tr), size=batch_size)
        xb_np = puz_tr[idx]
        wk = int(rng.integers(4, 21))
        loss, grads = vg(
            model,
            mx.array(xb_np),
            mx.array(sol_tr[idx]),
            mx.array((xb_np == 0).astype(np.float32)),
            wk,
        )
        opt.update(model, grads, lr_scale=lr_scale)
        if step >= ema_start:
            ema.update(model)
        mx.eval(loss, model.parameters())
        final_loss = float(loss.item())
        if step in (1, 200, 600, 1000, 1500, steps):
            print(f"  [SUDOKU] step {step:4d}/{steps} | loss={final_loss:.5f} | {time.perf_counter()-t0:.1f}s")

    ema.apply(model)
    mx.eval(model.parameters())
    train_sec = round(time.perf_counter() - t0, 2)
    model.save_weights("runs/pre_nano_009_sudoku_arloop_v2.safetensors")

    loop_eval: dict[str, dict] = {"id": {}, "ood_hard": {}}
    for k in (8, 16, 32, 48, 64):
        for sname in ("id", "ood_hard"):
            puz = splits[sname]["puzzles"]
            preds = []
            for s in range(0, len(puz), 128):
                lg = model(mx.array(puz[s : s + 128]), n_loops=k)
                pd = mx.argmax(lg, axis=-1) + 1
                mx.eval(pd)
                preds.append(np.asarray(pd, dtype=np.int32))
            loop_eval[sname][str(k)] = verify_sudoku_exact(puz, splits[sname]["solutions"], np.concatenate(preds))
        print(
            f"  [SUDOKU v2] K={k:2d} | ID={loop_eval['id'][str(k)]['exact_board_acc']*100:5.1f}% | "
            f"OOD-Hard(22-28)={loop_eval['ood_hard'][str(k)]['exact_board_acc']*100:5.1f}% "
            f"(valid={loop_eval['ood_hard'][str(k)]['valid_board_acc']*100:5.1f}%, blank={loop_eval['ood_hard'][str(k)]['blank_cell_acc']*100:5.1f}%)"
        )

    # Zero-shot hidden-contradiction AUROC (ID vs imp_id, domain-agnostic uncertainty)
    def score_unc(puz):
        ent_l, minc_l = [], []
        for s in range(0, len(puz), 128):
            xb = mx.array(puz[s : s + 128])
            probs = mx.softmax(model(xb, n_loops=48), axis=-1)
            pc = mx.clip(probs, 1e-6, 1.0)
            ent = -mx.mean(mx.sum(pc * mx.log(pc), axis=-1), axis=-1)
            minc = 1.0 - mx.min(mx.max(probs, axis=-1), axis=-1)
            mx.eval(ent, minc)
            ent_l.append(np.asarray(ent))
            minc_l.append(np.asarray(minc))
        return np.concatenate(ent_l), np.concatenate(minc_l)

    e_id, m_id = score_unc(splits["id"]["puzzles"])
    e_imp, m_imp = score_unc(splits["imp_id"]["puzzles"])
    labels = np.concatenate([np.zeros(len(e_id)), np.ones(len(e_imp))])
    cat_e = np.concatenate([e_id, e_imp])
    cat_m = np.concatenate([m_id, m_imp])
    comb = (cat_e - cat_e.mean()) / (cat_e.std() + 1e-8) + (cat_m - cat_m.mean()) / (cat_m.std() + 1e-8)
    imp_auroc = float(compute_auroc(comb, labels))
    print(f"  [SUDOKU v2 Abstention] ID+Hidden-Contradiction AUROC = {imp_auroc:.4f}")

    best_hard = max(loop_eval["ood_hard"][str(k)]["exact_board_acc"] for k in (16, 32, 48, 64))
    return {
        "params": n_params,
        "steps": steps,
        "train_sec": train_sec,
        "final_loss": round(final_loss, 6),
        "loop_eval": loop_eval,
        "id_hidden_contradiction_auroc": round(imp_auroc, 4),
        "best_ood_hard": round(best_hard, 4),
        "gate_pass": bool(best_hard >= 0.40),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maze-steps", type=int, default=1600)
    ap.add_argument("--sudoku-steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    maze_res = run_maze_track(args.maze_steps, args.batch_size, args.seed)
    sudoku_res = run_sudoku_track(args.sudoku_steps, args.batch_size, args.seed)

    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-009",
        "maze": maze_res,
        "sudoku": sudoku_res,
        "gates": {
            "maze_gate_pass": maze_res["gate_pass"],
            "sudoku_gate_pass": sudoku_res["gate_pass"],
            "both_pass": bool(maze_res["gate_pass"] and sudoku_res["gate_pass"]),
        },
    }
    p = pathlib.Path("runs/pre_nano_009_arloop_v2_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
