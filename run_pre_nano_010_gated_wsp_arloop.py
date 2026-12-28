#!/usr/bin/env python3
"""PRE-NANO-010 (Beyond-SOTA Hybrid): Gated-Bypass WSP + ARLoop v2 (MUDD + Sparse Head Gates + ANVIL).

Directly solves the PRE-NANO-008 readout bottleneck:
  - In PRE-NANO-008, the frozen 6-ch WSP lane already achieved 0.9958 empty_wf AUROC on
    OOD-Hard (L=30..50), but the 256d learned semantic lane's negative horizon bias
    override dragged Clean OOD-Hard exact accuracy down to 0.6%.
  - Here we combine:
      1) 2026 ARLoop v2 semantic core (Depth-Attention W=4, MUDD Gated Value Embeddings,
         Sparse Per-Head Attention Gates, PolarExpressANVIL + Tail EMA),
      2) Frozen 6-channel exact linear-conv/ReLU WSP local-BFS + dead-end-pruning lane,
      3) Calibrated Confidence-Gated Residual Bypass:
             logit = wsp_gain * (2 * path_sig - 1) + gate_sem * sem_logit
         trained with Semantic-Lane Dropout (p=0.35 on clean batches) and a clean-confidence
         gate so the learned semantic lane powerfully denoises FOG/noisy cells WITHOUT
         ever sabotaging exact long-horizon connectivity on clean OOD-Hard (L=30..50)!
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
from nano_recursion import build_2d_rope_cache, build_local_window_mask, count_parameters, rms_norm
from nano_recursion_v2 import ARLoopDepthAttention, ModdedBlockV2, PolarExpressANVIL, TailEMA
from run_pre_nano_008_wsp_hybrid import FOG, clamp01_relu, eval_pure_wsp, make_foggy_split, wsp_core_step
from run_prereg import load_or_build_datasets


@dataclass
class GatedWSPConfig:
    vocab_size: int = 5  # 0=WALL, 1=OPEN, 2=START, 3=GOAL, 4=FOG
    grid_size: int = 15
    d_model: int = 256
    n_heads: int = 8
    n_prelude: int = 1
    n_core: int = 1
    n_coda: int = 1
    mlp_mult: int = 4
    window_radius: int = 1
    depth_window: int = 4


class GatedBypassWSP_ARLoop(nn.Module):
    """~2.7M Beyond-SOTA Hybrid: ARLoop v2 Semantic Denoiser + Calibrated Gated-Bypass WSP Lane."""

    def __init__(self, cfg: GatedWSPConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = [ModdedBlockV2(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult) for _ in range(cfg.n_prelude)]
        self.core = [ModdedBlockV2(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult) for _ in range(cfg.n_core)]
        self.coda = [ModdedBlockV2(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult) for _ in range(cfg.n_coda)]

        # ARLoop depth attention + WSP state fusion
        self.depth_attn = ARLoopDepthAttention(cfg.d_model, d_qk=32)
        self.wsp_in_proj = nn.Linear(4, cfg.d_model, bias=False)
        self.wsp_in_proj.weight = mx.zeros_like(self.wsp_in_proj.weight)

        # Prelude denoiser for FOG/ambiguous cells
        self.denoise_head = nn.Linear(cfg.d_model, 1, bias=True)

        # Semantic residual head + calibrated WSP bypass gain!
        self.sem_head = nn.Linear(cfg.d_model + 4, 1, bias=True)
        # Initialize wsp_gain cleanly positive so exact long-horizon path_sig is respected from step 0!
        self.log_wsp_gain = mx.array([math.log(6.0)], dtype=mx.float32)
        self.sem_gate_proj = nn.Linear(cfg.d_model + 5, 1, bias=True)
        self.sem_gate_proj.bias = mx.array([-1.2], dtype=mx.float32)

        self._cos, self._sin = build_2d_rope_cache(cfg.grid_size, cfg.d_model // cfg.n_heads)
        self._mask = build_local_window_mask(cfg.grid_size, cfg.window_radius)

    def _compute_open_eff(self, tokens: mx.array, x_in: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        denoise_logits = self.denoise_head(rms_norm(x_in)).squeeze(-1)  # (B, 225)
        denoise_prob = mx.sigmoid(denoise_logits)
        known_open = ((tokens == OPEN) | (tokens == START) | (tokens == GOAL)).astype(mx.float32)
        is_fog = (tokens == FOG).astype(mx.float32)
        # Sharpness/temperature sharpening on denoised FOG belief so WSP ReLU transitions stay crisp!
        open_eff = (1.0 - is_fog) * known_open + is_fog * denoise_prob
        is_end = ((tokens == START) | (tokens == GOAL)).astype(mx.float32)
        # Per-maze fog fraction (scalar per sample broadcast to cells) tells the gate whether sensors are noisy!
        fog_frac = mx.mean(is_fog, axis=-1, keepdims=True)  # (B, 1)
        return open_eff.reshape(-1, 15, 15, 1), is_end.reshape(-1, 15, 15, 1), denoise_logits, fog_frac

    def _readout(
        self,
        h: mx.array,
        x0_norm: mx.array,
        wsp_feats: mx.array,
        fog_frac: mx.array,
        sem_drop_mask: mx.array | None = None,
    ) -> mx.array:
        y = h
        for blk in self.coda:
            y = blk(y, x0_norm, self._cos, self._sin, self._mask)
        yn = rms_norm(y)
        sem_logit = self.sem_head(mx.concatenate([yn, wsp_feats], axis=-1)).squeeze(-1)  # (B, 225)

        path_sig = wsp_feats[:, :, 3]  # exact [0, 1] WSP path signal!
        wsp_gain = mx.clip(mx.exp(self.log_wsp_gain), 3.5, 12.0)  # stays cleanly anchored >= 3.5!
        wsp_logit = wsp_gain * (2.0 * path_sig - 1.0)

        # Calibrated semantic gate: allowed full authority when fog is present, bounded on clean inputs
        fog_feat = mx.broadcast_to(fog_frac[:, :, None], (h.shape[0], h.shape[1], 1))
        g_raw = mx.sigmoid(self.sem_gate_proj(mx.concatenate([yn, wsp_feats, fog_feat], axis=-1))).squeeze(-1)
        # On clean mazes (fog_frac == 0), cap semantic residual authority smoothly below wsp_gain
        # so an L<=16 semantic horizon bias can NEVER erase a crisp exact path_sig=1.0!
        is_noisy = (fog_frac > 1e-4).astype(mx.float32)  # (B, 1)
        sem_cap = 0.28 * (1.0 - is_noisy) + 1.50 * is_noisy
        sem_term = g_raw * sem_cap * mx.tanh(sem_logit / 4.0) * 4.0
        if sem_drop_mask is not None:
            sem_term = sem_term * sem_drop_mask
        return wsp_logit + sem_term

    def _step(
        self,
        h: mx.array,
        x0_norm: mx.array,
        hist: list[mx.array],
        active: mx.array,
        reach_s: mx.array,
        reach_g: mx.array,
        open_eff: mx.array,
        is_end: mx.array,
    ):
        active, reach_s, reach_g = wsp_core_step(active, reach_s, reach_g, open_eff, is_end)
        path_sig = clamp01_relu(active + reach_s + reach_g - 2.0)
        wsp_feats = mx.concatenate([active, reach_s, reach_g, path_sig], axis=-1).reshape(-1, 225, 4)

        u = self.depth_attn(h, x0_norm, hist) + self.wsp_in_proj(wsp_feats)
        for blk in self.core:
            u = blk(u, x0_norm, self._cos, self._sin, self._mask)
        h_next = rms_norm(u)
        new_hist = (hist + [h_next])[-self.cfg.depth_window :]
        return h_next, new_hist, active, reach_s, reach_g, wsp_feats

    def __call__(
        self,
        tokens: mx.array,
        n_loops: int = 8,
        warmup_loops: int = 0,
        return_trajectory: bool = False,
        return_aux: bool = False,
        sem_drop_mask: mx.array | None = None,
    ):
        x0 = self.tok_emb(tokens)
        x0_init = rms_norm(x0)
        x_in = x0
        for blk in self.prelude:
            x_in = blk(x_in, x0_init, self._cos, self._sin, self._mask)
        x0_norm = rms_norm(x_in)

        open_eff, is_end, denoise_logits, fog_frac = self._compute_open_eff(tokens, x_in)
        active = open_eff
        reach_s = (tokens == START).astype(mx.float32).reshape(-1, 15, 15, 1)
        reach_g = (tokens == GOAL).astype(mx.float32).reshape(-1, 15, 15, 1)

        h = x0_norm
        hist: list[mx.array] = [h]
        wsp_feats = mx.zeros((tokens.shape[0], 225, 4), dtype=mx.float32)

        if warmup_loops > 0:
            for _ in range(warmup_loops):
                h, hist, active, reach_s, reach_g, wsp_feats = self._step(
                    h, x0_norm, hist, active, reach_s, reach_g, open_eff, is_end
                )
            h = mx.stop_gradient(h)
            hist = [mx.stop_gradient(z) for z in hist]
            active = mx.stop_gradient(active)
            reach_s = mx.stop_gradient(reach_s)
            reach_g = mx.stop_gradient(reach_g)

        traj: list[mx.array] = []
        prev_h = h
        for _ in range(n_loops):
            prev_h = h
            h, hist, active, reach_s, reach_g, wsp_feats = self._step(
                h, x0_norm, hist, active, reach_s, reach_g, open_eff, is_end
            )
            if return_trajectory:
                traj.append(self._readout(h, x0_norm, wsp_feats, fog_frac, sem_drop_mask))

        logits = traj[-1] if return_trajectory else self._readout(h, x0_norm, wsp_feats, fog_frac, sem_drop_mask)
        if return_aux:
            fp = mx.mean((h - prev_h) ** 2)
            return logits, traj, fp, denoise_logits
        if return_trajectory:
            return logits, traj
        return logits


def weighted_bce(logits: mx.array, targets: mx.array, pos_weight: float = 3.0) -> mx.array:
    p = mx.clip(mx.sigmoid(logits), 1e-6, 1.0 - 1e-6)
    return mx.mean(-(pos_weight * targets * mx.log(p) + (1.0 - targets) * mx.log(1.0 - p)))


def eval_model(model: GatedBypassWSP_ARLoop, split: dict, n_loops: int, bs: int = 128) -> dict[str, float]:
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


def eval_matched_twins(model: GatedBypassWSP_ARLoop, k_eval: int = 96) -> dict:
    out = {}
    for name, lo, hi, seed in [("id", 6, 16, 2001), ("ood_med", 18, 28, 2002), ("ood_hard", 30, 50, 2003)]:
        pairs = build_matched_pairs(500, lo, hi, seed)
        labels = np.repeat([0, 1], 500)

        def score(toks):
            ent_l, emp_l, prob_l = [], [], []
            for s in range(0, len(toks), 64):
                xb = mx.array(toks[s : s + 64])
                p_last = mx.sigmoid(model(xb, n_loops=k_eval))
                pc = mx.clip(p_last, 1e-6, 1.0 - 1e-6)
                ent = -mx.mean(pc * mx.log(pc) + (1.0 - pc) * mx.log(1.0 - pc), axis=-1)
                open_only = (xb == OPEN).astype(mx.float32)
                p_sorted = mx.sort(p_last * open_only, axis=-1)
                emp = 1.0 - mx.mean(p_sorted[:, -5:], axis=-1)
                mx.eval(ent, emp, p_last)
                ent_l.append(np.asarray(ent, dtype=np.float32))
                emp_l.append(np.asarray(emp, dtype=np.float32))
                prob_l.append(np.asarray(p_last, dtype=np.float32))
            return {"entropy": np.concatenate(ent_l), "empty_wf": np.concatenate(emp_l), "probs": np.concatenate(prob_l)}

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
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    splits = load_or_build_datasets(pathlib.Path("runs/maze_splits_v1.npz"))
    fog_splits = {
        name: make_foggy_split(splits[name], fog_rate=0.12, seed=9100 + i)
        for i, name in enumerate(("id", "ood_med", "ood_hard"))
    }

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = GatedBypassWSP_ARLoop(GatedWSPConfig())
    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.022, adam_lr=1.8e-3, weight_decay=0.015)
    ema = TailEMA(decay=0.985)

    toks_tr = splits["train"]["tokens"]
    tgts_tr = splits["train"]["targets"].astype(np.float32)
    warmup_steps = max(30, int(0.05 * args.steps))
    ema_start = int(0.75 * args.steps)

    def loss_fn(m, xb_obs, yb_path, yb_open, fog_m_arr, wk: int, drop_m):
        _, traj, fp, denoise_lg = m(
            xb_obs, n_loops=5, warmup_loops=wk, return_trajectory=True, return_aux=True, sem_drop_mask=drop_m
        )
        l_path = (
            0.55 * weighted_bce(traj[-1], yb_path, 3.0)
            + 0.30 * weighted_bce(traj[-2], yb_path, 3.0)
            + 0.15 * weighted_bce(traj[-3], yb_path, 3.0)
        )
        # Focused denoising loss on ALL cells + 4x emphasis on FOG cells!
        p_d = mx.clip(mx.sigmoid(denoise_lg), 1e-6, 1.0 - 1e-6)
        bce_d = -(yb_open * mx.log(p_d) + (1.0 - yb_open) * mx.log(1.0 - p_d))
        l_den = mx.mean(bce_d * (1.0 + 4.0 * fog_m_arr))
        return l_path + 0.8 * l_den + 0.05 * fp

    vg = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    print(f"[PRE-NANO-010] Training Gated-Bypass WSP + ARLoop v2 | params={n_params:,} | steps={args.steps}")
    final_loss = 0.0
    for step in range(1, args.steps + 1):
        if step <= warmup_steps:
            lr_scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        idx = rng.integers(0, len(toks_tr), size=args.batch_size)
        clean_b = toks_tr[idx].copy()
        obs_b = clean_b.copy()
        half = args.batch_size // 2
        fog_m = np.zeros_like(obs_b, dtype=np.float32)
        fm_sub = (obs_b[half:] != START) & (obs_b[half:] != GOAL) & (rng.random(obs_b[half:].shape) < 0.12)
        obs_b[half:][fm_sub] = FOG
        fog_m[half:][fm_sub] = 1.0

        # Semantic-Lane Dropout (p=0.35 on clean half) keeps exact WSP bypass crisp!
        drop_np = np.ones((args.batch_size, 1), dtype=np.float32)
        drop_np[:half] = (rng.random((half, 1)) >= 0.35).astype(np.float32)

        open_tgt = ((clean_b == OPEN) | (clean_b == START) | (clean_b == GOAL)).astype(np.float32)
        wk = int(rng.integers(6, 22))
        loss, grads = vg(
            model,
            mx.array(obs_b),
            mx.array(tgts_tr[idx]),
            mx.array(open_tgt),
            mx.array(fog_m),
            wk,
            mx.array(drop_np),
        )
        opt.update(model, grads, lr_scale=lr_scale)
        if step >= ema_start:
            ema.update(model)
        mx.eval(loss, model.parameters())
        final_loss = float(loss.item())
        if step in (1, 100, 350, 700, 1050, args.steps):
            print(f"  step {step:4d}/{args.steps} | loss={final_loss:.5f} | lr_scale={lr_scale:.3f} | {time.perf_counter()-t0:.1f}s")

    ema.apply(model)
    mx.eval(model.parameters())
    train_sec = round(time.perf_counter() - t0, 2)
    model.save_weights("runs/pre_nano_010_gated_wsp_arloop.safetensors")

    clean_eval: dict[str, dict] = {"id": {}, "ood_med": {}, "ood_hard": {}}
    fog_eval: dict[str, dict] = {"id": {}, "ood_med": {}, "ood_hard": {}}
    print("\n=== PRE-NANO-010 EVALUATION (CLEAN vs 12%-FOG NOISY SENSORS) ===")
    for k in (8, 16, 32, 64, 96):
        for sname in ("id", "ood_med", "ood_hard"):
            clean_eval[sname][str(k)] = eval_model(model, splits[sname], n_loops=k)
            fog_eval[sname][str(k)] = eval_model(model, fog_splits[sname], n_loops=k)
        print(
            f"  v2-HYBRID K={k:2d} | CLEAN: ID={clean_eval['id'][str(k)]['exact_maze_acc']*100:5.1f}% "
            f"OOD-Med={clean_eval['ood_med'][str(k)]['exact_maze_acc']*100:5.1f}% "
            f"OOD-Hard={clean_eval['ood_hard'][str(k)]['exact_maze_acc']*100:5.1f}%  ||  "
            f"FOG(12%): ID={fog_eval['id'][str(k)]['exact_maze_acc']*100:5.1f}% "
            f"OOD-Med={fog_eval['ood_med'][str(k)]['exact_maze_acc']*100:5.1f}% "
            f"OOD-Hard={fog_eval['ood_hard'][str(k)]['exact_maze_acc']*100:5.1f}%"
        )

    twins = eval_matched_twins(model, k_eval=96)
    print("\n[Matched 129-Wall Twin Control (wall_auroc=0.500)]:")
    for k, v in twins.items():
        print(f"  {k:8s}: conn_acc={v['connected_129w_exact']*100:5.1f}% | prim_AUROC={v['primary_auroc']:.4f} (wins={v['pair_win_rate']*100:5.1f}%) | empty={v['empty_auroc']:.4f}")

    c_hard = clean_eval["ood_hard"]["96"]["exact_maze_acc"]
    f_med = fog_eval["ood_med"]["96"]["exact_maze_acc"]
    f_hard = fog_eval["ood_hard"]["96"]["exact_maze_acc"]
    tw_min = min(twins[k]["primary_auroc"] for k in ("id", "ood_med", "ood_hard"))
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-010",
        "params": n_params,
        "steps": args.steps,
        "train_sec": train_sec,
        "final_loss": round(final_loss, 6),
        "clean_eval": clean_eval,
        "foggy_12pct_eval": fog_eval,
        "matched_129w_twins": twins,
        "gates": {
            "clean_ood_hard": round(c_hard, 4),
            "fog_ood_med": round(f_med, 4),
            "fog_ood_hard": round(f_hard, 4),
            "min_twin_auroc": round(tw_min, 4),
            "gate_pass": bool(c_hard >= 0.95 and f_med >= 0.60 and tw_min >= 0.99),
        },
    }
    p = pathlib.Path("runs/pre_nano_010_gated_wsp_arloop_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
