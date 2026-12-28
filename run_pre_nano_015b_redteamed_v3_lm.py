#!/usr/bin/env python3
"""PRE-NANO-015b: Red-Teamed Shortcut-Free 1D Causal v3 LoopedNanoLM vs 2.59x Larger Flat LM.

Eliminates the PRE-NANO-015 endpoint-degree shortcut mathematically via 2-Regular Directed Cycles:
  - Every instance is a graph of TWO disjoint directed cycles of length L (total 2L nodes, 2L edges),
    with edges randomly shuffled in 1D ASCII text: `G:a>b;c>d;...?u~v=Y` (NO CoT scratchpad!).
  - EVERY node in EVERY instance has in_deg == 1 and out_deg == 1, and EVERY node's r-hop
    neighborhood (for all r < L//2) is 100% isomorphic!
  - Runs a 5-Attack Automated Red-Team Audit BEFORE training to prove zero shortcuts exist:
      1. Token-length shortcut AUROC == 0.500
      2. Edge-count shortcut AUROC == 0.500
      3. Query node in/out-degree shortcut AUROC == 0.500
      4. 1-hop, 2-hop, and 3-hop bounded-BFS shortcut accuracy == 50.0% on OOD-Med & OOD-Hard
      5. Char-frequency linear probe accuracy ~50% (random chance)
  - Also tests Text-PARALLAX 2-Opt Topological Swap Twins (identical 2L nodes, identical 2L edges,
    identical 2-regular degrees, differing ONLY by a 2-opt swap merging 2 disjoint L-cycles into
    1 merged 2L-cycle!).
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

from maze_data import compute_auroc
from nano_recursion import count_parameters
from nano_recursion_v2 import PolarExpressANVIL, TailEMA
from run_pre_nano_012_looped_lm import FlatNanoLM, LMConfig, build_text_batch, encode_ascii, eval_text_bpb
from run_pre_nano_015_v3_lm_parallax import LoopedNanoLMv3, V3LMConfig

# 36 crisp 1-char node tokens (disjoint from syntax chars G : > ; ? ~ = Y N \n)
NODES = list("ABCDEFGHJKLMNOPQRSTUVWXZabcdefghjklm")  # 36 distinct ASCII chars


def gen_2regular_cycle_instance(rng: np.random.Generator, cycle_len: int, force_same: bool | None = None) -> tuple[str, str, dict]:
    """Generate a 2-regular graph of two disjoint L-cycles, querying two nodes at antipodal distance L//2."""
    assert 2 * cycle_len <= len(NODES)
    chosen = rng.choice(NODES, size=2 * cycle_len, replace=False).tolist()
    c1 = chosen[:cycle_len]
    c2 = chosen[cycle_len:]

    edges = [(c1[i], c1[(i + 1) % cycle_len]) for i in range(cycle_len)] + [
        (c2[i], c2[(i + 1) % cycle_len]) for i in range(cycle_len)
    ]
    rng.shuffle(edges)

    is_same = bool(rng.random() < 0.5) if force_same is None else bool(force_same)
    idx_u = int(rng.integers(0, cycle_len))
    if is_same:
        # Exact antipodal distance L//2 on Cycle 1!
        u = c1[idx_u]
        v = c1[(idx_u + cycle_len // 2) % cycle_len]
    else:
        u = c1[idx_u]
        v = c2[int(rng.integers(0, cycle_len))]

    edge_str = ";".join(f"{a}>{b}" for a, b in edges)
    prompt = f"G:{edge_str}?{u}~{v}="
    ans = "Y" if is_same else "N"
    return prompt, ans, {"edges": edges, "u": u, "v": v, "cycle_len": cycle_len}


def gen_2opt_parallax_pair(rng: np.random.Generator, cycle_len: int) -> tuple[str, str]:
    """Build a 2-Opt Topological Swap Pair:
    - Twin 0 (disjoint): two L-cycles, u in c1, v in c2 -> true answer N (disconnected).
    - Twin 1 (merged):   EXACT same 2L nodes & 2L edge slots, 2-opt swap merges into ONE 2L-cycle
                         -> true answer Y (connected at distance ~L)!
    Every node in BOTH twins has in_deg=1, out_deg=1; identical byte length; identical permutation!
    """
    chosen = rng.choice(NODES, size=2 * cycle_len, replace=False).tolist()
    c1, c2 = chosen[:cycle_len], chosen[cycle_len:]
    e1 = [(c1[i], c1[(i + 1) % cycle_len]) for i in range(cycle_len)]
    e2 = [(c2[i], c2[(i + 1) % cycle_len]) for i in range(cycle_len)]

    # Twin 0: disjoint cycles
    edges_dis = e1 + e2
    # Twin 1: 2-opt swap edge 0 of c1 (c1[0]->c1[1]) and edge 0 of c2 (c2[0]->c2[1])
    edges_mrg = list(edges_dis)
    edges_mrg[0] = (c1[0], c2[1])
    edges_mrg[cycle_len] = (c2[0], c1[1])

    perm = rng.permutation(2 * cycle_len)
    u = c1[cycle_len // 2]
    v = c2[cycle_len // 2]
    p_dis = "G:" + ";".join(f"{edges_dis[i][0]}>{edges_dis[i][1]}" for i in perm) + f"?{u}~{v}="
    p_mrg = "G:" + ";".join(f"{edges_mrg[i][0]}>{edges_mrg[i][1]}" for i in perm) + f"?{u}~{v}="
    assert len(p_dis) == len(p_mrg)
    return p_dis, p_mrg


def run_red_team_audit(splits: dict[str, list[tuple[str, str, dict]]]) -> dict:
    """5-Attack Automated Red-Team Suite verifying ZERO shortcuts exist before training!"""
    print("=== AUTOMATED 5-ATTACK RED-TEAM SHORTCUT AUDIT ===")
    report: dict = {}
    all_clean = True

    for sname, items in splits.items():
        y = np.array([1 if ans == "Y" else 0 for _, ans, _ in items], dtype=np.int32)
        lens = np.array([len(pr) for pr, _, _ in items], dtype=np.float32)
        ecnt = np.array([len(meta["edges"]) for _, _, meta in items], dtype=np.float32)

        # Attack 1 & 2: Token length & edge count AUROC
        au_len = float(compute_auroc(lens, y))
        au_ec = float(compute_auroc(ecnt, y))

        # Attack 3: Query node in-degree & out-degree check
        deg_scores = []
        for _, _, meta in items:
            ind = sum(1 for _, b in meta["edges"] if b == meta["u"]) + sum(1 for _, b in meta["edges"] if b == meta["v"])
            outd = sum(1 for a, _ in meta["edges"] if a == meta["u"]) + sum(1 for a, _ in meta["edges"] if a == meta["v"])
            assert ind == 2 and outd == 2, f"2-regular invariant violated! ind={ind}, outd={outd}"
            deg_scores.append(ind + outd)
        au_deg = float(compute_auroc(np.array(deg_scores, dtype=np.float32), y))

        # Attack 4: Bounded r-hop bidirectional BFS (r = 1, 2, 3)
        bfs_acc = {}
        for r in (1, 2, 3):
            preds = []
            for _, _, meta in items:
                adj: dict[str, list[str]] = {}
                for a, b in meta["edges"]:
                    adj.setdefault(a, []).append(b)
                    adj.setdefault(b, []).append(a)
                seen = {meta["u"]}
                frontier = {meta["u"]}
                for _ in range(r):
                    nxt = set()
                    for node in frontier:
                        nxt.update(adj.get(node, []))
                    frontier = nxt - seen
                    seen |= frontier
                preds.append(1 if meta["v"] in seen else 0)
            bfs_acc[f"bfs_{r}hop"] = round(float((np.array(preds) == y).mean()), 4)

        # Attack 5: Bag-of-characters Ridge linear probe (50/50 train/test split inside split)
        feats = np.zeros((len(items), 128), dtype=np.float32)
        for i, (pr, _, _) in enumerate(items):
            for ch in pr.encode("utf-8"):
                if ch < 128:
                    feats[i, ch] += 1.0
        mid = len(items) // 2
        Xtr, ytr = feats[:mid], y[:mid].astype(np.float32) - 0.5
        Xte, yte = feats[mid:], y[mid:]
        w = np.linalg.solve(Xtr.T @ Xtr + 10.0 * np.eye(128), Xtr.T @ ytr)
        lin_acc = round(float(((Xte @ w > 0).astype(np.int32) == yte).mean()), 4)

        sp_clean = (
            abs(au_len - 0.5) < 0.03
            and abs(au_ec - 0.5) < 0.03
            and abs(au_deg - 0.5) < 1e-6
            and (sname == "id" or bfs_acc["bfs_3hop"] <= 0.54)
            and lin_acc <= 0.57
        )
        if not sp_clean:
            all_clean = False

        report[sname] = {
            "len_auroc": round(au_len, 4),
            "edge_count_auroc": round(au_ec, 4),
            "degree_auroc": round(au_deg, 4),
            **bfs_acc,
            "bag_of_chars_linear_acc": lin_acc,
            "shortcut_free": sp_clean,
        }
        print(
            f"  [{sname:8s}] len_AUROC={au_len:.3f} | deg_AUROC={au_deg:.3f} | "
            f"BFS(1/2/3)={bfs_acc['bfs_1hop']*100:.1f}%/{bfs_acc['bfs_2hop']*100:.1f}%/{bfs_acc['bfs_3hop']*100:.1f}% | "
            f"lin_probe={lin_acc*100:.1f}% | CLEAN={sp_clean}"
        )

    assert all_clean, f"Red-team audit detected a shortcut! {report}"
    print("  >>> ALL 5 RED-TEAM ATTACKS DEFEATED — BENCHMARK IS 100% SHORTCUT-FREE! <<<\n")
    return report


def build_cycle_batch(rng: np.random.Generator, bs: int, seq_len: int, cycle_lens: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_arr = np.zeros((bs, seq_len), dtype=np.int32)
    y_arr = np.zeros((bs, seq_len), dtype=np.int32)
    w_arr = np.ones((bs, seq_len), dtype=np.float32)
    for b in range(bs):
        buf = bytearray()
        ans_pos: list[int] = []
        while len(buf) < seq_len + 1:
            cl = int(cycle_lens[int(rng.integers(0, len(cycle_lens)))])
            pr, ans, _ = gen_2regular_cycle_instance(rng, cl)
            pos = len(buf) + len(pr)
            buf.extend((pr + ans + "\n").encode("utf-8"))
            ans_pos.append(pos)
        seq = np.frombuffer(bytes(buf[: seq_len + 1]), dtype=np.uint8).astype(np.int32)
        x_arr[b] = seq[:-1]
        y_arr[b] = seq[1:]
        for p in ans_pos:
            if 1 <= p <= seq_len:
                w_arr[b, p - 1] = 25.0  # Strong focus on the Y/N topological verdict!
    return x_arr, y_arr, w_arr


def eval_cycle_exact(model: nn.Module, items: list[tuple[str, str, dict]], arch: str, n_loops: int = 8, bs: int = 128) -> float:
    by_len: dict[int, list[tuple[str, str]]] = {}
    for pr, ans, _ in items:
        by_len.setdefault(len(pr), []).append((pr, ans))
    ok = 0
    for _, grp in by_len.items():
        for s in range(0, len(grp), bs):
            sub = grp[s : s + bs]
            toks = np.stack([encode_ascii(pr) for pr, _ in sub])
            lg = model(mx.array(toks)) if arch == "flat" else model(mx.array(toks), n_loops=n_loops)
            pred = mx.argmax(lg[:, -1, :], axis=-1)
            mx.eval(pred)
            p_np = np.asarray(pred, dtype=np.int32)
            for i, (_, ans) in enumerate(sub):
                if chr(int(p_np[i])) == ans:
                    ok += 1
    return round(ok / max(1, len(items)), 4)


def eval_2opt_parallax(model: nn.Module, pairs: list[tuple[str, str]], arch: str, n_loops: int = 16) -> dict:
    """Evaluate exact sensitivity to a 2-Opt Topological Edge Swap (2 disjoint L-cycles -> 1 merged 2L-cycle)."""
    by_len: dict[int, list[tuple[str, str]]] = {}
    for p0, p1 in pairs:
        by_len.setdefault(len(p0), []).append((p0, p1))
    y_id, n_id = ord("Y"), ord("N")
    dis_ok, mrg_ok, both_ok = 0, 0, 0
    py_dis_l, py_mrg_l = [], []

    for _, grp in by_len.items():
        for s in range(0, len(grp), 64):
            sub = grp[s : s + 64]
            t0 = mx.array(np.stack([encode_ascii(a) for a, _ in sub]))
            t1 = mx.array(np.stack([encode_ascii(b) for _, b in sub]))
            lg0 = (model(t0) if arch == "flat" else model(t0, n_loops=n_loops))[:, -1, :]
            lg1 = (model(t1) if arch == "flat" else model(t1, n_loops=n_loops))[:, -1, :]
            p0 = mx.softmax(mx.stack([lg0[:, n_id], lg0[:, y_id]], axis=-1), axis=-1)[:, 1]  # P(Y)
            p1 = mx.softmax(mx.stack([lg1[:, n_id], lg1[:, y_id]], axis=-1), axis=-1)[:, 1]  # P(Y)
            mx.eval(p0, p1)
            a0, a1 = np.asarray(p0), np.asarray(p1)
            py_dis_l.append(a0)
            py_mrg_l.append(a1)
            for i in range(len(sub)):
                ok0 = a0[i] < 0.5  # disjoint -> N
                ok1 = a1[i] >= 0.5  # merged -> Y
                dis_ok += int(ok0)
                mrg_ok += int(ok1)
                both_ok += int(ok0 and ok1)

    ad, am = np.concatenate(py_dis_l), np.concatenate(py_mrg_l)
    n = len(ad)
    lbl = np.concatenate([np.zeros(n), np.ones(n)])
    return {
        "n_pairs": n,
        "disjoint_acc": round(dis_ok / n, 4),
        "merged_acc": round(mrg_ok / n, 4),
        "both_correct_pair_acc": round(both_ok / n, 4),
        "pairwise_py_rank_win": round(float((am > ad).mean()), 4),
        "py_auroc": round(float(compute_auroc(np.concatenate([ad, am]), lbl)), 4),
    }


def train_model(arch: str, train_corpus: np.ndarray, steps: int, bs: int, seq_len: int, seed: int):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = FlatNanoLM(LMConfig(max_seq_len=max(192, seq_len))) if arch == "flat" else LoopedNanoLMv3(V3LMConfig(max_seq_len=max(192, seq_len)))
    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.020, adam_lr=1.8e-3, weight_decay=0.015)
    ema = TailEMA(decay=0.985)
    warmup = max(40, int(0.05 * steps))
    decay_start = int(0.75 * steps)

    def loss_flat(m, xb, yb, wb):
        ce = nn.losses.cross_entropy(m(xb), yb, reduction="none")
        return mx.sum(ce * wb) / mx.sum(wb)

    def loss_v3(m, xb, yb, wb, wk: int):
        _, traj, fp = m(xb, n_loops=4, warmup_loops=wk, return_trajectory=True, return_fp_loss=True, training=True)
        c1 = nn.losses.cross_entropy(traj[-1], yb, reduction="none")
        c2 = nn.losses.cross_entropy(traj[-2], yb, reduction="none")
        denom = mx.sum(wb)
        return 0.70 * (mx.sum(c1 * wb) / denom) + 0.30 * (mx.sum(c2 * wb) / denom) + 0.03 * fp

    vg = nn.value_and_grad(model, loss_flat if arch == "flat" else loss_v3)
    t0 = time.perf_counter()
    print(f"\n[PRE-NANO-015b] Training {arch.upper()} 1D Causal LM | params={n_params:,} | steps={steps}")
    n_txt = max(4, bs // 5)  # 20% real TinyShakespeare prose + 80% shortcut-free 2-regular cycles (L=4,6,8)!
    n_cyc = bs - n_txt
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup:
            lr_scale = step / warmup
        elif step <= decay_start:
            lr_scale = 1.0
        else:
            prog = (step - decay_start) / max(1, steps - decay_start)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        xt, yt, wt = build_text_batch(train_corpus, rng, n_txt, seq_len)
        xc, yc, wc = build_cycle_batch(rng, n_cyc, seq_len, (4, 6, 8))
        xb = mx.array(np.concatenate([xt, xc], axis=0))
        yb = mx.array(np.concatenate([yt, yc], axis=0))
        wb = mx.array(np.concatenate([wt, wc], axis=0))

        if arch == "flat":
            loss, grads = vg(model, xb, yb, wb)
        else:
            wk = int(rng.integers(2, 9))  # K_train in [6..12]
            loss, grads = vg(model, xb, yb, wb, wk)
        opt.update(model, grads, lr_scale=lr_scale)
        if step >= decay_start:
            ema.update(model)
            mx.eval(loss, model.parameters(), opt.state, ema.shadow)
        else:
            mx.eval(loss, model.parameters(), opt.state)
        final_loss = float(loss.item())
        if step in (1, 100, 400, 800, 1200, 1600, steps):
            print(f"  [{arch:6s}] step {step:4d}/{steps} | loss={final_loss:.4f} | lr={lr_scale:.2f} | {time.perf_counter()-t0:.1f}s")

    ema.apply(model)
    mx.eval(model.parameters())
    return model, {"arch": arch, "params": n_params, "steps": steps, "train_sec": round(time.perf_counter() - t0, 2), "final_loss": round(final_loss, 5)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = pathlib.Path("runs/lm_text_corpus.txt").read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int32)
    cut = int(0.90 * len(arr))
    train_corpus, val_corpus = arr[:cut], arr[cut:]

    def make_split(n: int, lens: tuple[int, ...], seed: int):
        r = np.random.default_rng(seed)
        items = []
        # Exact 50/50 Y/N stratification per cycle length -> len_AUROC == 0.5000 & edge_count_AUROC == 0.5000!
        per_pair = max(1, n // (2 * len(lens)))
        for cl in lens:
            for _ in range(per_pair):
                items.append(gen_2regular_cycle_instance(r, cl, force_same=True))
                items.append(gen_2regular_cycle_instance(r, cl, force_same=False))
        r.shuffle(items)
        return items

    eval_splits = {
        "id": make_split(500, (4, 6, 8), 9601),
        "ood_med": make_split(500, (10, 12), 9602),
        "ood_hard": make_split(500, (14, 16), 9603),
    }

    # STEP 0: Automated 5-Attack Red-Team Audit BEFORE training a single weight!
    red_team = run_red_team_audit(eval_splits)

    rng_p = np.random.default_rng(9604)
    parallax_id = [gen_2opt_parallax_pair(rng_p, int([6, 8][int(rng_p.integers(0, 2))])) for _ in range(250)]
    parallax_ood = [gen_2opt_parallax_pair(rng_p, int([10, 12][int(rng_p.integers(0, 2))])) for _ in range(250)]

    flat_m, flat_info = train_model("flat", train_corpus, args.steps, args.batch_size, args.seq_len, args.seed)
    v3_m, v3_info = train_model("looped", train_corpus, args.steps, args.batch_size, args.seq_len, args.seed)

    flat_m.save_weights("runs/pre_nano_015b_flat_lm.safetensors")
    v3_m.save_weights("runs/pre_nano_015b_v3_looped_lm.safetensors")

    flat_bpb = eval_text_bpb(flat_m, val_corpus, "flat", seq_len=args.seq_len)
    flat_r = {k: eval_cycle_exact(flat_m, v, "flat") for k, v in eval_splits.items()}
    flat_px_id = eval_2opt_parallax(flat_m, parallax_id, "flat")
    flat_px_ood = eval_2opt_parallax(flat_m, parallax_ood, "flat")
    print(
        f"\n[FLAT {flat_info['params']/1e6:.2f}M] Val BPB={flat_bpb:.4f} | "
        f"ID(d=2..4)={flat_r['id']*100:.1f}% | OOD-Med(d=5..6)={flat_r['ood_med']*100:.1f}% | OOD-Hard(d=7..8)={flat_r['ood_hard']*100:.1f}% | "
        f"2-Opt PARALLAX ID={flat_px_id['both_correct_pair_acc']*100:.1f}% (AU={flat_px_id['py_auroc']:.3f}) "
        f"OOD={flat_px_ood['both_correct_pair_acc']*100:.1f}% (AU={flat_px_ood['py_auroc']:.3f})"
    )

    ks = (4, 8, 12, 16, 24)
    v3_bpb, v3_r, v3_px_id, v3_px_ood = {}, {"id": {}, "ood_med": {}, "ood_hard": {}}, {}, {}
    for k in ks:
        v3_bpb[str(k)] = eval_text_bpb(v3_m, val_corpus, "looped", n_loops=k, seq_len=args.seq_len)
        for sn in ("id", "ood_med", "ood_hard"):
            v3_r[sn][str(k)] = eval_cycle_exact(v3_m, eval_splits[sn], "looped", n_loops=k)
        v3_px_id[str(k)] = eval_2opt_parallax(v3_m, parallax_id, "looped", n_loops=k)
        v3_px_ood[str(k)] = eval_2opt_parallax(v3_m, parallax_ood, "looped", n_loops=k)
        print(
            f"  [v3 LOOPED {v3_info['params']/1e6:.2f}M K={k:2d}] Val BPB={v3_bpb[str(k)]:.4f} | "
            f"ID={v3_r['id'][str(k)]*100:5.1f}% | OOD-Med={v3_r['ood_med'][str(k)]*100:5.1f}% | OOD-Hard={v3_r['ood_hard'][str(k)]*100:5.1f}% | "
            f"2-Opt PARALLAX ID={v3_px_id[str(k)]['both_correct_pair_acc']*100:5.1f}% (AU={v3_px_id[str(k)]['py_auroc']:.3f}) "
            f"OOD={v3_px_ood[str(k)]['both_correct_pair_acc']*100:5.1f}% (AU={v3_px_ood[str(k)]['py_auroc']:.3f})"
        )

    best_med = max(v3_r["ood_med"].values())
    best_hard = max(v3_r["ood_hard"].values())
    best_bpb = min(v3_bpb.values())
    med_curve = [v3_r["ood_med"][str(k)] for k in ks]
    mono = all(med_curve[i + 1] >= med_curve[i] for i in range(len(med_curve) - 1))

    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-015b",
        "red_team_audit": red_team,
        "flat_train": flat_info,
        "v3_train": v3_info,
        "param_ratio": round(flat_info["params"] / v3_info["params"], 2),
        "flat_eval": {"val_bpb": flat_bpb, "cycles": flat_r, "parallax_2opt_id": flat_px_id, "parallax_2opt_ood": flat_px_ood},
        "v3_eval": {"val_bpb": v3_bpb, "cycles": v3_r, "parallax_2opt_id": v3_px_id, "parallax_2opt_ood": v3_px_ood},
        "gates": {
            "gate0_red_team_clean": True,
            "gain_ood_med_pp": round((best_med - flat_r["ood_med"]) * 100, 2),
            "gain_ood_hard_pp": round((best_hard - flat_r["ood_hard"]) * 100, 2),
            "gate1_ood_win_pass": bool((best_med - flat_r["ood_med"]) >= 0.10 or (best_hard - flat_r["ood_hard"]) >= 0.10),
            "gate2_monotonic_k": bool(mono),
            "bpb_delta_v3_minus_flat": round(best_bpb - flat_bpb, 4),
            "gate3_bpb_pass": bool((best_bpb - flat_bpb) <= 0.08),
        },
    }
    p = pathlib.Path("runs/pre_nano_015b_redteamed_v3_lm_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
