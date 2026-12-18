# -*- coding: utf-8 -*-
"""一键运行脱敏演示脚本：
1. 生成纯合成高速公路网及普通日/节假日车流数据（含方向分化与右偏传播滞后）；
2. 训练并对比 4 个模型（SimpleLinear / UndirectedGCN / DirectedGNN-NoKernel / PT-HMP-OD-Demo）；
3. 评测普通日、模拟节假日、30% 站点掉线与 30% 无告警过报 2 倍四类场景；
4. 自动生成 3 张高清对比图保存到 assets/，供 README 直接展示。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_simple import SimpleHighwayODGNN, build_right_skewed_kernel
from baselines_simple import SimpleLinearOD, UndirectedSTGCNDemo

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def build_synthetic_corridor(seed: int = 42):
    """构造脱敏合成双向高速公路网：5 入口 + 6 中间门架 + 5 出口 = 16 节点，20 条边界 OD。"""
    rng = np.random.default_rng(seed)
    n_in, n_mid, n_ex = 5, 6, 5
    n_nodes = n_in + n_mid + n_ex

    w_up = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    edges = [
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
        (5, 6), (6, 7), (7, 10), (8, 9), (9, 10),
        (5, 11), (6, 12), (7, 13), (9, 14), (10, 15),
        (11, 12), (12, 13), (13, 14), (14, 15),
    ]
    for u, v in edges:
        tau = float(rng.uniform(3.0, 9.0))
        w_up[v, u] = np.exp(-tau / 5.0)
    w_down = w_up.T.copy()

    # 构造对照用的无向邻接矩阵（额外混连模拟的对向位置节点，体现跨向串扰）
    w_undir = np.maximum(w_up, w_down) + np.eye(n_nodes, dtype=np.float32)
    for u, v in [(0, 4), (1, 3), (5, 9), (6, 8), (11, 15), (12, 14)]:
        w_undir[u, v] = w_undir[v, u] = 0.8

    def row_norm(mat: np.ndarray) -> np.ndarray:
        s = mat.sum(axis=1, keepdims=True)
        return np.divide(mat, s, out=np.zeros_like(mat), where=s > 1e-6)

    od_orig, od_exit, tau0 = [], [], []
    for i in range(n_in):
        for j in range(n_ex):
            if i == j:
                continue
            od_orig.append(i)
            od_exit.append(n_in + n_mid + j)
            tau0.append(8.0 + 4.5 * abs(i - j) + float(rng.uniform(0.0, 2.0)))

    return {
        "n_nodes": n_nodes,
        "n_exits": n_ex,
        "n_od": len(od_orig),
        "od_orig_idx": torch.tensor(od_orig),
        "od_exit_idx": torch.tensor(od_exit),
        "free_flow_min": torch.tensor(tau0, dtype=torch.float32),
        "p_up": torch.tensor(row_norm(w_up)),
        "p_down": torch.tensor(row_norm(w_down)),
        "adj_undir": torch.tensor(row_norm(w_undir)),
    }


def generate_synthetic_samples(topo: dict, n_samples: int = 960, seed: int = 2026):
    """生成物理因果一致的合成高速样本：
    - 历史到达 OD 仅反映较早时段（受 15-30 分钟清分滞后影响，尚未看到最新一波来车）；
    - 最新 2 小时路侧 5 分钟断面实时捕捉到了在途波前与双方向分化；
    - 未来 4 步到达 OD 严格由上游实时波前经右偏行车时间核传播生成。
    """
    rng = np.random.default_rng(seed)
    N, E = topo["n_nodes"], topo["n_od"]
    T_od, T_sec, H = 8, 24, 4

    kernel = build_right_skewed_kernel(topo["free_flow_min"], n_hist_steps=T_sec, n_horizon=H).numpy()
    od_orig = topo["od_orig_idx"].numpy()

    od_hist = np.zeros((n_samples, T_od, E), dtype=np.float32)
    sec_flow = np.zeros((n_samples, T_sec, N), dtype=np.float32)
    sec_mask = np.ones((n_samples, T_sec, N), dtype=np.float32)
    is_hol = np.zeros((n_samples, 1), dtype=np.float32)
    y_true = np.zeros((n_samples, E, H), dtype=np.float32)

    base_share = rng.uniform(0.7, 1.3, size=(E,)).astype(np.float32)
    dir_a = np.array([0, 1, 2, 5, 6, 7, 11, 12, 13])
    dir_b = np.array([3, 4, 8, 9, 10, 14, 15])

    for s in range(n_samples):
        hol = 1.0 if (s % 4 == 0) else 0.0
        is_hol[s, 0] = hol
        phase = float(rng.uniform(0.0, 2 * np.pi))
        t_grid = np.linspace(0.0, 2.4, T_sec)

        # 较早时段的背景车流（已反映在滞后的历史 OD 中）
        bg_level = float(rng.uniform(8.5, 11.5))
        hist_trend = bg_level * (1.0 + 0.25 * np.sin(phase + np.linspace(-1.6, -0.3, T_od)))
        od_hist[s] = np.maximum(
            hist_trend[:, None] * base_share[None, :] * 0.65 + rng.normal(0.0, 0.6, size=(T_od, E)),
            0.5,
        )

        # 实时 5 分钟断面：前半段衔接背景，后半段出现节假日定向来车波峰（历史 OD 尚未收到）
        ramp = 1.0 / (1.0 + np.exp(-3.5 * (t_grid - 1.1)))  # (T_sec,)
        node_surge = np.ones(N, dtype=np.float32)
        if hol > 0.5:
            node_surge[dir_a] = float(rng.uniform(1.8, 2.5))
            node_surge[dir_b] = float(rng.uniform(0.75, 1.0))
        else:
            node_surge[dir_a] = float(rng.uniform(0.9, 1.2))
            node_surge[dir_b] = float(rng.uniform(0.9, 1.2))

        pulse_center = float(rng.uniform(1.2, 2.1))
        pulse = np.exp(-((t_grid - pulse_center) / 0.35) ** 2)  # 局部在途车流波包
        raw_sec = bg_level * (1.0 + (node_surge[None, :] - 1.0) * ramp[:, None])
        raw_sec = raw_sec + (6.0 * hol + 2.5) * pulse[:, None] * node_surge[None, :]
        raw_sec = np.maximum(raw_sec + rng.normal(0.0, 0.7, size=(T_sec, N)), 0.5)

        sec_flow[s] = (raw_sec - 10.0) / 3.0

        # 未来到达 OD = 历史背景惯性 + 上游实时波前经右偏行车时间核传播到达
        orig_series = raw_sec[:, od_orig]
        propagated = np.einsum("eht,te->eh", kernel, orig_series) * 0.72 * base_share[:, None]
        bg_tail = bg_level * 0.22 * base_share[:, None] * np.ones((1, H), dtype=np.float32)
        y_true[s] = np.maximum(propagated + bg_tail + rng.normal(0.0, 0.55, size=(E, H)), 0.3)

    return (
        torch.tensor(od_hist),
        torch.tensor(sec_flow),
        torch.tensor(sec_mask),
        torch.tensor(is_hol),
        torch.tensor(y_true),
    )


def wmape(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float((pred - target).abs().sum().item() / (target.abs().sum().item() + 1e-6) * 100.0)


def train_model(name: str, model: nn.Module, data: tuple, n_nodes: int, device: torch.device, epochs: int = 45):
    torch.manual_seed(42)
    od_hist, sec_flow, sec_mask, is_hol, y_true = [x.to(device) for x in data]
    n_tr = int(len(y_true) * 0.75)

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    bs = 64
    val_curve = []

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            m_b = sec_mask[idx].clone()
            drop = (torch.rand(len(idx), 1, n_nodes, device=device) < 0.15)
            m_b = m_b.masked_fill(drop, 0.0)

            pred = model(od_hist[idx], sec_flow[idx], m_b, is_hol[idx])
            w = torch.where(is_hol[idx, 0] > 0.5, 1.6, 1.0)[:, None, None]
            loss = ((pred - y_true[idx]).abs() * w).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pv = model(od_hist[n_tr:], sec_flow[n_tr:], sec_mask[n_tr:], is_hol[n_tr:])
            val_curve.append(wmape(pv, y_true[n_tr:]))

    model.eval()
    with torch.no_grad():
        y_val = y_true[n_tr:]
        hol_m = (is_hol[n_tr:, 0] > 0.5)
        pred_clean = model(od_hist[n_tr:], sec_flow[n_tr:], sec_mask[n_tr:], is_hol[n_tr:])

        # 30% 显式掉线测试
        m_out = sec_mask[n_tr:].clone()
        m_out[:, :, ::3] = 0.0
        pred_out = model(od_hist[n_tr:], sec_flow[n_tr:], m_out, is_hol[n_tr:])

        # 30% 无告警过报 2 倍异常测试（掩码仍为 1）
        f_bad = sec_flow[n_tr:].clone()
        f_bad[:, :, ::3] = f_bad[:, :, ::3] * 2.0 + 3.0
        pred_bad = model(od_hist[n_tr:], f_bad, sec_mask[n_tr:], is_hol[n_tr:])

        # 预热后测单次前向推理耗时
        _ = model(od_hist[n_tr : n_tr + 1], sec_flow[n_tr : n_tr + 1], sec_mask[n_tr : n_tr + 1], is_hol[n_tr : n_tr + 1])
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(od_hist[n_tr : n_tr + 1], sec_flow[n_tr : n_tr + 1], sec_mask[n_tr : n_tr + 1], is_hol[n_tr : n_tr + 1])
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "name": name,
        "params": n_params,
        "ord_wmape": wmape(pred_clean[~hol_m], y_val[~hol_m]),
        "hol_wmape": wmape(pred_clean[hol_m], y_val[hol_m]),
        "outage_wmape": wmape(pred_out[hol_m], y_val[hol_m]),
        "fault2x_wmape": wmape(pred_bad[hol_m], y_val[hol_m]),
        "lat_ms": lat_ms,
        "val_curve": val_curve,
        "pred_clean": pred_clean.cpu().numpy(),
        "y_val": y_val.cpu().numpy(),
        "hol_mask": hol_m.cpu().numpy(),
    }


def plot_fig1_synthetic_pattern():
    """图 1：合成路网的普通日波动包络 vs 模拟节假日双方向分化曲线。"""
    rng = np.random.default_rng(7)
    t = np.arange(72)
    base = 120 + 95 * np.sin((t - 10) * np.pi / 48).clip(min=-0.2) + 45 * np.exp(-((t - 48) / 10.0) ** 2)
    ord_days = np.array([base * rng.uniform(0.90, 1.10) + rng.normal(0, 6.0, size=72) for _ in range(20)])
    med = np.median(ord_days, axis=0)
    mad = 1.4826 * np.median(np.abs(ord_days - med[None, :]), axis=0)
    lo, hi = np.maximum(med - 2 * mad, 0), med + 2 * mad

    hol_ret = base * 1.72 + 75 * np.exp(-((t - 44) / 8.5) ** 2) + rng.normal(0, 7.0, size=72)
    hol_out = base * 0.92 + rng.normal(0, 5.5, size=72)

    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    for i in range(8):
        ax.plot(t, ord_days[i], color="#9AA8B8", lw=0.7, alpha=0.35, label="Ordinary days (synthetic)" if i == 0 else None)
    ax.fill_between(t, lo, hi, color="#F8CBAD", alpha=0.45, label=r"Normal band ($\mathrm{Median}\pm 2\cdot\mathrm{MAD}$)")
    ax.plot(t, med, color="#2E7D32", lw=2.1, label="Ordinary median")
    ax.plot(t, hol_ret, color="#C55A11", lw=1.9, label="Holiday peak direction (~1.8x surge)")
    ax.plot(t, hol_out, color="#3B6EA5", lw=1.6, ls="--", label="Opposite direction (~0.9x flow)")
    abn = hol_ret > hi
    ax.scatter(t[abn], hol_ret[abn], marker="x", s=24, color="#C00000", lw=1.2, zorder=5, label="Exceeding normal upper bound")

    xticks = [0, 12, 24, 36, 48, 60, 71]
    ax.set_xticks(xticks)
    ax.set_xticklabels(["04:00", "07:00", "10:00", "13:00", "16:00", "19:00", "22:00"], fontsize=8.8)
    ax.set_ylim(50, 625)
    ax.set_xlabel("Time of Day (15-min Bucket, Synthetic Corridor)", fontsize=9.4, fontweight="bold")
    ax.set_ylabel("Network Arrival OD Flow (veh / 15m)", fontsize=9.4, fontweight="bold")
    ax.set_title("Synthetic Highway Scenario: Holiday Surge & Opposite-Direction Divergence", fontsize=10.2, fontweight="bold", pad=8)
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper left", ncol=2, fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CCCCCC")
    fig.savefig(ASSETS_DIR / "fig1_synthetic_holiday_surge.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig2_benchmark(results: list[dict]):
    """图 2：四模型多场景 WMAPE 柱状对比 + 验证集收敛曲线。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"wspace": 0.28})

    names = [r["name"] for r in results]
    x = np.arange(len(names))
    w = 0.25
    ord_v = [r["ord_wmape"] for r in results]
    hol_v = [r["hol_wmape"] for r in results]
    bad_v = [r["fault2x_wmape"] for r in results]

    b1 = ax1.bar(x - w, ord_v, width=w, color="#6FA3D2", edgecolor="#2C5278", lw=0.7, label="Ordinary")
    b2 = ax1.bar(x,     hol_v, width=w, color="#E69F00", edgecolor="#8F5E00", lw=0.7, label="Holiday")
    b3 = ax1.bar(x + w, bad_v, width=w, color="#C84B31", edgecolor="#7B1E1E", lw=0.7, label="30% 2x Fault")
    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, hv + 0.8, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.0, rotation=10)
    ax1.set_ylim(0, max(bad_v) * 1.32)
    ax1.set_ylabel("Validation WMAPE (%, lower is better)", fontsize=9.0, fontweight="bold")
    ax1.set_title("(a) Multi-Scenario Benchmark on Synthetic Corridor", fontsize=9.8, fontweight="bold", pad=6)
    ax1.grid(True, axis="y", alpha=0.22)
    ax1.legend(loc="upper left", ncol=3, fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CCCCCC")

    colors = ["#7F8C8D", "#3B6EA5", "#E69F00", "#2E7D32"]
    styles = [":", "-.", "--", "-"]
    for r, col, ls in zip(results, colors, styles):
        ep = np.arange(1, len(r["val_curve"]) + 1)
        ax2.plot(ep, r["val_curve"], color=col, ls=ls, lw=2.0 if "PT-HMP" in r["name"] else 1.4, label=r["name"])
    ax2.set_xlabel("Training Epoch", fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("Validation WMAPE (%)", fontsize=9.0, fontweight="bold")
    ax2.set_title("(b) Validation WMAPE Convergence Curves", fontsize=9.8, fontweight="bold", pad=6)
    ax2.grid(True, alpha=0.22)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CCCCCC")

    fig.savefig(ASSETS_DIR / "fig2_baseline_and_fault_comparison.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig3_waveform(results: list[dict]):
    """图 3：合成节假日样本全网到达流量预测波形对比。"""
    hol_idx = np.where(results[0]["hol_mask"])[0][:40]
    t = np.arange(len(hol_idx))
    y_gt = results[0]["y_val"][hol_idx, :, 0].sum(axis=1)

    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    ax.plot(t, y_gt, color="#111111", lw=1.9, label="Synthetic Ground Truth", zorder=5)
    style_map = {
        "SimpleLinear": ("#8A959E", ":", 1.25),
        "UndirectedGCN": ("#3B6EA5", "-.", 1.35),
        "PT-HMP-OD-Demo": ("#D95F02", "--", 1.85),
    }
    for r in results:
        if r["name"] in style_map:
            col, ls, lw = style_map[r["name"]]
            yp = r["pred_clean"][hol_idx, :, 0].sum(axis=1)
            ax.plot(t, yp, color=col, ls=ls, lw=lw, label=f"{r['name']} (Hol {r['hol_wmape']:.1f}%)")

    ax.set_xlabel("Synthetic Holiday Test Samples (h = 15 min)", fontsize=9.3, fontweight="bold")
    ax.set_ylabel("Total Arrival OD Flow (veh / 15m)", fontsize=9.3, fontweight="bold")
    ax.set_title("Forecast Tracking Comparison on Simulated Holiday Surge Samples", fontsize=10.0, fontweight="bold", pad=28)
    ax.grid(True, alpha=0.22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=4, fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CCCCCC")
    fig.savefig(ASSETS_DIR / "fig3_forecast_waveform_demo.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running anonymized synthetic benchmark on device: {device}")

    topo = build_synthetic_corridor(seed=42)
    data = generate_synthetic_samples(topo, n_samples=960, seed=2026)
    kernel = build_right_skewed_kernel(topo["free_flow_min"])

    models = [
        ("SimpleLinear", SimpleLinearOD(topo["n_od"])),
        ("UndirectedGCN", UndirectedSTGCNDemo(
            topo["n_nodes"], topo["n_od"], topo["od_orig_idx"], topo["od_exit_idx"], topo["adj_undir"]
        )),
        ("DirectedGNN-NoKernel", SimpleHighwayODGNN(
            topo["n_nodes"], topo["n_od"], topo["n_exits"], topo["od_orig_idx"], topo["od_exit_idx"],
            topo["p_up"], topo["p_down"], kernel, use_travel_time_kernel=False,
        )),
        ("PT-HMP-OD-Demo", SimpleHighwayODGNN(
            topo["n_nodes"], topo["n_od"], topo["n_exits"], topo["od_orig_idx"], topo["od_exit_idx"],
            topo["p_up"], topo["p_down"], kernel, use_travel_time_kernel=True,
        )),
    ]

    results = [train_model(name, m, data, topo["n_nodes"], device, epochs=45) for name, m in models]

    print("\n=== Synthetic Benchmark Results (WMAPE %, lower is better) ===")
    print(f"{'Model':<22} | {'Params':>7} | {'Ord':>6} | {'Hol':>6} | {'30%Out':>7} | {'30%2x':>7} | {'Lat(ms)':>7}")
    print("-" * 78)
    for r in results:
        print(
            f"{r['name']:<22} | {r['params']:>7,d} | {r['ord_wmape']:>5.2f}% | "
            f"{r['hol_wmape']:>5.2f}% | {r['outage_wmape']:>6.2f}% | {r['fault2x_wmape']:>6.2f}% | {r['lat_ms']:>6.2f}"
        )

    plot_fig1_synthetic_pattern()
    plot_fig2_benchmark(results)
    plot_fig3_waveform(results)
    print(f"\n[SAVED] 3 figures generated in: {ASSETS_DIR}")


if __name__ == "__main__":
    main()
