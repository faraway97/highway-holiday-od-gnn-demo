# -*- coding: utf-8 -*-
"""一键运行脱敏演示脚本：在纯合成高速公路路网上训练并验证简化版模型。"""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F

from model_simple import SimpleHighwayODGNN, build_right_skewed_kernel


def build_synthetic_corridor(seed: int = 42):
    """构造脱敏合成高速公路网：5 入口 + 6 中间门架 + 5 出口 = 16 节点，20 条边界 OD。"""
    rng = np.random.default_rng(seed)
    n_in, n_mid, n_ex = 5, 6, 5
    n_nodes = n_in + n_mid + n_ex

    # 沿单向走廊构建稀疏顺/逆流有向图（上下行隔离）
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

    def row_norm(mat: np.ndarray) -> np.ndarray:
        s = mat.sum(axis=1, keepdims=True)
        return np.divide(mat, s, out=np.zeros_like(mat), where=s > 1e-6)

    p_up = torch.tensor(row_norm(w_up))
    p_down = torch.tensor(row_norm(w_down))

    # 20 条边界 OD（不含同站进出）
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
        "p_up": p_up,
        "p_down": p_down,
    }


def generate_synthetic_samples(topo: dict, n_samples: int = 720, seed: int = 2026):
    """生成带右偏传播滞后与节假日涨流的合成样本（无任何真实业务数据）。"""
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

    base_share = rng.uniform(0.6, 1.4, size=(E,)).astype(np.float32)

    for s in range(n_samples):
        hol = 1.0 if (s % 4 == 0) else 0.0
        is_hol[s, 0] = hol
        surge = float(rng.uniform(1.5, 2.1)) if hol > 0.5 else float(rng.uniform(0.85, 1.15))
        phase = float(rng.uniform(0.0, 2 * np.pi))

        t_grid = np.linspace(0, 2.0, T_sec)
        wave = 10.0 * surge * (1.0 + 0.35 * np.sin(phase + t_grid[:, None] + rng.uniform(-0.3, 0.3, size=(1, N))))
        raw_sec = np.maximum(wave + rng.normal(0.0, 1.0, size=(T_sec, N)), 0.5)

        # 按普通日基线归一化（保留节假日涨幅信号）
        sec_flow[s] = (raw_sec - 10.0) / 3.0

        # 由真实右偏行车时间核生成未来到达 OD
        orig_series = raw_sec[:, od_orig]  # (T_sec, E)
        future_od = np.einsum("eht,te->eh", kernel, orig_series) * 0.45 * base_share[:, None]
        future_od += 4.0 * surge * base_share[:, None]
        y_true[s] = np.maximum(future_od + rng.normal(0.0, 0.9, size=(E, H)), 0.2)

        # 构造带一定滞后的历史 OD
        hist_base = y_true[s, :, 0] * rng.uniform(0.85, 1.05, size=(T_od, E))
        od_hist[s] = np.maximum(hist_base + rng.normal(0.0, 0.8, size=(T_od, E)), 0.2)

    return (
        torch.tensor(od_hist),
        torch.tensor(sec_flow),
        torch.tensor(sec_mask),
        torch.tensor(is_hol),
        torch.tensor(y_true),
    )


def wmape(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float((pred - target).abs().sum().item() / (target.abs().sum().item() + 1e-6) * 100.0)


def train_and_eval(use_kernel: bool, topo: dict, data: tuple, device: torch.device, epochs: int = 25):
    torch.manual_seed(42)
    od_hist, sec_flow, sec_mask, is_hol, y_true = [x.to(device) for x in data]
    n_tr = int(len(y_true) * 0.75)

    kernel = build_right_skewed_kernel(topo["free_flow_min"]).to(device)
    model = SimpleHighwayODGNN(
        n_nodes=topo["n_nodes"],
        n_od=topo["n_od"],
        n_exits=topo["n_exits"],
        od_orig_idx=topo["od_orig_idx"],
        od_exit_idx=topo["od_exit_idx"],
        p_up=topo["p_up"],
        p_down=topo["p_down"],
        arrival_kernel=kernel,
        use_travel_time_kernel=use_kernel,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    bs = 64

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            m_b = sec_mask[idx].clone()
            # 随机模拟 15% 站点掉线
            drop = (torch.rand(len(idx), 1, topo["n_nodes"], device=device) < 0.15)
            m_b = m_b.masked_fill(drop, 0.0)

            pred = model(od_hist[idx], sec_flow[idx], m_b, is_hol[idx])
            loss = F.l1_loss(pred, y_true[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_val = model(od_hist[n_tr:], sec_flow[n_tr:], sec_mask[n_tr:], is_hol[n_tr:])
        y_val = y_true[n_tr:]
        hol_m = (is_hol[n_tr:, 0] > 0.5)

        # 模拟 30% 监测点掉线
        m_out = sec_mask[n_tr:].clone()
        m_out[:, :, ::3] = 0.0
        pred_out = model(od_hist[n_tr:], sec_flow[n_tr:], m_out, is_hol[n_tr:])

        # 预热一次后再测单次推理耗时，避免首次 CUDA 初始化拉高读数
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
        "params": n_params,
        "ord_wmape": wmape(pred_val[~hol_m], y_val[~hol_m]),
        "hol_wmape": wmape(pred_val[hol_m], y_val[hol_m]),
        "outage_wmape": wmape(pred_out[hol_m], y_val[hol_m]),
        "lat_ms": lat_ms,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running anonymized synthetic demo on device: {device}")

    topo = build_synthetic_corridor(seed=42)
    data = generate_synthetic_samples(topo, n_samples=720, seed=2026)

    res_full = train_and_eval(True, topo, data, device)
    res_noker = train_and_eval(False, topo, data, device)

    print("\n=== Synthetic Validation Summary (WMAPE %, lower is better) ===")
    print(f"With Travel-Time Kernel    | params={res_full['params']:,} | Ord={res_full['ord_wmape']:.2f}% | Hol={res_full['hol_wmape']:.2f}% | 30%Outage={res_full['outage_wmape']:.2f}% | Latency={res_full['lat_ms']:.2f}ms")
    print(f"Without Travel-Time Kernel | params={res_noker['params']:,} | Ord={res_noker['ord_wmape']:.2f}% | Hol={res_noker['hol_wmape']:.2f}% | 30%Outage={res_noker['outage_wmape']:.2f}% | Latency={res_noker['lat_ms']:.2f}ms")


if __name__ == "__main__":
    main()
