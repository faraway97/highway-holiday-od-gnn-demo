# -*- coding: utf-8 -*-
"""脱敏演示版轻量对比基线：纯时序线性模型 & 无向时空图基线。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleLinearOD(nn.Module):
    """纯时间序列线性对照模型（不使用路网图与门架断面，仅按历史 OD 线性外推）。"""

    def __init__(self, n_od: int, n_hist_od: int = 8, n_horizon: int = 4):
        super().__init__()
        self.proj = nn.Linear(n_hist_od + 1, n_horizon)
        self.od_bias = nn.Parameter(torch.zeros(1, n_od, n_horizon))

    def forward(self, od_hist, sec_flow, sec_mask, is_holiday):
        B, _, E = od_hist.shape
        hol = is_holiday[:, None, :].expand(B, E, 1)
        x = torch.cat([od_hist.transpose(1, 2), hol], dim=-1)  # (B, E, T_od+1)
        return F.softplus(self.proj(x) + self.od_bias)


class UndirectedSTGCNDemo(nn.Module):
    """简化版无向时空图对照模型（不区分行驶方向、无行车时间核、含常规 LayerNorm）。"""

    def __init__(
        self,
        n_nodes: int,
        n_od: int,
        od_orig_idx: torch.Tensor,
        od_exit_idx: torch.Tensor,
        adj_undir: torch.Tensor,
        hidden_dim: int = 24,
        n_hist_od: int = 8,
        n_horizon: int = 4,
    ):
        super().__init__()
        self.register_buffer("od_orig_idx", od_orig_idx.long())
        self.register_buffer("od_exit_idx", od_exit_idx.long())
        self.register_buffer("adj_undir", adj_undir.float())

        self.od_enc = nn.Sequential(nn.Linear(n_hist_od + 1, hidden_dim), nn.ReLU())
        self.sec_in = nn.Linear(2, hidden_dim)
        self.t_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.gcn1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.gcn2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim * 3, n_horizon)

    def forward(self, od_hist, sec_flow, sec_mask, is_holiday):
        B, T_sec, N = sec_flow.shape
        E = od_hist.shape[2]

        hol = is_holiday[:, None, :].expand(B, E, 1)
        h_od = self.od_enc(torch.cat([od_hist.transpose(1, 2), hol], dim=-1))

        x_sec = self.sec_in(torch.stack([sec_flow * sec_mask, sec_mask], dim=-1))
        x_flat = x_sec.permute(0, 2, 3, 1).reshape(B * N, -1, T_sec)
        h = F.relu(self.t_conv(x_flat))[:, :, -1].reshape(B, N, -1)

        # 无向图空间聚合 + 常规 LayerNorm（容易混淆对向车流并削弱节假日幅值）
        h = self.ln1(h + F.relu(self.gcn1(torch.einsum("ij,bjd->bid", self.adj_undir, h))))
        h = self.ln2(h + F.relu(self.gcn2(torch.einsum("ij,bjd->bid", self.adj_undir, h))))

        z = torch.cat([h_od, h[:, self.od_orig_idx, :], h[:, self.od_exit_idx, :]], dim=-1)
        prior = od_hist[:, -1, :][:, :, None]
        return F.softplus(prior + self.head(z))
