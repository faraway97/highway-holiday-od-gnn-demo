# -*- coding: utf-8 -*-
"""简化脱敏版：基于有向图与右偏行车时间核的高速公路 OD 预测原型模型。

仅用于演示核心建模思路（分向有向图、因果卷积、右偏行车时间对齐、分层输出），
不包含任何真实路网拓扑、站点编号或待发表论文中的工程细节。
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """严格左向填充的一维因果卷积，避免使用未来时刻信息。"""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return self.conv(F.pad(x, (self.pad, 0)))


class DirectedGraphBlock(nn.Module):
    """顺/逆流分向有向图卷积残差块（故意不使用 LayerNorm 以保留节假日幅值变化）。"""

    def __init__(self, dim: int):
        super().__init__()
        self.w_self = nn.Linear(dim, dim)
        self.w_up = nn.Linear(dim, dim, bias=False)
        self.w_down = nn.Linear(dim, dim, bias=False)

    def forward(self, h: torch.Tensor, p_up: torch.Tensor, p_down: torch.Tensor) -> torch.Tensor:
        # h: (B, N, D), p_up/p_down: (N, N)
        msg_up = torch.einsum("ij,bjd->bid", p_up, h)
        msg_down = torch.einsum("ij,bjd->bid", p_down, h)
        return h + F.silu(self.w_self(h) + self.w_up(msg_up) + self.w_down(msg_down))


def build_right_skewed_kernel(
    free_flow_min: torch.Tensor,
    n_hist_steps: int = 24,
    n_horizon: int = 4,
    step_min: float = 5.0,
    horizon_min: float = 15.0,
    gamma_min: float = 0.9,
    delay_ratio: float = 0.15,
    sigma_ln: float = 0.55,
) -> torch.Tensor:
    """构造右偏移位对数正态到达概率核 K: (E, H, T_hist)。

    计算过去第 t 个 5 分钟桶通过上游节点的车流，落入未来第 h 个 15 分钟到达区间的概率权重。
    """
    device = free_flow_min.device
    tau0 = free_flow_min.clamp(min=1.0)
    t_min = gamma_min * tau0
    mu = torch.log(torch.clamp(delay_ratio * tau0, min=1.0))

    # 历史桶中心距当前时刻的时间（分钟）
    hist_age = (torch.arange(n_hist_steps - 1, -1, -1, device=device, dtype=torch.float32) + 0.5) * step_min
    E = tau0.shape[0]
    K = torch.zeros(E, n_horizon, n_hist_steps, device=device)

    sqrt2 = math.sqrt(2.0)
    for h in range(n_horizon):
        lo_arr = h * horizon_min
        hi_arr = (h + 1) * horizon_min
        # 从历史某桶出发到落入 [lo_arr, hi_arr] 所需的行车时间区间
        z_lo = (lo_arr + hist_age[None, :] - t_min[:, None]).clamp(min=1e-6)
        z_hi = (hi_arr + hist_age[None, :] - t_min[:, None]).clamp(min=1e-6)
        cdf_lo = 0.5 * (1.0 + torch.erf((torch.log(z_lo) - mu[:, None]) / (sigma_ln * sqrt2)))
        cdf_hi = 0.5 * (1.0 + torch.erf((torch.log(z_hi) - mu[:, None]) / (sigma_ln * sqrt2)))
        cdf_lo = torch.where(lo_arr + hist_age[None, :] <= t_min[:, None], torch.zeros_like(cdf_lo), cdf_lo)
        cdf_hi = torch.where(hi_arr + hist_age[None, :] <= t_min[:, None], torch.zeros_like(cdf_hi), cdf_hi)
        K[:, h, :] = (cdf_hi - cdf_lo).clamp(min=0.0)

    return K


class SimpleHighwayODGNN(nn.Module):
    """简化版行程时间引导有向图神经网络（教学与演示原型）。"""

    def __init__(
        self,
        n_nodes: int,
        n_od: int,
        n_exits: int,
        od_orig_idx: torch.Tensor,
        od_exit_idx: torch.Tensor,
        p_up: torch.Tensor,
        p_down: torch.Tensor,
        arrival_kernel: torch.Tensor,
        hidden_dim: int = 24,
        n_hist_od: int = 8,
        n_horizon: int = 4,
        use_travel_time_kernel: bool = True,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.n_od = n_od
        self.n_exits = n_exits
        self.n_horizon = n_horizon
        self.use_travel_time_kernel = use_travel_time_kernel

        self.register_buffer("od_orig_idx", od_orig_idx.long())
        self.register_buffer("od_exit_idx", od_exit_idx.long())
        self.register_buffer("p_up", p_up.float())
        self.register_buffer("p_down", p_down.float())
        self.register_buffer("arrival_kernel", arrival_kernel.float())  # (E, H, T_sec)

        # 1. 历史 OD 编码支路
        self.od_enc = nn.Sequential(
            nn.Linear(n_hist_od + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 2. 双轨因果卷积（轨A保留局部波前，轨B接有向图提走廊趋势）
        self.sec_in = nn.Linear(2, hidden_dim)
        self.track_a = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=1)
        self.track_b1 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=1)
        self.track_b2 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2)
        self.gnn1 = DirectedGraphBlock(hidden_dim)
        self.gnn2 = DirectedGraphBlock(hidden_dim)

        # 3. 无偏置物理接力投影 + 可靠性门控
        self.relay_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

        # 4. 基准头 + 出口总量修正与入口占比分层输出（零初始化残差，训练更稳）
        self.prior_head = nn.Linear(hidden_dim * 3, 1)
        self.dest_delta = nn.Linear(hidden_dim * 2, 1)
        self.share_delta = nn.Linear(hidden_dim * 3, 1)
        nn.init.zeros_(self.prior_head.weight)
        nn.init.zeros_(self.prior_head.bias)
        nn.init.zeros_(self.dest_delta.weight)
        nn.init.zeros_(self.dest_delta.bias)
        nn.init.zeros_(self.share_delta.weight)
        nn.init.zeros_(self.share_delta.bias)
        self.scale_param = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        od_hist: torch.Tensor,
        sec_flow: torch.Tensor,
        sec_mask: torch.Tensor,
        is_holiday: torch.Tensor,
    ) -> torch.Tensor:
        """
        od_hist:  (B, T_od, E) 历史已到达 OD 流量
        sec_flow: (B, T_sec, N) 归一化后的 5 分钟路侧断面流量
        sec_mask: (B, T_sec, N) 路侧设备在线掩码 (0/1)
        is_holiday: (B, 1) 节假日标志 (0/1)
        返回: (B, E, H) 未来 H 步到达 OD 预测
        """
        B, T_sec, N = sec_flow.shape
        E, H = self.n_od, self.n_horizon

        # 历史 OD 特征
        hol_feat = is_holiday[:, None, :].expand(B, E, 1)
        h_od = self.od_enc(torch.cat([od_hist.transpose(1, 2), hol_feat], dim=-1))  # (B, E, D)

        # 路侧双轨因果编码（输入限幅，降低极端误报尖峰影响）
        sec_clipped = sec_flow.clamp(-4.0, 8.0) * sec_mask
        x_sec = self.sec_in(torch.stack([sec_clipped, sec_mask], dim=-1))  # (B, T_sec, N, D)
        x_flat = x_sec.permute(0, 2, 3, 1).reshape(B * N, -1, T_sec)

        u_loc = F.silu(self.track_a(x_flat)).reshape(B, N, -1, T_sec).permute(0, 3, 1, 2)  # (B, T_sec, N, D)
        u_corr = F.silu(self.track_b2(F.silu(self.track_b1(x_flat))))[:, :, -1].reshape(B, N, -1)
        u_corr = self.gnn2(self.gnn1(u_corr, self.p_up, self.p_down), self.p_up, self.p_down)  # (B, N, D)

        # 按行车时间核把上游局部波前对齐到未来 H 步
        u_orig = u_loc[:, :, self.od_orig_idx, :]  # (B, T_sec, E, D)
        m_orig = sec_mask[:, :, self.od_orig_idx]  # (B, T_sec, E)
        if self.use_travel_time_kernel:
            w_k = self.arrival_kernel  # (E, H, T_sec)
            eff_w = w_k[None, :, :, :] * m_orig.permute(0, 2, 1)[:, :, None, :]  # (B, E, H, T_sec)
            cov = eff_w.sum(dim=-1).clamp(max=1.0)  # (B, E, H) 到达覆盖度
            relay = torch.einsum("beht,bted->behd", eff_w, u_orig) / (eff_w.sum(dim=-1, keepdim=True) + 1e-5)
        else:
            # 对照模式：不使用行车时间核，仅做最近时段简单平均
            cov = m_orig[:, -3:, :].mean(dim=1)[:, :, None].expand(B, E, H)
            relay = u_orig[:, -3:, :, :].mean(dim=1)[:, :, None, :].expand(B, E, H, -1)

        # 可靠性门控：掉线或超出最大行车时间时自动归零
        step_id = torch.linspace(0.0, 1.0, H, device=sec_flow.device)[None, None, :, None].expand(B, E, H, 1)
        gate_in = torch.cat([h_od[:, :, None, :].expand(B, E, H, -1), cov[..., None], step_id], dim=-1)
        alpha = torch.sigmoid(self.gate_mlp(gate_in)).squeeze(-1) * cov
        z_relay = self.relay_proj(relay) * alpha[..., None]  # (B, E, H, D)

        # 拼接历史、走廊出口趋势与行车时间接力
        z_corr = u_corr[:, self.od_exit_idx, :][:, :, None, :].expand(B, E, H, -1)
        z_all = torch.cat([h_od[:, :, None, :].expand(B, E, H, -1), z_corr, z_relay], dim=-1)

        # 基准 OD 预测（非负）
        prior_base = od_hist[:, -1, :][:, :, None].expand(B, E, H)
        y_prior = F.softplus(prior_base + self.prior_head(z_all).squeeze(-1))  # (B, E, H)

        # 分层输出：先根据出口在线率修正出口总量，再乘动态入口占比
        exit_online = sec_mask[:, -6:, -self.n_exits:].mean(dim=1)  # (B, N_ex)
        y_out = torch.zeros_like(y_prior)
        for j in range(self.n_exits):
            idx = (self.od_exit_idx == (self.n_nodes - self.n_exits + j))
            d_prior = y_prior[:, idx, :].sum(dim=1)  # (B, H)
            z_j = torch.cat([
                h_od[:, idx, :].mean(dim=1)[:, None, :].expand(B, H, -1),
                u_corr[:, self.n_nodes - self.n_exits + j, :][:, None, :].expand(B, H, -1),
            ], dim=-1)
            delta_d = self.dest_delta(z_j).squeeze(-1)
            r_ex = exit_online[:, j : j + 1]
            d_hat = d_prior * (1.0 + torch.tanh(self.scale_param) * r_ex * torch.tanh(delta_d))
            logits = torch.log(y_prior[:, idx, :].clamp(min=1e-4)) + 0.5 * torch.tanh(
                self.share_delta(z_all[:, idx, :, :]).squeeze(-1)
            )
            share = F.softmax(logits, dim=1)
            y_out[:, idx, :] = d_hat[:, None, :] * share

        return y_out
