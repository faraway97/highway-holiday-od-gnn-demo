# Highway Holiday OD Forecasting (PT-HMP-OD Simplified Demo)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

**基于图神经网络的高速公路节假日到达 OD 预测**——深度学习课程项目脱敏演示代码与合成数据基准。

> **数据与发表说明**：真实高速公路收费清分与沿线门架数据涉及业务数据保密协议，不纳入公开仓库；完整工程与论文实验代码拟在学术论文发表后一并公开。本仓库提供一个**完整可复现、完全脱敏的轻量原型**，在纯合成高速公路走廊数据上复现核心建模思想、多基线对比与异常容错实验，并自动输出可视化对比图。

---

## 1. 问题背景与模拟场景

高速公路短时到达 OD 预测需要同时应对三个典型难点：
1. **结算滞后与右偏行车时间**：完整到达 OD 账单通常比实时晚 15–30 分钟，但沿线门架每 5 分钟回传实时在途车流，且车辆到站耗时受限速下限约束并在拥堵时向右拖尾；
2. **节假日车流暴涨与双方向分化**：节假日期间出城、返程两个方向车流变化幅度截然相反，普通无向图容易把对向车流混在一起平均；
3. **免征期设备异常**：局部站点可能出现掉线或无告警计数异常，模型需要一定的局部隔离与容错能力。

下图展示了本仓库内置合成高速公路走廊（16 节点 / 20 条边界 OD）模拟出的常态波动区间与节假日双方向分化场景：

![Synthetic Holiday Surge Scenario](assets/fig1_synthetic_holiday_surge.png)

---

## 2. 简化原型模型结构

本演示版（`model_simple.py`）保留了核心架构脉络：
- **去 LayerNorm 的分向有向图卷积**：仅沿实际行车方向构造顺流算子 $P_{\text{up}}$ 与逆流算子 $P_{\text{down}}$，避免跨向串扰，同时不加层归一化以保留节假日相对平时的真实涨幅；
- **双轨左向因果一维卷积**：短视野轨保留单门架波前清晰时刻，长视野空洞卷积轨串联有向图把握走廊整体走势；
- **右偏移位对数正态行车时间核**：将过去 5 分钟上游断面按到达概率对齐到未来 4 个 15 分钟预测时段；
- **可靠性门控与分层输出**：探头掉线或超出最长行车时间时物理接力支路自动归零，输出端按“出口总量修正 × 动态入口占比”生成最终 OD 矩阵。

```text
历史到达 OD ──► 历史编码 MLP ──────────────────────────────────┐
                                                               ▼
5 分钟路侧断面 ─┬─► 轨A (左向因果卷积) ─► 右偏行车时间核 ─► 可靠性门控 ─► 特征拼接 ─► 出口总量 × 入口占比 ─► 未来 4 步到达 OD
               └─► 轨B (空洞因果卷积) ─► 顺/逆流有向图 (无LN) ───────┘
```

---

## 3. 合成高速公路基准实验结果

运行 `python run_demo.py` 可一键在纯合成走廊（960 样本，含 25% 模拟节假日与双方向分化，45 轮训练）上复现以下 4 个模型的对比与消融结果（指标为验证集 **WMAPE / %，越低越好**）：

| 模型 | 参数量 | 普通日 WMAPE | 模拟节假日 WMAPE | 30% 探头误报 2 倍 | 单次推理耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SimpleLinear`（纯时序线性基线） | 120 | 25.61% | 46.16% | 46.16% | 0.18 ms |
| `UndirectedGCN`（无向图 + LayerNorm） | 3,652 | 23.49% | 24.82% | 34.57% | 2.06 ms |
| `DirectedGNN-NoKernel`（去掉行车时间核消融） | 11,117 | 38.69% | 53.51% | 54.01% | 7.82 ms |
| **`PT-HMP-OD-Demo`（本文简化原型）** | **11,117** | **14.85%** | **14.53%** | **26.41%** | **6.71 ms** |

### 3.1 多场景精度对比与训练收敛曲线

![Multi-Scenario Benchmark and Convergence](assets/fig2_baseline_and_fault_comparison.png)

可以看到：
- 纯时序模型 `SimpleLinear` 看不到实时上游门架波前，在滞后场景下面对模拟节假日涨流误差高达 `46.16%`；
- `UndirectedGCN` 虽然引入了路侧断面，但无向图混连了对向车流、LayerNorm 又削弱了高低峰幅值，节假日误差为 `24.82%`；
- 拔除右偏行车时间核后（`DirectedGNN-NoKernel`），模型难以把历史 5 分钟上游波前准确对齐到未来到达桶，性能大幅下降；
- 加入分向有向图与右偏行车时间核的 **`PT-HMP-OD-Demo`** 在普通日（`14.85%`）、节假日（`14.53%`）以及 30% 无告警误报 2 倍异常测试（`26.41%`）中均取得最低误差。

### 3.2 模拟节假日高峰预测波形跟踪对比

![Holiday Forecast Waveform Comparison](assets/fig3_forecast_waveform_demo.png)

从波形对比可以直观看到，面对模拟节假日波峰，`SimpleLinear` 明显滞后且严重低估，`UndirectedGCN` 在波峰处偏保守，而 `PT-HMP-OD-Demo` 能够紧贴真实到达车流起伏。

---

## 4. 目录结构与一键复现

```text
highway-holiday-od-gnn-demo/
├── assets/
│   ├── fig1_synthetic_holiday_surge.png        # 合成常态包络与节假日双方向分化图
│   ├── fig2_baseline_and_fault_comparison.png  # 四模型多场景对比与收敛曲线图
│   └── fig3_forecast_waveform_demo.png         # 模拟节假日预测波形跟踪对比图
├── model_simple.py                             # 简化版分向有向图 + 右偏行车时间核模型
├── baselines_simple.py                         # 轻量对比基线（SimpleLinear & UndirectedGCN）
├── run_demo.py                                 # 合成数据生成、4 模型训练评估与自动出图脚本
├── requirements.txt                            # Python 依赖
└── README.md
```

运行方式：

```bash
pip install -r requirements.txt
python run_demo.py
```

在普通笔记本 CPU 或单卡 GPU 上约 10–20 秒即可跑完全部 4 个模型的训练、评估并重新生成 `assets/` 中的全部 3 张对比图。
