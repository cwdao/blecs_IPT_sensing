# IPT 快速动作识别 — 实现计划

> **来源**：`/duck-survey` 2026-11-29 调研（见 `.duck/reports/2026-11-29-survey.md`）、`docs/reference/`、`docs/reports/ipt_range_time_movement_report.md`
> **目标报告**：`docs/reports/ipt_fast_action_report.md`（模板：`docs/templates/algorithm_validation_report.md`）
> **建议 plan 路径**：`docs/plans/ipt_fast_action_plan.md`
> **日期**：2026-11-29
> **验证状态**：待实现

---

## 0. 决策摘要（需用户确认后才能交付执行）

| 项 | 内容 | 状态 |
|----|------|------|
| 定位 | 受限 BLE CS IPT（约 2 m 粗距离、约 15–50 Hz 低速率、无 RTT）下的单人动作识别算法（贡献 1+2+3，不做 DL 架构创新） | ✅ 已定（用户确认选项 A） |
| 动作集 | 原地粗手势 6 个（挥手左右/上下摆手/推/拉/画圈/拍手） | ✅ 已定 |
| 分类器 | 经典特征 + SVM/RandomForest/kNN（暂不引入深度学习） | ✅ 已定 |

---

## 1. 动机与背景

第三篇 BreathCS 里发现 CS 速率受限，采用「跳过 ranging service + 单侧幅值」加快测量；第四篇改用 Bluetooth Core 6.3 的 **IPT（Inline PCT Transfer）**：它同样是去掉 RAS 中继，但作为官方功能还保留了相干相位，可做步进频 IFFT → range-Doppler。已有单条记录证明呼吸（0.19 Hz）、挥手（1.69 Hz）、跳跃（0.31 Hz 且幅度约 3×）在 range-Doppler 上可分。

本 plan 要解决的核心问题：**在约 2 m 距离分辨率（所有动作落同一主瓣、range 维无区分力）和约 15–50 Hz 低速率下，如何设计一套只靠微多普勒 + 幅度时间结构的动作识别算法。** 这与 WiFi CSI（有子载波、高采样）和 FMCW 雷达（厘米级距离、有角度）都不同，是 BLE CS IPT 独有的约束。

| 项目 | 说明 |
|------|------|
| 问题 | 粗距离 + 低速率下，靠 Doppler/幅度时间结构区分动作 |
| 相关脚本/文档 | `notebooks/scripts/ipt_range_time_movement.py`、`docs/reports/ipt_range_time_movement_report.md` |
| 本 plan 定位 | 新方案（第四篇的第一阶段：最小可行算法验证） |

### 1.1 独特价值与贡献 framing

第四篇的立足点不是「手势识别比 WiFi 准」，而是「在标准化、零改造、无处不在的蓝牙 CS（IPT）上，用干净相位 → range-Doppler 把手势识别做到可用」。三件套：

- **标准化、零改造**：BLE CS（6.0/6.3）与 AoA/AoD（5.1）是官方规范，商品蓝牙 6.x 芯片开箱即用；WiFi CSI 要改驱动、mmWave 要专用芯片、LoRa 无感知接口。
- **设备生态、搭车**：蓝牙在手机/耳机/手表/标签/智能家居里都有，端点密度远超 WiFi AP 与 mmWave；且这些设备本就在为测距部署 CS（数字钥匙、Find My，iOS 27 强制 IPT），感知是搭车、边际成本≈0。
- **低功耗 + 隐私**：BLE 芯片便宜省电、能跑电池标签；无摄像头、粗空间信息，隐私友好、可常开。

贡献 framing 参照 **BLEselect**（IMWUT 2022，UbiComp）：它用「标准化的 5.1 AoA + 存量设备 + 零改造 + 无摄像头」讲手势交互，而非「模型比 WiFi SOTA 强」。本 plan 对应换成「标准化的 6.3 IPT 相位 + 存量设备 + 零改造」。分类器用经典特征（§3.3），**不引入深度学习/transformer/mamba**：数据量不足、叙事要可解释、且会削弱「受限信号算法」的定位（贡献 3 而非 7）。

### 1.2 未来方向（不属本 plan，第五篇候选）

多反射器协作感知：单链路 IPT 的 2 m 距离分辨率 + 无角度是死结；多个 reflector 放空间不同位置 = 多个 bistatic 视角，能补角度盲区、部分化解粗距离。BLE 有 mesh/多连接天然组网能力，且有 WiFi 多 AP 融合（UniFi IMWUT 2024）、Cell-Free ISAC（Proc. IEEE 2025）等先例，核心挑战是跨设备同步 + 相位相干 + 融合。留作第五篇，第四篇先做扎实单链路。

---

## 2. 物理与变量

### 2.1 观测量（与呼吸 CS 的三变量不同）

IPT 一次测量是慢时间上的一个采样，内容是频率轴上的复数信道响应 `H(f) = I + jQ`（只有本地 I/Q，`remote_amp` 全程为 0）。对频率做 IFFT 得距离剖面，多帧堆叠得 range-time，再沿慢时间 FFT 得 range-Doppler。

| 变量/表示 | 是否使用 | 理由 |
|-----------|----------|------|
| 复数 `H(f)`（约 51 tone） | ✅ | 步进频原始测量，干净相位（IPT 已抵消 LO 漂移） |
| 距离剖面 `R(τ)`（IFFT 后） | ✅（仅选主瓣） | 距离分辨率约 2 m，只用来定位主瓣、不用于区分动作 |
| range-time 矩阵 | ✅ | 观察动作随时间展开 |
| range-Doppler 图 | ✅ | 动作节律（微多普勒）的主要来源 |
| 主瓣相位解调位移谱 | ✅ | 微多普勒：呼吸 0.19 Hz / 挥手 1.69 Hz / 跳跃 0.31 Hz |
| 主瓣残留幅度 RMS + 时间结构 | ✅ | 跳跃幅度约 3×，可补 Doppler 不足（跳跃谱峰落呼吸频段内） |

### 2.2 不使用的变量及原因

- **距离维（range）不用于分类**：约 2 m 分辨率下呼吸/挥手/跳跃都在同一主瓣，无距离迁移（`ipt_range_time_movement_report.md` 已确认）。
- **`remote/local/total amplitudes`**：IPT 无 remote 幅值，不适用呼吸 CS 的三变量框架。
- **单端相位**：IPT 已内联抵消 LO 漂移，无需再做 PCT 向量乘法。

### 2.3 符号约定

| 符号 | 含义 |
|------|------|
| `H(f)` | 步进频复数信道响应（频率轴） |
| `R(τ)` | 距离剖面（IFFT 后，τ 为双程时延换算距离） |
| `f_d` | 多普勒频率 |
| `fs` | 慢时间采样率（帧率，约 33 Hz 当前，目标 15–50 Hz） |
| 微多普勒谱 | 主瓣相位解调后沿慢时间的谱 |

---

## 3. 算法步骤

### 3.0 总流程图（强制）

```text
IPT frames (JSONL): 每帧 H(f) = I+jQ，约 51 tone，帧间隔中位 30 ms
  │
  ├─► 慢时间补缺/插值：缺 tone 先沿慢时间补（勿填 0，避免调制进距离剖面）
  │      [复用: ipt_range_time_movement.py 的缺测补法]
  │
  ▼
按动作分段（每段 N 秒，段边界对齐 GT 时间戳）
  │
  ▼
静态径抑制：每 tone 减去段内复均值（压直达径，留运动残留）
  │
  ▼
IFFT(f) → 距离剖面 R(τ)，距离分辨率 c/(2B) ≈ 2 m
  │      [维度: 每帧 51 tone → 距离单元]
  ▼
多帧堆叠 → range-time 矩阵；选静态主瓣（约 2.7 m）
  │
  ├─► 主瓣相位解调 → 位移谱 → 微多普勒特征
  │      [维度: 1 距离单元 × 时间 → 0–5 Hz 频谱]
  │
  └─► 慢时间 FFT → range-Doppler 图
         [维度: 距离 × 多普勒；跳跃=亮且宽，挥手=±1.69 Hz]
  │
  ▼
特征提取（type-3 前端，range 维丢弃）:
  1. 微多普勒：谱峰频率 / 带宽 / 分频段能量占比（0.1–0.4、0.5–2、2–5 Hz）
  2. 幅度时间结构：残留 RMS、稀疏度/峰均比、突发次数与间隔
  3. 跨帧方差、主瓣峰均比
  │
  ▼
分类器（经典）: SVM / RandomForest / kNN
  │
  ▼
滑窗（如 4 s / 1 s 步长）→ 每窗类别 → 段级多数投票 → 动作标签
```

### 3.1 预处理与分段

- 慢时间补缺：缺 tone 沿慢时间线性/最近邻插值；缺帧同样处理。
- 分段：按 GT 时间戳，每动作段建议 10–20 s，段内取固定窗。
- 静态径抑制：每 tone 减段内复均值（`ipt_range_time_movement.py` 已有）。

### 3.2 滑窗与特征

| 参数 | 值 | 说明 |
|------|-----|------|
| 动作段长 | 10–20 s | 与 GT 对齐，具体按采集协议 |
| 特征窗长 | 4 s | 需覆盖挥手 1.69 Hz 约 7 个周期、拍手多次 |
| 步长 | 1 s | 段内多窗 → 多数投票 |
| 关注频段 | 0.1–5 Hz | 覆盖呼吸到快动作；奈奎斯特 = fs/2（约 16.7 Hz） |

### 3.3 特征（type-3 前端，不引入网络）

1. 微多普勒谱：主瓣相位解调后 FFT，取谱峰频率、3 dB 带宽、分频段能量占比。
2. 幅度时间结构：主瓣残留 RMS、峰均比、幅度的稀疏度（如 top 10% 能量占比）、突发计数。
3. 可选：range-Doppler 图在目标多普勒带的能量（验证 range 维是否真无用，作消融）。

### 3.4 分类与决策

- 分类器：SVM（RBF）、RandomForest、kNN 三者都跑，取交叉验证最优，报三者之一为主结果。
- 段级决策：窗级多数投票（或窗级概率平均）。

---

## 4. Baseline 对比

执行 Agent 必须跑齐下表（可增不可减）。基线设计目标：证明 IPT 的「干净相位 → range-Doppler」相对「仅幅值（第三篇跳过 ranging 路径）」有增益。

| 方法 ID | 说明 | 实现参考 |
|---------|------|----------|
| B0 | 仅幅值路径：只用 `|H(f)|` 的时间序列统计（方差/分频段能量/峰均比），无相位、无 range-Doppler | 对应第三篇「单侧幅值」 |
| B1 | 朴素 Doppler：只用主瓣微多普勒谱峰一个特征 | §3.3 特征 1 的单特征版 |
| **T0** | **本 plan 方案**：range-Doppler + 微多普勒 + 幅度时间结构融合 | §3 |

**预期相对关系**（可被实验推翻）：

| 对比 | 预期 |
|------|------|
| T0 vs B0 | 更好 — 幅度时间结构对挥手/跳跃区分力弱，需要 Doppler |
| T0 vs B1 | 更好 — 跳跃谱峰落呼吸频段内，单 Doppler 峰不够，需幅度结构补 |

---

## 5. 评估设计

### 5.1 数据与场景（采集协议，由用户执行，非 Cursor Composer）

| 项 | 值 |
|----|-----|
| 受试者 | 先 2 人 |
| 动作集 | 6 手势：挥手左右 / 上下摆手 / 推 / 拉 / 画圈 / 拍手 |
| 每动作 | 20 次重复（起步 10 次验证信号），每次 10–15 s，中间留 2–3 s 静止，原地（与 reflector 约 2–3 m 固定） |
| 帧率 | 记录设备能到的最高（当前 30 ms/帧 → 目标确认能否到 15 ms/帧） |
| GT | 动作起止时间戳 + 类别标签（视频或人工标注作参考） |
| 输出 | JSONL + 标签文件，进 `sampleData/ipt_action/` |

### 5.2 指标（动作分类，非 BPM）

| 指标 | 说明 |
|------|------|
| accuracy + macro-F1 | 主指标（留几次重复交叉验证，域内）；跨人 leave-one-subject-out 仅 exploratory |
| 混淆矩阵 | 看哪些动作混（如跳跃 vs 呼吸） |
| 每类 precision/recall | 定位难分类别 |
| accuracy vs 帧率曲线 | 降采样到 15/25/33/50 Hz，体现「低速率」贡献 |

### 5.3 成功标准

| 级别 | 条件 |
|------|------|
| **最低** | 2 受试者、留一受试者外，T0 macro-F1 明显高于 B0/B1，且 6 类 accuracy ≥ 85%（手势）或 4 类 ≥ 90%（跌倒类）`[待确认阈值]` |
| **理想** | 混淆矩阵显示「同距离、不同节律」的动作被正确按 Doppler/幅度分开 |
| **失败** | 某些手势在 15–50 Hz 下与静止/呼吸不可分（微多普勒沉入噪声） |

> 注意：2 受试者只能算「域内可行性 + 算法设计」，跨人泛化（贡献 4）明确不做、不声称。

---

## 6. 实现要点

### 6.1 建议文件

| 类型 | 路径 |
|------|------|
| 实验脚本 | `notebooks/scripts/ipt_fast_action.py`（新） |
| 可复用模块 | 复用 `ipt_range_time_movement.py` 的加载/补缺/IFFT/range-Doppler 函数；特征与分类器可新增 `src/ble_analysis/ipt_action.py`（待定） |
| 数据 | `sampleData/ipt_action/`（用户采集） |

### 6.2 复用 API（草案）

```python
# 复用 ipt_range_time_movement.py 已有：加载 JSONL、慢时间补缺、IFFT、range-time、range-Doppler
# 新增：
def extract_features(rd_map, doppler_spec, amp_series, win) -> np.ndarray:
    """输入 range-Doppler 图、主瓣微多普勒谱、幅度时间序列；输出特征向量"""
```

### 6.3 接口草案（可选）

```python
def classify_actions(frames, labels, window_s=4.0, step_s=1.0) -> dict:
    """输入 IPT 帧 + GT 标签；输出每段预测标签、混淆矩阵、accuracy/F1"""
```

### 6.4 不做的事

- 不引入深度学习/transformer/mamba（本阶段数据量不足，且叙事要求可解释）。
- 不写完整实现代码，只给接口与伪代码。
- 不声称跨人/跨环境泛化。

---

## 7. 预期产出

| 产出 | 路径 |
|------|------|
| 验证报告 | `docs/reports/ipt_fast_action_report.md` |
| 数值结果 | `outputs/reports/ipt_fast_action_*.npy` |
| 关键图 | `outputs/figures/ipt_fast_action_{confusion,roc,rate_curve}.png` |
| 采集协议记录 | `docs/reports/ipt_action_collection_log.md` |

---

## 8. 验证状态与保留问题

> 由执行 Agent 在实验后更新本节。

| 字段 | 内容 |
|------|------|
| **验证状态** | 待实现 |
| **实际脚本** | — |
| **报告链接** | — |
| **一句话结论** | — |

### 保留问题

| ID | 问题 | 备注 |
|----|------|------|
| Q1 | 动作集已定为 6 手势；跌倒类留作未来方向 | ✅ 已定 |
| Q2 | 帧率能否从固件侧提到 15 ms/帧（当前 30 ms） | `[待确认]`，见 IPT report |
| Q3 | 2 m 分辨率下哪些手势的微多普勒会沉入噪声 | 实验后确认 |
| Q4 | 成功阈值（accuracy ≥ 85% 等） | `[待确认]` |

---

## 9. 给执行 Agent 的首条指令

> 请按 `docs/plans/ipt_fast_action_plan.md` 实现 §3 算法，跑 §4 baseline 与 §5 评估，使用 `docs/templates/algorithm_validation_report.md` 撰写 `docs/reports/ipt_fast_action_report.md`，并回填本 plan §8。

> ⚠️ 注意：数据采集（§5.1 采集协议）由用户完成；算法部分需等数据就绪后交付执行。
