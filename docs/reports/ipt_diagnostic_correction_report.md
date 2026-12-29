# IPT 手势幅相、采样与多普勒诊断修正 — 验证报告

> **Plan**：[`docs/plans/ipt_diagnostic_correction_plan.md`](../plans/ipt_diagnostic_correction_plan.md)  
> **脚本**：`notebooks/scripts/chFusion_ipt_diagnostic_correction.py`（核心模块：`src/ble_analysis/ipt_diagnostic_correction.py`）  
> **场景**：`config/scenarios/ipt_amp_phase_20261223.json`  
> **日期**：2026-12-29  
> **状态**：部分完成

---

## 1. 目标与假设

本轮对 12 月 23 日同一批 35 次动作重跑幅相、低采样率和核心段图集。成功标准是定义一致、自检通过、证据可追溯，不以保留推拉异号或提高覆盖为条件。旧报告与旧数值只读保留。

| ID | 假设 / 修正问题 | Plan 引用 |
|----|-----------------|-----------|
| P1 | 严格窗内同一原始帧对能否让两入口得到一致结果 | §3.1 |
| P1 | 去掉跨缺口补零后，还有多少完整窗能提供有符号频谱 | §3.4 |
| P1 | 同一频点、同一连续段、同一统计量下，模拟 20 Hz 能比较什么 | §3.5 |
| P2 | 共同掩码和完整相位分母下，原点、方向、节律观察能否重建 | §3.2–3.3 |
| P3 | 排除扩窗并固定孔径后，图集结构是否还能画出来 | §3.6 |

---

## 2. 方法摘要

修正入口使用本地 `H=I+jQ`、设备帧时间和原始有效掩码。旧函数保留，便于复现 `544ba8e` / `0e790f5`；本轮只由统一入口调用严格定义。

| 项目 | 内容 |
|------|------|
| 观测量 | IPT 本地复数 `H_k[n]`，物理编号 0…74，结构缺口 21…23 |
| 核心窗 | `[t_s, t_e)`，帧对两端都必须在窗内 |
| 帧对 | 同一 tone 相邻原始帧，两端有效且有限，无重置，`0<Δt≤1.5` 倍会话正帧间隔中位数 |
| 原点 | `H`、`M`、`Z_file`；逐次 `Z` 仍缺独立静止确认 |
| 参考门槛 | 不少于 3 点且不少于预期点数一半；预期点数按参考时长 / 会话中位间隔向上取整，不再二次折半 |
| STFT | 连续段内映射到原生均匀网格，Hann 0.5 s / 1 s，步长 0.1 s，整窗有效才计入 |
| 距离孔径 | 分析窗或整段内全有效 tone 的固定集合；随机缺频不置零 |
| 采样 | 原生 / 抗混叠 / 直接抽取，同一 tone、同一连续段；抗混叠沿用 4 阶 Butterworth、截止 9 Hz，最短长度由 filtfilt 填充和 0.15 s 裁边决定 |
| 分类 | 本批无合法折，不训练、不报 accuracy / F1 |

实现说明：旧 `adjacent_pair_table` 仍按中点截窗，旧 STFT 仍可能补零。历史脚本若被重新运行会写出旧定义，因此旧产物已做哈希锁定。本轮新结果全部使用 `ipt_diagnostic_correction_` 前缀。

---

## 3. 实验设置

| 场景 ID | 数据文件 | 备注 |
|---------|----------|------|
| ipt_20261223 / 001227 | `D:/Work/atomic/blecs_data/IPT_frames_all_20261223_001227.jsonl` | 单次伸出收回，5 次 |
| ipt_20261223 / 001819 | `..._001819.jsonl` | 伸出停顿收回，5 次 |
| ipt_20261223 / 002325 | `..._002325.jsonl` | 连续两次推拉，5 次 |
| ipt_20261223 / 002830 | `..._002830.jsonl` | 推，5 次 |
| ipt_20261223 / 003352 | `..._003352.jsonl` | 拉，5 次 |
| ipt_20261223 / 003651 | `..._003651.jsonl` | 左到右，5 次 |
| ipt_20261223 / 003951 | `..._003951.jsonl` | 右到左，5 次 |

- **共享索引**：`outputs/reports/ipt_diagnostic_correction_events.csv`。7 文件、35 次、18 个静态标记、9 段静态，异常 0。
- **Baseline**：旧幅相 / 低采样率结果（`544ba8e`）和旧图集（`0e790f5`），只读对照。
- **指标**：帧对键、分解恒等式、共同掩码占比与旋向、完整 STFT 窗、相位两种分母、同条件采样资格。BPM、η、ρ 不适用。
- **命令**：`python notebooks/scripts/chFusion_ipt_diagnostic_correction.py --config config/scenarios/ipt_amp_phase_20261223.json`

数据质量：7 个文件均为 `ipt_combined_iq`；会话帧间隔中位 30 ms；逐 tone 覆盖率约 0.69–0.73。覆盖率不是连续可用率。疑似重置帧为 0。饱和量程日志未给出，观测到的最大 `|I|`/`|Q|` 为 1187 / 1200，量程标 `[待确认]`。仅有帧时间，逐 tone 时刻、I/Q 物理符号和设备坐标仍为 `[待确认]`。

---

## 4. 结果

数字来自 `outputs/reports/ipt_diagnostic_correction_results.json` 及同前缀 CSV。除特别说明外，表中为 5 次重复的中位数。

### 4.1 主结果表

**工程验收**

| 项目 | 结果 |
|------|------|
| 自检 | 通过 |
| 35 次恒等式 | 全部通过 |
| 帧对上界 `N-1` | 全部满足 |
| 旧产物哈希 | 未改变 |
| 磁盘回读 trials 行数 | 35 |

**H 原点 · 严格窗内帧对**

| 动作 | 时长中位 / s | Uniform r_A | 每帧对平均 E_T | 有符号旋向 | 完整 STFT 窗 tone 数 / 72 | 最长相位段 / 核心时长 |
|------|-------------:|------------:|---------------:|-----------:|--------------------------:|----------------------:|
| 单次伸出收回 | 6.18 | 0.185 | 1959.4 | -0.0015 | 10 | 0.058 |
| 伸出停顿收回 | 10.38 | 0.208 | 1269.2 | 0.0004 | 20 | 0.037 |
| 连续两次推拉 | 15.014 | 0.387 | 2707.5 | 0.0004 | 22 | 0.026 |
| 推 | 5.10 | 0.107 | 1532.7 | 0.0283 | 11 | 0.065 |
| 拉 | 4.38 | 0.118 | 1532.5 | -0.0529 | 9 | 0.074 |
| 左到右 | 4.38 | 0.051 | 738.9 | -0.0017 | 7 | 0.069 |
| 右到左 | 4.77 | 0.039 | 737.5 | 0.0166 | 8 | 0.069 |

**方向可辨性 · 共同掩码**

| 动作 | 原点 | 共同能量掩码 r_A | 共同方向掩码有符号旋向 | 每帧对平均 E_T |
|------|------|-----------------:|-----------------------:|---------------:|
| 推 | H | 0.107 | 0.0280 | 1532.7 |
| 拉 | H | 0.118 | -0.0531 | 1532.5 |
| 推 | Z_file | 0.419 | 0.0542 | 1532.7 |
| 拉 | Z_file | 0.330 | -0.0486 | 1532.5 |
| 左到右 | H | 0.051 | -0.0016 | 738.9 |
| 右到左 | H | 0.039 | 0.0166 | 737.5 |
| 左到右 | Z_file | 0.668 | 0.0025 | 738.9 |
| 右到左 | Z_file | 0.501 | 0.0125 | 737.5 |

共同掩码上，推/拉的每帧对平均 `E_T` 在 H / M / Z_file 下保持一致。`r_A` 随原点改变。左到右在 `Z_file` 上 r_A 升至 0.668。

### 4.2 与 plan 预期对比

| 预期（Plan） | 实际 | 是否一致 |
|--------------|------|----------|
| 两入口共用严格窗内帧对，窗外端点、跨缺口差分、D 首帧伪值为零 | 自检覆盖这些条件；35 次帧对上界成立 | 是 |
| 完整窗 STFT，禁止跨缺口补零 | 段内候选窗有效率为 1，但每试次仅约 7–22 个 tone 能形成完整 0.5 s 窗 | 是：定义已改，覆盖显著下降 |
| 同 tone 同连续段比较模拟 20 Hz | H 路径 126697 段中仅 323 段合格，中位合格比例约 0.0025 | 部分：可算，但不能代表整段 |
| 共同掩码从逐对量重建 | 已按能量/方向分别取交集并重算 | 是 |
| 整段固定孔径图集 | 35 次整段孔径均为 0，整段距离–多普勒阻塞 | 按缺失处理 |
| 分类 / 物理方向 / 实测 20 Hz | 仍阻塞 | 按计划不报 |

### 4.3 现象与图

- **推拉相对异号保持。** 严格窗后，H 原点推/拉有符号旋向中位仍为 0.0283 / -0.0529。与旧值相比，H 旋向绝对差中位约 0.00026。完整窗 STFT 符号平衡中位为 0.0498 / -0.1721，方向仍相反，但数值相对旧报告变化更大（各类 STFT 平衡绝对差中位约 0.043）。这些仍是相对符号，不能写成靠近或远离。
- **相位“全覆盖”不能再读成全程连续。** 旧定义下合格 tone 数 / 72 的中位仍为 1.00；最长合格连续段只占核心时长约 3%–7%。缺测把相位切成短段。
- **完整谱窗很少。** 去掉补零后，多数 tone 在核心段内形不成 0.5 s 完整窗。主瓣整段 STFT 在 35 次中仅 4 次出现至少 1 个合格窗。
- **模拟 20 Hz 几乎没有整段资格。** 逐 tone 连续段时长中位约 0.031 s。合格段上的幅值标准差可以配对，但样本只是短片段，不能外推到整次动作，也不能写成实测 20 Hz。
- **图集。** 旧扩窗 QC 图保留。整段固定孔径为空，因此不画整段距离–多普勒。代表重复上，孔径至少 3 tone 的最长片段约 13–19 帧，孔径通常只有 3 个 tone，只报告可用性。

图：

- `outputs/figures/ipt_diagnostic_correction_revisit.png`
- `outputs/figures/ipt_diagnostic_correction_duration.png`
- `outputs/figures/ipt_diagnostic_correction_signed_rotation.png`
- `outputs/figures/ipt_diagnostic_correction_figure5_common_mask.png`
- `outputs/figures/ipt_diagnostic_correction_reference_gap.png`
- `outputs/figures/ipt_diagnostic_correction_stft_coverage.png`
- `outputs/figures/ipt_diagnostic_correction_sampling_eligibility.png`
- `outputs/figures/ipt_diagnostic_correction_sampling_paired.png`
- `outputs/figures/ipt_diagnostic_correction_origin_schematic.png`
- `outputs/figures/ipt_diagnostic_correction_gallery_range_doppler_core.png`
- `outputs/figures/ipt_diagnostic_correction_gallery_aperture_availability.png`
- `outputs/figures/ipt_diagnostic_correction_phase_coverage.png`
- `outputs/figures/ipt_diagnostic_correction_static_suppression.png`
- `outputs/figures/ipt_diagnostic_correction_tone_rP_heatmap.png`

旧图到新图：

| 旧图 | 修正版 |
|------|--------|
| `ipt_amp_phase_stage2_signed_rotation.png` | `ipt_diagnostic_correction_signed_rotation.png` |
| `ipt_amp_phase_origin_compare.png` | `ipt_diagnostic_correction_figure5_common_mask.png` |
| `ipt_amp_phase_tone_rP_heatmap.png` | `ipt_diagnostic_correction_tone_rP_heatmap.png` |
| `ipt_low_rate_gestures_revisit.png` | `ipt_diagnostic_correction_revisit.png` |
| `ipt_low_rate_gestures_signed_rotation.png` | `ipt_diagnostic_correction_signed_rotation.png` |
| `ipt_low_rate_gestures_phase_local_cum.png` | `ipt_diagnostic_correction_phase_coverage.png` |
| `ipt_low_rate_gestures_sampling_sensitivity.png` | `ipt_diagnostic_correction_sampling_paired.png` 与 `_sampling_eligibility.png` |
| `ipt_low_rate_gestures_static_suppression.png` | `ipt_diagnostic_correction_static_suppression.png` |
| `ipt_20261223_gallery_*.png` | 整段图集改为可用性图；旧 QC 图保留不覆盖 |

### 4.4 缺失与阻塞

| 项目 | 状态 | 原因 |
|------|------|------|
| 逐次原点 Z | 阻塞 | 动作前 0.5 s 无独立静止确认 |
| 独立静止评价 / 噪声门槛 | 阻塞 | 文件静态段已用作 Z_file |
| 物理方向命中率 | 阻塞 | 无设备坐标与 I/Q 符号标定 |
| 整段距离–多普勒 / 整段主瓣谱 | 阻塞 | 核心段固定孔径为 0 |
| 模拟 20 Hz 整段比较 | 受限 | 合格连续段极少，只保留片段配对 |
| 分类 accuracy / F1 | 不做 | 同日一类一文件，无合法折 |
| 实测 20 Hz | 未做 | 本批约 33 Hz，20 Hz 仅为模拟 |

---

## 5. 结论

| 结论 | 证据强度 |
|------|----------|
| 严格窗内帧对、参考门槛、完整窗 STFT 和自检在本批计算中可复现，旧产物未被覆盖 | **已验证**（计算检查） |
| 修正后，本批推与拉的中位有符号旋向仍异号，共同掩码下总量保持、占比随原点改变 | **仅单场景** |
| 旧报告把相位覆盖写成接近 1，修正后最长连续相位段只占核心时长的一小部分 | **仅单场景**（分母修正） |
| 去掉跨缺口补零后，完整有符号谱窗只出现在少数 tone 上 | **仅单场景** |
| 模拟 20 Hz 只能在极少数连续片段上做同条件配对 | **仅单场景** |
| 横划方向可由当前单链路旋向稳定区分 | **未证实** |
| 本批已证明实测 20 Hz 或跨日分类有效 | **未证实** |

**相对 baseline**：幅相主观察与旧版接近；STFT 与采样结论明显收紧。旧报告中的高 STFT 可用率和整段主瓣谱，应由本修正版替代。

**部署建议**：不更新方法推荐榜。后续分类必须先面对完整窗和固定孔径不足，不能沿用补零谱图。

---

## 6. 开放问题与下一步

| ID | 问题 | 建议 |
|----|------|------|
| Q1 | 推拉相对异号能否在跨日、共同起点下复现 | 等本周混合采集，按手势特征计划做留日 |
| Q2 | 完整窗过少是缺测过碎，还是 0.5 s 窗相对 30 ms 帧间隔过严 | 新数据先报完整窗覆盖，不补零 |
| Q3 | 逐次静止参考和独立校准窗 | 按采集卡在每次动作前确认静止 |
| Q4 | 整段距离孔径 | 需要更高逐 tone 连续覆盖，或预先声明稀疏孔径只作敏感性 |

---

## 7. 复现

```bash
python notebooks/scripts/chFusion_ipt_diagnostic_correction.py --config config/scenarios/ipt_amp_phase_20261223.json
```

| 产出 | 路径 |
|------|------|
| 事件清单 | `outputs/reports/ipt_diagnostic_correction_events.csv` |
| 数值汇总 | `outputs/reports/ipt_diagnostic_correction_results.json` |
| 试次 / 原点 / 相位 / 谱窗 / 采样 / 前后对照 | `outputs/reports/ipt_diagnostic_correction_{trials,origins,phase_runs,stft_windows,sampling,before_after}.csv` |
| 逐对与特征 | `outputs/reports/ipt_diagnostic_correction_{pairs,features}.npz` |
| 图表 | `outputs/figures/ipt_diagnostic_correction_*.png` |
| 本报告 | `docs/reports/ipt_diagnostic_correction_report.md` |

---

## 8. Plan 回填（执行 Agent 更新 plan 末尾）

- **验证状态**：部分完成
- **实际脚本**：`notebooks/scripts/chFusion_ipt_diagnostic_correction.py`
- **结论一句话**：工程修正通过，旧产物未覆盖；推拉相对异号在单日仍在，但完整谱窗、连续相位和整段距离孔径都明显不足，模拟 20 Hz 不能代表整段动作。
