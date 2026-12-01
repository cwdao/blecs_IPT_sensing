# IPT 七手势分段与逐动作可视化 — 验证报告

> **Plan**：[`docs/plans/ipt_gesture_visualization_plan.md`](../plans/ipt_gesture_visualization_plan.md)  
> **脚本**：`notebooks/scripts/ipt_gesture_visualization.py`（复用 `notebooks/scripts/ipt_range_time_movement.py`，未改该文件）  
> **标签**：`config/ipt_gesture_manifest.json`  
> **日期**：2026-12-01  
> **状态**：已完成

---

## 1. 目标与假设

本实验只做 `ipt_fast_action_plan.md` 分类器之前的 QC：用事件把每次手势切出来，看 range-time / range-Doppler / 位移谱是否干净。不训练分类器，不报 accuracy/F1。数据是单受试者、单次采集，结论只覆盖这四份记录。

| ID | 假设 | Plan 引用 |
|----|------|-----------|
| H1 | `action_start/end` 与 `external_spike`（或 >10 s 间隔）能按 manifest 切出全部手势和重复 | §3.1–§3.2，§5.3 最低标准 |
| H2 | 同一手势各重复的位移谱峰落在同一频点 | §5.3 理想标准 |
| H3 | 不同手势能靠谱峰频率或分频段能量比肉眼分开 | §5.3 理想标准 |

---

## 2. 方法摘要

与 plan 一致。标签只从 manifest 读取。`load_ipt`、慢时间补缺（dt = 0.030 s）、IFFT、`process_segment` 直接 import 自 `ipt_range_time_movement.py`。

实现上有三处记录在案的选择，不改变 plan 的观测量或成功标准：

| 项目 | 内容 |
|------|------|
| 观测量 | 本地复数 `H(f)` → 距离剖面、MTI range-time、range-Doppler、主瓣相位解调位移谱 |
| 分段 | 顺序配对 start/end；spike 或 end→start 间隔 > 10 s 切组；窗前后各 pad 0.5 s |
| 谱峰 | `spec_peak_hz` 取 f ≥ 0.05 Hz 的幅度最大点，与既有 `band_power_ratio` 排除直流的下限一致 |
| 代表性重复 | 时间顺序的中位次，0-based 下标 `n // 2` |
| 显示距离窗 | 该手势各重复静态主瓣的中位数 ± 6 m |
| 有符号时频谱 | 静态主瓣上去均值后的复数慢时间；Hann 32 点（0.96 s），频率分辨率约 1.04 Hz；`nfft=128` 只加密显示，不提高分辨率；纵轴 ±8 Hz |
| Baseline | 不适用。B0/B1 留到 `ipt_fast_action_plan.md` §4 |

另保存一张九手势位移谱中位形状图，便于直接看 H3。逐手势图仍是 plan §7 规定的主图。九个手势的时频谱、时间–距离、距离–多普勒各有一张 3×3 总图，见 §4.5。

---

## 3. 实验设置

| 记录 | manifest 手势（组序） | 预期重复 |
|------|------------------------|----------|
| `sampleData/blecs_7gestures/IPT_frames_all_20261201_230434.jsonl` | 推 / 拉 / 左划到右 | 4 / 6 / 5 |
| `IPT_frames_all_20261201_230734.jsonl` | 右划到左 / 拍手 | 5 / 5（无 spike，靠间隔） |
| `IPT_frames_all_20261201_230957.jsonl` | 逆时针画圈 / 顺时针画圈 | 5 / 5 |
| `IPT_frames_all_20261201_231250.jsonl` | 由下到上画Z / 由上到下画Z | 5 / 5 |

- **Baseline**：无。本阶段不与 B0/B1 比 accuracy。
- **待测内容**：事件分段 + 每重复 QC 数值 + 逐手势图。
- **指标**：有效重复数；`spec_peak_hz` 的中位与极差；`breath_band_ratio`（0.10–0.40 Hz）；`motion_band_ratio`（0.50–5 Hz）；`disp_rms_cm`；`mti_bin_rms`（即 `process_segment` 的 `z_mti_rms`）；`frac_dphi_near_nyquist`。
- **命令**：`python notebooks/scripts/ipt_gesture_visualization.py`（退出码 0，约 16 s）。

距离轴自检峰在 4.977 m（脚本期望 5 m，容差 0.35 m），通过。

---

## 4. 结果

### 4.1 分段

四份文件均无未知 label、无丢弃的孤立标记、无处理失败、无 NaN。230734 的 spike 数为 0，两组由 21.4 s 的 end→start 间隔切开，与 Q2 一致。

| 文件 | 帧数 | 完整 start/end | spike | 切出组数 | 与 manifest |
|------|------|----------------|-------|----------|-------------|
| 230434 | 5951 | 15 | 2 | 3 | 4 / 6 / 5，一致 |
| 230734 | 3249 | 10 | 0 | 2 | 5 / 5，一致 |
| 230957 | 3357 | 10 | 1 | 2 | 5 / 5，一致 |
| 231250 | 3228 | 10 | 1 | 2 | 5 / 5，一致 |

合计 45/45 次重复出图。

### 4.2 QC 数值

数字来自 `outputs/reports/ipt_gesture_visualization_summary.json`。谱分辨率是该手势各重复 `df_hz` 的中位：动作窗大约 1.4–4.4 s，所以 df 大约 0.20–0.41 Hz。「落在同一频点」最多只能说到约一个分辨单元。

| 手势 | 重复 | 时长中位 (s) | 谱峰中位 (Hz) | 谱峰极差 (Hz) | df 中位 (Hz) | breath 中位 | motion 中位 | 位移 RMS 中位 (cm) | 静态主瓣中位 (m) |
|------|------|-------------|----------------|----------------|--------------|-------------|-------------|--------------------|------------------|
| 推 | 4/4 | 1.68 | 2.20 | 2.05 | 0.39 | 0.054 | 0.836 | 0.196 | 2.63 |
| 拉 | 6/6 | 2.16 | 0.43 | 3.09 | 0.34 | 0.116 | 0.778 | 0.266 | 2.63 |
| 左划到右 | 5/5 | 1.85 | 0.37 | 0.65 | 0.35 | 0.268 | 0.691 | 0.217 | 2.93 |
| 右划到左 | 5/5 | 1.92 | 0.35 | 1.01 | 0.34 | 0.229 | 0.757 | 0.142 | 2.93 |
| 拍手 | 5/5 | 3.99 | 0.40 | 0.26 | 0.20 | 0.224 | 0.548 | 0.175 | 2.93 |
| 逆时针画圈 | 5/5 | 3.81 | 0.42 | 0.14 | 0.21 | 0.268 | 0.434 | 0.212 | 2.93 |
| 顺时针画圈 | 5/5 | 3.45 | 0.45 | 0.31 | 0.22 | 0.233 | 0.488 | 0.177 | 2.93 |
| 由下到上画Z | 5/5 | 3.93 | 0.20 | 0.04 | 0.20 | 0.274 | 0.534 | 0.164 | 2.63 |
| 由上到下画Z | 5/5 | 3.48 | 1.00 | 0.91 | 0.22 | 0.080 | 0.770 | 0.100 | 2.93 |

`frac_dphi_near_nyquist` 在 45 次重复上全部为 0。主瓣相位没有顶到奈奎斯特。

静态主瓣只出现在 2.63 m 与 2.93 m。二者相差 0.293 m，等于 IFFT 的一个距离单元（`c / (2 · Δf · NFFT)`）。这是主瓣落在相邻 bin，不是动作造成的距离迁移。约 2 m 的距离分辨率下，手势仍落在同一主瓣里。

位移 RMS 是静态主瓣双程相位换算的等效厘米，中位大约 0.10–0.27 cm，不是手的实际行程。

### 4.3 与 plan 预期对比

| 预期（Plan §5.3） | 实际 | 是否一致 |
|-------------------|------|----------|
| 最低：按 manifest 切出全部手势，每手势至少 1 次出图，QC 无 NaN | 9 个手势、45/45 次，warnings 为空 | ✅ |
| 理想：每个手势的谱峰稳定在同一频点 | 极差小于约 1 个 df 的只有「由下到上画Z」（0.04 Hz）、「逆时针画圈」（0.14 Hz）、「拍手」（0.26 Hz）。推的四次谱峰为 1.12 / 1.65 / 2.75 / 3.17 Hz；拉有一次 3.41 Hz，其余多在 0.5 Hz 附近 | 部分 |
| 理想：不同手势在谱峰或频段能量上肉眼可分 | 推的中位谱在 1–4 Hz 保持平坦，和画圈、Z 的低频谱形状不同。左右划的谱峰中位是 0.37 Hz 与 0.35 Hz；顺逆时针是 0.45 Hz 与 0.42 Hz。上下 Z 的中位是 0.20 Hz 与 1.00 Hz，但后者极差 0.91 Hz | 部分 |

### 4.4 现象与图

- 推、拉的单次谱峰不可靠，是因为谱本身宽。推的 `motion_band_ratio` 却很稳（0.76–0.94）。拉的中位谱同样在 3 Hz 以前下降很慢。argmax 会在平坦谱上乱跳。
- range-time 上，动作是主瓣附近的短时亮斑，没有沿距离走动。range-Doppler 在 ±2.5 Hz 内只有很少几个多普勒单元（窗长约 2–4 s），呈竖条，不是细的微多普勒脊线。
- 左右划、顺逆时针不能靠这条单边位移谱的峰频分开。正负多普勒是否编码方向，本次没有标定（plan Q5）。3×3 总图见 §4.5。

图（每张含位移谱叠加、静态距离剖面、代表性重复的 range-time 与 range-Doppler）：

- `outputs/figures/ipt_gesture_230434_推.png`
- `outputs/figures/ipt_gesture_230434_拉.png`
- `outputs/figures/ipt_gesture_230434_左划到右.png`
- `outputs/figures/ipt_gesture_230734_右划到左.png`
- `outputs/figures/ipt_gesture_230734_拍手.png`
- `outputs/figures/ipt_gesture_230957_逆时针画圈.png`
- `outputs/figures/ipt_gesture_230957_顺时针画圈.png`
- `outputs/figures/ipt_gesture_231250_由下到上画Z.png`
- `outputs/figures/ipt_gesture_231250_由上到下画Z.png`
- `outputs/figures/ipt_gesture_cross_spectrum.png`（九条组内中位谱）

### 4.5 九手势 3×3 总图

三张图的格子顺序相同，从左到右、从上到下为：推、拉、左划到右、右划到左、拍手、逆时针画圈、顺时针画圈、由下到上画Z、由上到下画Z。每格只用该手势时间顺序上的中位重复（重复 3/4、4/6 或 3/5）。各格按自身峰值归一化到 0 dB，色标下限 −28 dB。慢时间横轴对齐到最长的约 5 s，短动作右边留白。

| 图 | 路径 | 坐标 |
|----|------|------|
| 慢时间–有符号多普勒 | `outputs/figures/ipt_gesture_gallery_spectrogram.png` | 横轴慢时间，纵轴多普勒 ±8 Hz |
| 时间–距离 | `outputs/figures/ipt_gesture_gallery_range_time.png` | 横轴慢时间，纵轴双程距离 |
| 距离–多普勒 | `outputs/figures/ipt_gesture_gallery_range_doppler.png` | 横轴多普勒 ±2.5 Hz，纵轴双程距离 |

时频谱的输入是静态主瓣上去掉均值后的复数序列，不是实数位移。因此纵轴有正负号。Hann 窗 32 点、重叠 28 点，窗长 0.96 s，频率分辨率约 1.04 Hz。`nfft=128` 只把频率轴画密，分辨率仍是约 1 Hz。正频率不表示靠近，负频率不表示远离：符号尚未用已知径向运动标定。

在这一次采集的中位重复上：

- 推、拉、左划到右、右划到左、拍手，在动作中段有一条穿过正负频率的脊线，偏移可以到约 ±4 Hz 以外。每格在 0 Hz 还有一条持续亮带。
- 逆时针画圈、顺时针画圈、由下到上画Z、由上到下画Z，能量大多贴着 0 Hz，只有短时间偏离。
- 时间–距离图上，亮斑停在约 2.6 m 的主瓣，没有沿距离走动。推、拉、划是短闪；画圈和 Z 持续更久。
- 距离–多普勒仍是整段一次 FFT，而且只显示 ±2.5 Hz，短窗下是竖条。时频谱里 ±4 Hz 以外的偏移不在这张图的频率范围内。

`outputs/` 在 `.gitignore` 中，这些 png 由上面的脚本重新生成，不进入 git。

---

## 5. 结论

### 已验证

- 在这四份 JSONL 上，start/end 配对加上 spike 或 10 s 间隔，切出的组序和重复数与 manifest 一致（45/45），QC 字段无 NaN，相位解缠没有顶到奈奎斯特。
- 静态主瓣稳定在相邻的两个距离单元（2.63 m / 2.93 m），手势没有距离维迁移。

### 仅单场景

- 以上分段和主瓣结论只针对这一次、这一名受试者的四份 8 dBm IPT 记录。
- 推的能量稳定落在 0.50–5 Hz（motion 中位 0.836），画圈的 motion 中位只有 0.43–0.49。这是该次采集上的谱形差异，不能外推。
- 中位重复的有符号时频谱上，推、拉、划、拍手出现穿过正负频率的脊线，画圈和 Z 更多贴着 0 Hz。这只描述这一次采集的这一次重复，符号也未标定。

### 未证实

- 「每个手势的位移谱峰都稳定，且 9 个手势能靠谱峰频率分开」不成立。短窗谱分辨率约 0.2–0.4 Hz；推/拉是宽带瞬态，峰频组内极差超过 2 Hz。左右划、顺逆时针的峰频中位相差不到 0.05 Hz。
- 方向相反的手势能否用已标定的正负多普勒分开：没有做，Q5 仍开放。

### 已废弃

- 无。本阶段没有分类器，也没有宣布某个特征不可用到可以删掉；只是 `spec_peak_hz` 单独不够做 9 类区分。

**相对 baseline**：不适用。

---

## 6. 开放问题与下一步

| ID | 问题 | 建议 |
|----|------|------|
| Q4 | 实际是 9 个手势（含方向变体），不是 `ipt_fast_action_plan.md` §1 的 6 手势 | 分类 plan 按 manifest 的 9 类改动作集 |
| Q5 | 正负多普勒尚未用靠近/远离标定 | 方向类先不要解释成「谱峰谁高谁低」；若要区分方向，先做符号标定 |
| Q6 | 1.5–4 s 窗上 argmax 谱峰对宽带动作不稳定 | 后续特征用整段谱形、`motion_band_ratio` 和 MTI 幅度时间结构，不要只用一个 `spec_peak_hz` |

---

## 7. 复现

```bash
python notebooks/scripts/ipt_gesture_visualization.py
```

| 产出 | 路径 |
|------|------|
| 标签 manifest | `config/ipt_gesture_manifest.json` |
| 数值报告 | `outputs/reports/ipt_gesture_visualization_summary.json` |
| 图表 | `outputs/figures/ipt_gesture_*.png`（含三张 `ipt_gesture_gallery_*.png`，不入库） |
| 本报告 | `docs/reports/ipt_gesture_visualization_report.md` |

---

## 8. Plan 回填（执行 Agent 更新 plan 末尾）

- **验证状态**：已完成
- **实际脚本**：`notebooks/scripts/ipt_gesture_visualization.py`
- **结论一句话**：分段与 manifest 一致；位移谱峰不能单独区分这 9 个手势。
