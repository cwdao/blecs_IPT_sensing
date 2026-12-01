# IPT 七手势数据分段与逐动作可视化（QC）— 实现计划

> **来源**：`docs/plans/ipt_fast_action_plan.md`（§3 分类器的前置 QC 步骤）、`docs/reports/ipt_range_time_movement_qa.md`、`notebooks/scripts/ipt_range_time_movement.py`
> **目标报告**：`docs/reports/ipt_gesture_visualization_report.md`（模板：`docs/templates/algorithm_validation_report.md`）
> **建议 plan 路径**：`docs/plans/ipt_gesture_visualization_plan.md`
> **日期**：2026-12-01
> **验证状态**：已完成

---

## 1. 动机与背景

用户已按 `ipt_fast_action_plan.md` §5.1 完成第一轮手势采集，数据落在 `sampleData/blecs_7gestures/`（4 个 JSONL，8 dBm IPT）。原 plan 的 §3/§4 是分类器（SVM/RandomForest/kNN + B0/B1 基线），但在跑分类器之前，必须先确认：

1. 事件帧能否稳定地把每个手势的「开始—结束」区间切出来；
2. 每个手势在 range-time / range-Doppler / 位移谱上是否有干净、可辨识的信号。

因此本 plan 是 **`ipt_fast_action_plan.md` 的 §3 前置 QC 步骤**：只做分段 + 逐动作可视化 + 每重复的 QC 数值，**不训练分类器、不报 accuracy/F1**。

| 项目 | 说明 |
|------|------|
| 问题 | 9 个手势（含方向变体）各自在 IPT range-Doppler / 位移谱上是否干净、可区分 |
| 相关脚本/文档 | `notebooks/scripts/ipt_range_time_movement.py`（复用其加载/补缺/IFFT/range-Doppler）、`docs/reports/ipt_range_time_movement_qa.md` |
| 本 plan 定位 | 数据 QC / 可视化阶段，不是分类实验 |

---

## 2. 物理与变量

与 `ipt_range_time_movement.py` 完全一致，不新增物理假设。

### 2.1 可用观测量

| 变量/表示 | 是否使用 | 理由 |
|-----------|----------|------|
| 复数 `H(f)`（本地 I/Q，约 51 tone） | ✅ | 步进频原始测量，IPT 内联相位干净 |
| 距离剖面 `R(τ)`（IFFT 后） | ✅ | 定位静态主瓣（约 2.7 m），仅用于裁剪显示 |
| range-time 矩阵（MTI 后） | ✅ | 观察单次动作如何随时间展开 |
| range-Doppler 图 | ✅ | 观察动作节律（微多普勒） |
| 主瓣相位解调位移谱 | ✅ | 微多普勒谱峰频率 / 频段能量比 |
| 主瓣残留幅度 RMS | ✅ | 补 Doppler 不足（快动作幅度结构） |

### 2.2 不使用的变量及原因

- **距离维（range）不用于分类/区分**：约 2 m 分辨率下所有动作落同一主瓣，无距离迁移（`ipt_range_time_movement_qa.md` §1 已确认）。
- **`remote/local/total amplitudes`**：IPT 无 remote 幅值，不适用呼吸 CS 三变量框架。
- **单端相位**：IPT 已内联抵消 LO 漂移，无需 PCT 向量乘法。

### 2.3 符号约定（沿用既有脚本）

| 符号 | 含义 |
|------|------|
| `H(f)` | 步进频复数信道响应 |
| `R(τ)` | 距离剖面（IFFT 后，τ 为双程时延） |
| `fs` | 慢时间采样率（约 33.33 Hz） |
| `disp_rms_cm` / `disp_pp_cm` | 主瓣相位解调位移的 RMS / 峰峰值（等效 cm） |
| `spec_peak_hz` | 位移谱谱峰频率 |
| `breath_band_ratio` / `motion_band_ratio` | 0.10–0.40 Hz / 0.50–5 Hz 能量占比 |

---

## 3. 算法步骤

### 3.0 总流程图（强制）

```text
IPT frames (JSONL): 每帧 H(f)=I+jQ，约 51 tone，record_type="frame"
  + events: action_start / action_end / external_spike
  │
  ▼
[load_ipt] 分离 frame 与 event（复用 ipt_range_time_movement.py）
  │
  ▼
[parse_action_pairs] 按时间顺序配对 action_start→action_end
  跳过孤立/不成对的标记（误点），只保留完整 start/end 对
  │
  ▼
[group_by_spike_or_gap] 把连续重复归组：
  组边界 = 遇到 external_spike，或 相邻 end→start 间隔 > gap_thr（默认 10 s，可配）
  │
  ▼
[apply_label_manifest] 按「文件 → 组序」贴手势标签（从 config/ipt_gesture_manifest.json 读，不硬编码）
  │
  ▼
对每个手势的每个重复：
  [slice_time] 取该 start/end 对内的帧（可留前后 pad，默认 0.5 s，可配）
    │
    ▼
  [interpolate_slow_time] 慢时间补缺 + 均匀重采样（dt=0.030 s）
    │
    ▼
  [range_profiles] 静态径抑制 → IFFT → 距离剖面
    │
    ├─► range-time（MTI 后 |CIR|）
    ├─► range-Doppler（MTI 后沿慢时间 FFT，±2.5 Hz）
    └─► 主瓣相位解调 → 位移谱（0–8 Hz）
    │
    ▼
  每重复提取 QC 数值：disp_rms_cm / disp_pp_cm / spec_peak_hz /
    breath_band_ratio / motion_band_ratio / 残留 RMS
  │
  ▼
出图：每文件一张汇总（各重复的位移谱叠加 + 代表性重复的 range-time / range-Doppler）
  + 逐手势的 QC 数值表（JSON）
```

### 3.1 事件解析与配对

- 读 `record_type == "event"` 的记录，按 `nearest_t_dev_ms` 排序。
- 顺序扫描：`action_start` 后紧跟的 `action_end` 组成一对；若两个 `action_start` 连续出现（中间没有 `action_end`），丢弃前一个（误点），从下一个 `action_start` 重新开始配对。
- 只保留 `label` 为 `action_start`/`action_end`/`external_spike` 三类；其它未知 label 记入日志但不参与配对。

### 3.2 分组与标签

分组规则（按用户采集协议）：

1. 遇到 `external_spike` → 组边界（spike 不归属任何组）。
2. 相邻重复的「上一 `action_end` → 下一 `action_start`」间隔 > `gap_thr`（默认 10 s，可配）→ 也视为组边界。**这是 230734 的特殊情况**（右划到左 / 拍手之间无 spike，靠 ≈21 s 间隔切分）。
3. 组标签来自 manifest，按「文件 + 组序」匹配，**不硬编码在脚本里**。

### 3.3 分段参数

| 参数 | 值 | 说明 |
|------|-----|------|
| 慢时间 dt | 0.030 s | 与既有脚本一致，fs ≈ 33.33 Hz |
| 前后 pad | 0.5 s（可配） | 取 start/end 对前后各留一点，覆盖起手/收手 |
| gap_thr | 10 s（可配） | 无 spike 时的组边界阈值 |
| 显示 range 窗口 | 主瓣 ±6 m | 与既有脚本一致 |

### 3.4 可视化内容（每个手势）

复用 `ipt_range_time_movement.py` 的 `process_segment` 输出，逐手势组织成：

1. **位移谱叠加图**：该手势所有重复的位移谱叠加（看组内一致性）。
2. **代表性重复的 range-time 图**（MTI 后）。
3. **代表性重复的 range-Doppler 图**（±2.5 Hz）。
4. （可选）**静态主瓣距离剖面**，确认主瓣位置稳定。

### 3.5 QC 数值

每重复输出并汇总：`range_static_m`、`disp_rms_cm`、`disp_pp_cm`、`spec_peak_hz`、`breath_band_ratio`、`motion_band_ratio`、`mti_bin_rms`、`frac_dphi_near_nyquist`。这些数值用于判断手势是否干净（如位移谱峰是否稳定落在同一频点、组内方差是否过大）。

---

## 4. Baseline 对比

**本节不适用。** 本 plan 是 QC/可视化阶段，不训练分类器、不报 accuracy/F1，因此不设 B0/B1 基线。基线对比（B0 仅幅值 / B1 朴素 Doppler / T0 融合）延后到 `ipt_fast_action_plan.md` §4 执行，本 plan 的 QC 数值和可视化图是后续选基线/切特征的前置依据。

---

## 5. 评估设计

### 5.1 数据

| 采集记录 | 手势（组序 → 标签） | 预期重复数 |
|----------|---------------------|------------|
| `IPT_frames_all_20261201_230434.jsonl` | 推 / 拉 / 左划到右 | 4 / 6 / 5（用户已确认按实测） |
| `IPT_frames_all_20261201_230734.jsonl` | 右划到左 / 拍手 | 5 / 5（无 spike，靠 gap 切） |
| `IPT_frames_all_20261201_230957.jsonl` | 逆时针画圈 / 顺时针画圈 | 5 / 5 |
| `IPT_frames_all_20261201_231250.jsonl` | 由下到上画Z / 由上到下画Z | 5 / 5 |

### 5.2 指标（QC，非分类）

| 指标 | 说明 |
|------|------|
| 有效重复数 | 每手势成功切出的完整 start/end 对数，应与 manifest 一致 |
| 组内位移谱峰一致性 | 同一手势各重复 `spec_peak_hz` 的分布（median / 离散度） |
| 分频段能量比 | `breath_band_ratio` / `motion_band_ratio` 区分「慢」与「快」手势 |
| 残留幅度 RMS | 幅度时间结构强弱 |

### 5.3 成功标准

| 级别 | 条件 |
|------|------|
| **最低** | 每文件按 manifest 成功切出所有手势、每个手势至少 1 个完整重复出图；QC 数值无 NaN/异常 |
| **理想** | 每个手势 5 次重复的位移谱峰稳定落在同一频点（组内一致），且不同手势在谱峰频率 / 频段能量比上肉眼可分 |
| **失败** | 某手势全部重复的位移谱峰沉入噪声（无稳定谱峰），或分段因事件解析错误而大量错切 |

> 注意：本数据为单受试者、单次采集，所有结论仅限「域内可行性」，不声称跨人/跨环境。

---

## 6. 实现要点

### 6.1 建议文件

| 类型 | 路径 |
|------|------|
| 标签 manifest（新建） | `config/ipt_gesture_manifest.json`（文件 → 组序 → 手势名 → 预期重复数） |
| 实验脚本（新建） | `notebooks/scripts/ipt_gesture_visualization.py` |
| 复用模块 | `ipt_range_time_movement.py` 的函数，**不修改该文件**，直接 import 或复制到新脚本顶部 |

### 6.2 复用 API

```python
from notebooks.scripts.ipt_range_time_movement import (
    load_ipt, interpolate_slow_time, range_profiles,
    slice_time, crop_range, db20, displacement_cm, spectrum_db,
    band_power_ratio, process_segment,
)
```

新增函数（写在新脚本内，或抽到 `src/ble_analysis/ipt_action.py`）：

```python
def parse_action_pairs(events) -> list[dict]:
    """顺序扫描事件，配对 action_start→action_end，丢弃孤立标记；
    返回 [{'start_ms':…,'end_ms':…}] 列表。"""

def group_by_spike_or_gap(events, gap_thr_s=10.0) -> list[list[dict]]:
    """把成对的重复归组：遇到 external_spike 或 end→start 间隔 > gap_thr 即切组。
    返回组列表，每组是若干重复的列表。"""

def apply_manifest(groups, manifest_entry) -> dict:
    """按文件 + 组序贴手势名；组数与 manifest 声明不一致时告警。"""
```

### 6.3 接口草案

```python
def visualize_gestures(data_path, manifest, gap_thr_s=10.0, pad_s=0.5) -> dict:
    """输入 JSONL 路径 + manifest；输出每手势的 QC 数值 dict + 保存的图路径列表。"""
```

### 6.4 不做的事

- 不训练分类器、不报 accuracy/F1（延后到 `ipt_fast_action_plan.md`）。
- 不修改 `ipt_range_time_movement.py`（原脚本保持可用）。
- 不把标签硬编码在脚本内（必须读 manifest）。
- 不在 plan 阶段写完整实现代码。

---

## 7. 预期产出

| 产出 | 路径 |
|------|------|
| 标签 manifest | `config/ipt_gesture_manifest.json` |
| 逐文件汇总图 | `outputs/figures/ipt_gesture_{file}_{gesture}_*.png` |
| 数值结果 | `outputs/reports/ipt_gesture_visualization_summary.json` |
| 验证报告 | `docs/reports/ipt_gesture_visualization_report.md` |

### 7.1 建议运行命令

```bash
python notebooks/scripts/ipt_gesture_visualization.py
```

---

## 8. 验证状态与保留问题

> 由 **执行 Agent** 在实验后更新本节。

| 字段 | 内容 |
|------|------|
| **验证状态** | 已完成 |
| **实际脚本** | `notebooks/scripts/ipt_gesture_visualization.py` |
| **报告链接** | `docs/reports/ipt_gesture_visualization_report.md` |
| **一句话结论** | 四份记录按 manifest 切出全部 45 次重复且无 NaN；位移谱峰只在少数慢手势上组内稳定，不能单靠谱峰频率区分 9 个手势。 |

### 保留问题

| ID | 问题 | 备注 |
|----|------|------|
| Q1 | 230434 推/拉实测重复数为 4/6，与用户描述「推5/拉5」不符 | ✅ 用户已确认：按实测 4 推 / 6 拉 / 5 左划到右 处理 |
| Q2 | 230734 右划到左/拍手之间无 `external_spike` | ✅ 用户已确认：采集时忘记点 spike，按描述切为两个动作；`gap_thr` 默认 10 s 可用 |
| Q3 | 231250「由下到上画Z，1」中的「1」含义 | ✅ 用户已确认：笔误，两动作各 5 次 |
| Q4 | 动作集与 `ipt_fast_action_plan.md` §1 的「6 手势」不同，实际 9 个（含左/右划、顺/逆时针画圈、上/下 Z 方向变体） | 后续分类 plan 的动作集需据此更新 |
| Q5 | 手势方向（左→右 / 右→左、顺/逆时针、上/下 Z）在 Doppler 上是否可辨，取决于正负频率含义是否已标定 | 参见 `ipt_range_time_movement_qa.md` §3：相位正负尚未用已知靠近/远离标定。本次只看单边位移谱：左右划、顺逆时针的谱峰中位几乎重合；上下 Z 的中位谱峰不同，但「由上到下」组内极差 0.91 Hz |

### 执行结果

状态：已完成

实际产出路径：
- 脚本：`notebooks/scripts/ipt_gesture_visualization.py`
- 标签：`config/ipt_gesture_manifest.json`
- 数值结果：`outputs/reports/ipt_gesture_visualization_summary.json`
- 图表：`outputs/figures/ipt_gesture_*.png`（9 张逐手势 + 1 张跨手势谱 + 3 张 3×3 总图：时频谱 / 时间–距离 / 距离–多普勒）
- 报告：`docs/reports/ipt_gesture_visualization_report.md`

结论摘要：最低成功标准达到（组数、重复数与 manifest 一致，QC 无 NaN）。理想标准未达到：约 1.4–4 s 的动作窗使谱分辨率约 0.2–0.4 Hz，推/拉的谱峰在 1–3 Hz 间跳动；方向相反的划与画圈在谱峰频率上分不开。

遗留问题：Q4、Q5 仍留给后续分类 plan。分类特征不宜只用 `spec_peak_hz`。有符号时频谱已写入报告 §4.5，正负号仍未标定。

---

## 9. 给执行 Agent 的首条指令

> 请按 `docs/plans/ipt_gesture_visualization_plan.md` 实现 §3 分段 + 可视化 + QC，先建 `config/ipt_gesture_manifest.json`（读 §5.1 的映射，不硬编码标签），复用 `ipt_range_time_movement.py` 的加载/IFFT/range-Doppler 函数，使用 `docs/templates/algorithm_validation_report.md` 撰写 `docs/reports/ipt_gesture_visualization_report.md`，并回填本 plan §8。
