# IPT range-time 静态去除对比（MTI 变体）— 实现计划

> **来源**：`docs/reports/ipt_gesture_visualization_report.md` §4.4–4.5、`docs/reports/ipt_range_time_movement_qa.md` §2、`notebooks/scripts/ipt_range_time_movement.py`（`process_segment`）  
> **目标报告**：`docs/reports/ipt_mti_comparison_report.md`（模板：`docs/templates/algorithm_validation_report.md`）  
> **建议 plan 路径**：`docs/plans/ipt_mti_comparison_plan.md`  
> **日期**：2026-12-22  
> **验证状态**：已完成

---

## 1. 动机与背景

上一轮 QC（`ipt_gesture_visualization_report.md`）的结论是：位移谱峰 `spec_peak_hz` 不能单独区分 9 个手势（推/拉组内极差 > 2 Hz，左右划、顺逆时针峰频中位差 < 0.05 Hz）。追查 `process_segment` 后确认一个信号路径问题：位移谱取自 `cir_raw[i_static]`（原始信号在静态主瓣 bin），而 range-time / range-Doppler / 有符号时频谱已经走了 `cir_mti`（减均值 MTI）。但 `cir_mti` 用的静态去除是最弱的一档「减均值」——只挖掉零频直流，躯干的呼吸（0.1–0.4 Hz）和身体晃动仍残留，可能盖过主瓣里手部那个更弱的短时回波。

本 plan 只做一步可视化 QC：在 range-time 图上并排比较「减均值」与「一阶差分（2-pulse canceller）」两档静态去除，判断后者能否让手部短时亮斑更清晰、慢手势是否被误伤。这是决定「后续分类特征要不要从 raw 静态 bin 位移谱换到 MTI 路径」的前置一步，不碰分类器、不改任何特征定义。

| 项目 | 说明 |
|------|------|
| 问题 | range-time 图在更强静态抑制（一阶差分）下，是否比减均值更清晰地露出主瓣内手部短时回波 |
| 相关脚本/文档 | `ipt_range_time_movement.py`（`process_segment` 的 `cir_mti`）、`ipt_gesture_visualization.py`（`save_gallery_3x3` 的 `range_time` 分支） |
| 本 plan 定位 | 数据 QC / 可视化变体，不是分类实验 |

---

## 2. 物理与变量

### 2.1 可用观测量（本次只涉及 range-time）

| 变量/表示 | 是否使用 | 理由 |
|-----------|----------|------|
| `cir_mti`（减均值 MTI 后 \|CIR\|） | ✅（左列） | 现有静态去除，作为对照基准 |
| `cir_diff`（一阶差分 MTI 后 \|CIR\|） | ✅（右列） | 待测：更强的低频抑制 |
| 静态主瓣 `range_static_m` | ✅（标注） | 画青线定位，比较亮斑是否仍贴主瓣 |
| 位移谱 / `spec_peak_hz` / band ratio | ❌ 本次不动 | 特征路径问题留到下一轮，本轮只看 range-time 图 |

### 2.2 两档静态去除的物理区别

- **减均值**：`x[n] − mean(x)`，只精确去掉零频（直流 / 静止直达径），呼吸、身体晃动这些近直流低频会残留。
- **一阶差分（2-pulse canceller）**：`y[n] = x[n] − x[n−1]`，在零频处零响应、低频平滑衰减，是标准雷达 MTI。不设硬截止，慢手势（画圈 / Z 约 0.2–0.45 Hz）只是被压、不会被抹掉；硬高通（如 0.5 Hz）会把慢手势当静态删掉，故本轮不用。

### 2.3 符号约定

| 符号 | 含义 |
|------|------|
| `h_seg` | 分段后的复数慢时间信道响应（频率 × 慢时间） |
| `cir_mti` | `IFFT(h_seg − mean(h_seg))`，减均值 MTI 距离剖面 |
| `cir_diff` | `IFFT(diff(h_seg, axis=1))`，一阶差分 MTI 距离剖面 |
| `rng` | 双程距离轴（m） |

---

## 3. 算法步骤

### 3.0 总流程图（强制）

```text
IPT 手势 JSONL + events + manifest（复用 ipt_gesture_visualization.py 已有一切分段逻辑）
  │
  ▼
对每个手势的每个重复（复用 process_repetition）:
  [slice_time] → h_seg（复数，频率 × 慢时间）
  [interpolate_slow_time]（已有）
  │
  ├─► cir_mti = IFFT(h_seg − mean(h_seg))          # 减均值（左列，已有 result["cir_mti"]）
  │      [模块: ipt_range_time_movement.range_profiles]
  │      [维度: 距离单元 × 慢时间]
  │
  └─► cir_diff = IFFT(diff(h_seg, axis=1))         # 一阶差分（右列，新增）
         [模块: np.diff + ipt_range_time_movement.range_profiles]
         [维度: 距离单元 × 慢时间，长度与 cir_mti 对齐]
  │
  ▼
save_gallery_range_time_mti_compare:
  9 行（手势）× 2 列（减均值 / 一阶差分）
  每格 crop_range(±6 m) + db20 自归一化；青线标 range_static_m
  │
  ▼
输出: outputs/figures/ipt_gesture_gallery_range_time_mti_compare.png
```

### 3.1 一阶差分的实现要点

在 `process_repetition` 内（`h_seg` 已在作用域）追加，**不修改 `ipt_range_time_movement.py`**：

```python
cir_diff, _ = ipt.range_profiles(np.diff(h_seg, axis=1, prepend=h_seg[:, :1]))
result["cir_diff"] = cir_diff
```

用 `prepend=h_seg[:, :1]` 保持与 `cir_mti` 同长度，时间轴无需调整。

**关键约束**：一阶差分必须作用在**复数**慢时间 `h_seg` 上，不能作用在 `|h_seg|` 或 `|CIR|` 上（后者丢相位，出来的不是真 MTI）。

### 3.2 对比图布局

- 9 行（手势）× 2 列（减均值 / 一阶差分），每格只画该手势时间顺序上的中位重复（`representative_rep_index`，同现有 gallery）。
- 复用 `_gallery_range_window` 的 ±6 m 范围与 `ipt.db20` 各自对自身峰值归一化。
- 标题标「手势 · 重复 i/n」；青线标 `range_static_m`；图题说明两列各是什么静态去除。

---

## 4. Baseline 对比

本节不适用（不训练分类器、不报准确率）。对照基准 = 现有「减均值」`cir_mti`（即 `ipt_gesture_gallery_range_time.png` 的左列来源），待测 = 「一阶差分」`cir_diff`（右列）。判断方式是肉眼比较两列亮斑结构，不是数值指标。

---

## 5. 评估设计

### 5.1 数据

| 记录 | 手势（组序） | 预期重复 |
|------|--------------|----------|
| `IPT_frames_all_20261201_230434.jsonl` | 推 / 拉 / 左划到右 | 4 / 6 / 5 |
| `IPT_frames_all_20261201_230734.jsonl` | 右划到左 / 拍手 | 5 / 5 |
| `IPT_frames_all_20261201_230957.jsonl` | 逆时针画圈 / 顺时针画圈 | 5 / 5 |
| `IPT_frames_all_20261201_231250.jsonl` | 由下到上画Z / 由上到下画Z | 5 / 5 |

标签沿用 `config/ipt_gesture_manifest.json`。

### 5.2 指标（纯肉眼 QC，非数值）

| 指标 | 说明 |
|------|------|
| 亮斑清晰度 | 右列推 / 拉 / 划的短时亮斑是否更窄、更贴动作时段 |
| 慢手势保留 | 画圈 / Z（0.2–0.45 Hz）在右列是否仍留得住、未被压没 |
| 主瓣一致性 | 两列亮斑是否仍贴 `range_static_m` 青线（无距离迁移） |

### 5.3 成功标准

| 级别 | 条件 |
|------|------|
| **最低** | 出一张 9×2 并排图，两列归一化一致、无 NaN |
| **理想** | 右列手部短时亮斑明显比左列更清晰，且慢手势未被误伤 |
| **失败** | 一阶差分下慢手势亮斑消失，或右列无任何可见结构 |

---

## 6. 实现要点

### 6.1 建议文件

| 类型 | 路径 |
|------|------|
| 实验脚本（修改） | `notebooks/scripts/ipt_gesture_visualization.py` |
| 复用模块（不修改） | `notebooks/scripts/ipt_range_time_movement.py` |
| 标签 | `config/ipt_gesture_manifest.json`（沿用） |

### 6.2 复用 API

```python
from notebooks.scripts.ipt_range_time_movement import range_profiles, crop_range, db20
```

### 6.3 接口草案

```python
def save_gallery_range_time_mti_compare(rows, fs) -> Path:
    """9 行 × 2 列；左列 |cir_mti|，右列 |cir_diff|；输出 *_range_time_mti_compare.png"""
```

### 6.4 不做的事

- 不修改 `ipt_range_time_movement.py`。
- 不改 `spec_peak_hz` / `breath_band_ratio` / `motion_band_ratio` 特征路径。
- 不训练分类器、不报准确率。
- 不加 0.5 Hz 高通（会误伤慢手势），留作后续可选。

---

## 7. 预期产出

| 产出 | 路径 |
|------|------|
| 对比图 | `outputs/figures/ipt_gesture_gallery_range_time_mti_compare.png` |
| 验证报告 | `docs/reports/ipt_mti_comparison_report.md` |
| 数值（复用） | `outputs/reports/ipt_gesture_visualization_summary.json`（本轮不新增数值字段） |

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
| **报告链接** | `docs/reports/ipt_mti_comparison_report.md` |
| **一句话结论** | 一阶差分让推 / 拉 / 右划到左的短时亮斑更清楚，但画圈 / Z 的连续亮斑被竖纹切开；慢手势没有被抹掉。 |

实际产出路径：
- 脚本：`notebooks/scripts/ipt_gesture_visualization.py`
- 数值结果：`outputs/reports/ipt_gesture_visualization_summary.json`（复用，无新 QC 字段）
- 图表：`outputs/figures/ipt_gesture_gallery_range_time_mti_compare.png`
- 报告：`docs/reports/ipt_mti_comparison_report.md`

结论摘要：最低标准达到。理想标准只部分成立。失败标准未触发。

遗留问题：右列并非全面优于左列，特征路径是否改走 MTI 需另立 plan，并分开评估快 / 慢手势。

### 保留问题

| ID | 问题 | 备注 |
|----|------|------|
| Q1 | 一阶差分若让慢手势亮斑消失，说明低速率下手部微多普勒与呼吸同频，需改用量化特征而非肉眼 | 本次慢手势能量仍在，「消失」未触发；连续亮斑被竖纹切开 |
| Q2 | 是否需要第三列 0.1 Hz 高通（进一步压呼吸） | 一阶差分已把慢手势画成竖纹，本轮不建议再加硬高通 |
| Q3 | 若右列更清晰，下一轮是否把 `spec_peak_hz` / band ratio 特征从 raw 静态 bin 位移谱换到 MTI 路径 | 右列并非全面更清晰；若换特征需分快 / 慢手势，另立 plan |

---

## 9. 给执行 Agent 的首条指令

> 请按 `docs/plans/ipt_mti_comparison_plan.md` 修改 `notebooks/scripts/ipt_gesture_visualization.py`（不碰 `ipt_range_time_movement.py`），新增一阶差分 `cir_diff` 与 9×2 对比图，运行 `python notebooks/scripts/ipt_gesture_visualization.py`，产出 `outputs/figures/ipt_gesture_gallery_range_time_mti_compare.png`，使用 `docs/templates/algorithm_validation_report.md` 撰写 `docs/reports/ipt_mti_comparison_report.md`，并回填本 plan §8。
