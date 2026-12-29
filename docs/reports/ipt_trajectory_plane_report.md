# IPT 四种轨迹的水平与垂直对照 — 验证报告

> **Plan**：[`docs/plans/ipt_trajectory_plane_plan.md`](../plans/ipt_trajectory_plane_plan.md)  
> **脚本**：`notebooks/scripts/chFusion_ipt_trajectory_plane.py`（核心模块：`src/ble_analysis/ipt_trajectory_plane.py`）  
> **场景**：`config/scenarios/ipt_trajectory_plane_20261229.json`  
> **日期**：2026-12-30  
> **状态**：已完成（单日、每组合一份文件的探索）

---

## 1. 目标与假设

本轮只回答：同一批 2026-12-29 记录里，水平组是否比垂直组更容易分开四种轨迹；总分是不是只来自圆和 Z 的形状差；显式时长和仅时长能否解释结果；换文件和平面后还能否分开。成功标准按 plan §5.2：主方法是进度 I/Q 展平后的类别平衡线性 SVM（`C=1`）。同文件拆次只估计同批重复可分性，不写成独立会话泛化。

| ID | 假设 | Plan 引用 |
|----|------|-----------|
| H-plane | 水平组四分类 macro-F1 高于垂直组 | §5.2.5 |
| H-pair | 四分类优势是否集中在某一方向对 | §5.1 |
| H-time | 显式时长或仅时长能否单独预测标签 | §4.1、§5.2.3–4 |
| H-cross | 换平面和文件后动作仍可分 | §5.1 |
| H-model | 传统模型和 1D/2D CNN 是否改变上述比较 | §4.2 |

---

## 2. 方法摘要

只读本地 `ipt_combined_iq`。每次动作、每个频点对有效 I、Q 分别去均值，得到 `M`。帧时间近似频点时间，帧内扫频顺序仍未知。`233010` 第 6 对只留在事件和覆盖表，不进入拟合、选参或计分。

| 项目 | 内容 |
|------|------|
| 观测量 | 本地复信号 `H_k=I+jQ`，物理编号 0…74，结构缺口 21…23，72 个可用频点 |
| 主输入 | 20 格进度 I/Q，展平后线性 SVM，`C=1`，`class_weight=balanced` |
| 其他输入 | 四段统计、进度幅值、变长 I/Q、真实秒轴 0.25 s 格、双边慢时间多普勒 `9×10` |
| 其他分类器 | RBF SVM、随机森林（种子 11/23/47）、DTW+1NN、1D CNN、2D CNN |
| 负对照 | 多数类、仅时长、时长最近邻、帧数/间隔/缺测、进度掩码、重复序号 |
| 滑窗 / BPM | 不适用。呼吸三场景、η、ρ、模态门控均未使用 |

双边慢时间多普勒是第二阶段输入，不是原始 I/Q。它沿真实秒轴、从动作起点排 0.5 s Hann 窗、步长 0.1 s，只保留整窗落在同一连续段内的频点，在 −8…+8 Hz 每 2 Hz 取功率，跨有效频点等权平均后落入 10 个进度格，再做 `log1p`。线性 SVM 和 RBF SVM 使用展平后的同一矩阵，2D CNN 使用单通道 `9×10`。

---

## 3. 实验设置

| 场景 ID | 数据文件 | 备注 |
|---------|----------|------|
| `232852` | `D:/Work/atomic/blecs_data/IPT_frames_all_20261229_232852.jsonl` | 顺时针画圈，水平，5 对 |
| `232603` | `..._232603.jsonl` | 顺时针画圈，垂直，5 对 |
| `233216` | `..._233216.jsonl` | 逆时针画圈，水平，5 对 |
| `233010` | `..._233010.jsonl` | 逆时针画圈，垂直，6 对；第 6 对排除 |
| `233817` | `..._233817.jsonl` | 正向画 Z，水平，5 对 |
| `233321` | `..._233321.jsonl` | 正向画 Z，垂直，5 对 |
| `233929` | `..._233929.jsonl` | 反向画 Z，水平，5 对 |
| `233515` | `..._233515.jsonl` | 反向画 Z，垂直，5 对 |

- **标签**：`label_source=collector_file_map`。顺逆时针观察视角、反向 Z 是否原路倒序、各文件是否独立重启，仍按原名记录，未改映射。
- **划分**：平面内主划分用第 1、3、5 次训练，第 2、4 次验证。另有 10 种同步序号划分。跨平面用整组 20/20，训练文件与验证文件无交集。
- **Baseline**：本批主对照是进度 I/Q 线性 SVM，负对照见上表。不改呼吸 chFusion 指标。
- **指标**：宏平均 F1、正确数/总数、准确率、逐类召回、覆盖、含拒判列的混淆矩阵。
- **环境**：`.\.venv\Scripts\python.exe`，Python 3.11.9，numpy 1.24.3，sklearn 1.7.2，torch 2.3.0，CUDA 12.1，RTX 3060 Ti。`pip check` 通过。
- **命令**：

```powershell
.\.venv\Scripts\python.exe notebooks/scripts/chFusion_ipt_trajectory_plane.py --config config/scenarios/ipt_trajectory_plane_20261229.json
```

CNN 在 GPU 上训练。`AdaptiveAvgPool` 的 CUDA 反向没有确定性实现，因此确定性算法以 `warn_only=True` 运行，并记录了该限制。种子、cuDNN deterministic 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 已写入结果。

事件核对 41 对，时长与 plan 表一致，无漏标、乱序或时间回退。建模样本 40 个。自检通过，预测表回读后 macro-F1 与内存结果一致。

---

## 4. 结果

### 4.1 主结果表

数字来自 `outputs/reports/ipt_trajectory_plane_results.json`。主划分每平面验证 8 次。随机森林和 CNN 给出三个种子。

| 输入与分类器 | 水平主划分 macro-F1 | 垂直主划分 macro-F1 | 水平十折均值 | 垂直十折均值 |
|---|---:|---:|---:|---:|
| 四段统计 → 线性 SVM | 1.000 | 1.000 | 0.910 | 0.922 |
| **进度 I/Q → 线性 SVM（主方法）** | **1.000** | **1.000** | **1.000** | **0.987** |
| 进度幅值 → 线性 SVM | 1.000 | 1.000 | 1.000 | 0.962 |
| 进度 I/Q → RBF SVM | 1.000 | 1.000 | 0.987 | 0.933 |
| 进度 I/Q → 随机森林（种子均值） | 1.000 | 1.000 | 1.000 | 1.000 |
| 进度 I/Q → DTW+1NN | 1.000 | 1.000 | 1.000 | 1.000 |
| 变长 I/Q → DTW+1NN | 1.000 | 1.000 | 1.000 | 1.000 |
| 进度 I/Q → 1D CNN（种子均值） | 1.000 | 1.000 | 0.964 | 0.947 |
| 进度幅值 → 1D CNN（种子均值） | 0.867 | 1.000 | 0.863 | 0.915 |
| 真实秒轴 I/Q → 线性 SVM | 0.742 | 1.000 | 0.913 | 0.933 |
| 仅时长 → 线性 SVM | 0.300 | 0.071 | 0.363 | 0.085 |
| 多数类 | 0.100 | 0.100 | — | — |
| 双边多普勒 → 线性 SVM | 0.225 | 0.200 | 0.227 | 0.230 |
| 双边多普勒 → 2D CNN（种子均值） | 0.100 | 0.192 | 0.211 | 0.214 |

主划分两边都是 8/8，拒判 0。进度 I/Q 线性 SVM 的十折平面差值为：主划分 0，其余 9 折中 8 折为 0，`val_12` 为 +0.133（水平 1.000，垂直 0.867）。差值均值 0.013，中位数 0，范围 0 至 0.133，正 1、零 9、负 0。`val_12` 的唯一错误是垂直顺时针第 1 次被判成反向 Z。

按 plan 的符号规则，主划分差值为 0，十折均值虽为正但含大量零折，记为**趋势持平，不写成水平组稳定更高**。

### 4.2 方向对、时长和负对照

| 任务 | 平面 | 进度 I/Q 线性 SVM 十折均值 | 仅时长线性 SVM 十折均值 |
|---|---|---:|---:|
| 顺逆圈 | 水平 | 1.000 | 0.387 |
| 顺逆圈 | 垂直 | 1.000 | 0.223 |
| 正反 Z | 水平 | 1.000 | 0.867 |
| 正反 Z | 垂直 | 1.000 | 0.323 |

水平正向 Z 的标记时长是 3.00–3.45 s，反向 Z 是 3.57–4.11 s，范围无交集。对该组写明**时长与方向混杂**。主划分里仅时长把水平正反 Z 判对 3/4，只有反向 Z 的 3.57 s 被判成正向。顺逆圈的时长范围有交集，仅时长明显弱于进度特征。

主划分上，给四段统计或进度 I/Q 再追加一列时长，水平增量为 0；垂直四段统计反而下降 0.133。真实秒轴相对进度轴，水平主划分下降 0.258，垂直为 0。进度 I/Q 相对仅时长，水平主划分高 0.700，垂直高 0.929。掩码和重复序号的主划分 macro-F1 都是 0.100，不能单独预测标签。

### 4.3 跨平面

| 方向 | 进度 I/Q 线性 SVM | 进度幅值线性 SVM | 四段统计线性 SVM | 仅时长 | 多数类 | 多普勒线性 SVM |
|---|---:|---:|---:|---:|---:|---:|
| 水平训练 → 垂直验证 | 0.048（2/20） | 0.335（10/20） | 0.100（5/20） | 0.269 | 0.100 | 0.291 |
| 垂直训练 → 水平验证 | 0.200（4/20） | 0.585（13/20） | 0.109（5/20） | 0.278 | 0.100 | 0.282 |

进度 I/Q 换平面后，顺逆时针和正反 Z 都大量对调或落到 Z。进度幅值保留了更多圆与正向 Z，但顺时针在两个方向都被判成其他类。跨平面成绩不用于比较哪个平面内部更好。文件和平面同时改变，不能拆开两者的贡献。

### 4.4 多普勒覆盖

会话正帧间隔中位数 30 ms，奈奎斯特频率 16.67 Hz，大于 8 Hz。正负频率、连续段和动作起点排窗的合成自检通过。40 个建模试次中 37 次至少有 1 个有效窗；有效窗中位数 3.5，候选窗中位数 31。三次没有有效窗：`232852_05`、`233817_01`、`233817_02`。空窗试次按拒判计，没有补零。多普勒线性 SVM 和 2D CNN 的平面内十折均值都在 0.13–0.24，接近或低于仅时长和采样统计，没有形成可用的轨迹分类。

40 次 CNN 训练出现训练准确率不低于 0.99 且验证准确率不超过 0.5，集中在多普勒 2D CNN 和少量幅值 1D CNN。进度 I/Q 的 1D CNN 在同文件主划分上与线性 SVM 同为满分，跨平面种子均值只有 0.053 和 0.123。

### 4.5 现象与图

- 同文件重复上，进度 I/Q、进度幅值和 DTW 都能分开四种动作；换文件后进度 I/Q 失效。
- 水平正反 Z 的高分不能排除时长捷径。顺逆圈的仅时长对照弱得多。
- 双边多普勒图已经直接送入 SVM 和 2D CNN。有效窗很少，分类没有超过简单对照。

图：

- `outputs/figures/ipt_trajectory_plane_duration_missing.png`
- `outputs/figures/ipt_trajectory_plane_time_progress_curves.png`
- `outputs/figures/ipt_trajectory_plane_main_confusion.png`
- `outputs/figures/ipt_trajectory_plane_tenfold_delta.png`
- `outputs/figures/ipt_trajectory_plane_direction_duration.png`
- `outputs/figures/ipt_trajectory_plane_cross_plane.png`

### 4.6 缺失与失败

| 项目 | 状态 | 原因 |
|------|------|------|
| 十一类跨日验收 | 未做 | 本计划禁止拼入旧日期 |
| 独立静止参考 | 缺失 | 本批无逐次静止标注 |
| 帧内扫频顺序 | 未核实 | 各频点共用帧时间 |
| 第 6 对 | 排除 | 按确认只留审计，不入模 |
| 多普勒整窗覆盖 | 稀疏 | 中位 3.5 个有效窗，3 次为零 |

没有整折被记成零分。`blocked` 计数为 0。

---

## 5. 结论

### 已验证

- 8 份日志的 41 对标记与采集表一致；第 6 对已从拟合和计分中排除。
- 同文件重复上，进度 I/Q 线性 SVM 的主划分两边都是 8/8。十折里水平全为 1.000，垂直均值为 0.987。
- 水平正反 Z 的标记时长没有交集，仅时长在该二分类上的十折均值达到 0.867。
- 换平面后，进度 I/Q 线性 SVM 的 macro-F1 降到 0.048 和 0.200。

### 仅单场景

- 上述同文件高分只来自 2026-12-29 这一批、每个动作与平面组合一份文件。
- 进度幅值在跨平面上高于进度 I/Q（0.335 和 0.585），仍远未达到同文件水平，且方向没有稳定保留。

### 未证实

- 水平组四分类稳定高于垂直组。主划分差值为 0，十折里 9 折为 0。
- 进度特征识别了轨迹几何，而不是同文件条件或水平正反 Z 的时长差。
- 1D CNN 相对线性 SVM、或 2D CNN 相对展平多普勒，有可复现增益。
- 独立会话泛化、十一类识别和部署效果。

### 已废弃

- 本轮不废弃既有方法，也不把任何分支标成 recommended。

**相对 baseline**：同文件内，进度 I/Q 高于仅时长、多数类、掩码和重复序号。换文件后，进度 I/Q 不高于多数类很多，进度幅值高于进度 I/Q，但仍不能当作可部署结果。

---

## 6. 开放问题与下一步

| ID | 问题 | 建议 |
|----|------|------|
| Q1 | 同文件高分有多少来自文件背景 | 下一批用混合会话，四种动作和两个平面交错 |
| Q2 | 水平正反 Z 的时长没有交叠 | 采集时让正反 Z 的快慢范围交叠 |
| Q3 | 多普勒有效窗太少 | 不把当前 2D CNN 分数解释成谱表示无效的最终结论；先提高连续覆盖 |
| Q4 | 观察视角和反向 Z 路径 | 仍待采集者确认，当前按原名保留 |

---

## 7. 复现

```powershell
.\.venv\Scripts\python.exe -c "import sys, numpy, scipy, matplotlib, sklearn, torch; print(sys.executable, sys.version, numpy.__version__, scipy.__version__, matplotlib.__version__, sklearn.__version__, torch.__version__, torch.version.cuda, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe notebooks/scripts/chFusion_ipt_trajectory_plane.py --config config/scenarios/ipt_trajectory_plane_20261229.json
```

| 产出 | 路径 |
|------|------|
| 数值汇总 | `outputs/reports/ipt_trajectory_plane_results.json` |
| 事件 / 覆盖 / 划分 / 预测 / 差值 | `outputs/reports/ipt_trajectory_plane_{events,coverage,splits,predictions,paired}.csv` |
| 特征 | `outputs/reports/ipt_trajectory_plane_features.npz` |
| 图表 | `outputs/figures/ipt_trajectory_plane_*.png` |
| 本报告 | `docs/reports/ipt_trajectory_plane_report.md` |

`outputs/` 按仓库规则不入库。

### Git 差异摘要

本轮新增：

- `config/scenarios/ipt_trajectory_plane_20261229.json`
- `src/ble_analysis/ipt_trajectory_plane.py`
- `notebooks/scripts/chFusion_ipt_trajectory_plane.py`
- `docs/reports/ipt_trajectory_plane_report.md`
- `docs/plans/ipt_trajectory_plane_plan.md` 的验证状态回填

未纳入本轮：`.duck/`、`AGENTS.md`、`docs/plans/ipt_gesture_features_plan.md`、`docs/plans/ipt_iq_filtering_plan.md`、`docs/reports/ipt_diagnostic_correction_gesture_features_review.md`。未执行 git commit。

---

## 8. Plan 回填（执行 Agent 更新 plan 末尾）

- **验证状态**：已完成
- **实际脚本**：`notebooks/scripts/chFusion_ipt_trajectory_plane.py`
- **结论一句话**：同文件重复可以被进度 I/Q 分开，但主划分上水平并不高于垂直；换平面后进度 I/Q 失效，水平正反 Z 还与时长混杂。

## Self Check

- Plan read: yes
- Baseline confirmed: yes
- Scenario JSON used: yes
- Script executed: yes
- Results generated: yes
- Figures generated: yes
- Report generated: yes
- Plan updated: yes
- Hardcoded frame index risk: no
- Baseline changed: no
- Metric definition changed: no
- Ready to commit: yes
