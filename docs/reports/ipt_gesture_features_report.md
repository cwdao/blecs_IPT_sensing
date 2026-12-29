# IPT 十一类手势特征提取与跨日分类 — 验证报告

> **Plan**：[`docs/plans/ipt_gesture_features_plan.md`](../plans/ipt_gesture_features_plan.md)  
> **脚本**：`notebooks/scripts/chFusion_ipt_gesture_features.py`（核心模块：`src/ble_analysis/ipt_gesture_features.py`）  
> **场景**：旧批次 `config/scenarios/ipt_amp_phase_20261223.json`；新十一类场景路径 `[待确认]`  
> **日期**：2026-12-29  
> **状态**：部分完成

---

## 1. 目标与假设

本轮先完成 P0 诊断修正，再为十一类手势分类准备接口、自检和旧批次覆盖。H1–H3 需要两天四会话的独立确认标签和合法留日折，当前不能验收。成功标准是：修正报告独立可复现；混合标签不会因漏标整体错位；旧批次只作覆盖诊断；无合法折时不训练、不写假预测。

| ID | 假设 | Plan 引用 |
|----|------|-----------|
| P0 | 严格窗、完整谱窗、固定孔径和同条件采样修正后，旧观察能否保留 | §1、[诊断修正计划](../plans/ipt_diagnostic_correction_plan.md) |
| H1 | 短时谱保留了比四段统计更多的可分类结构 | §1 |
| H2 | 小网络能提取线性分类器未利用的信息 | §1 |
| H3 | 有符号信息与频点身份有助反向动作 | §1 |

---

## 2. 方法摘要

P0 使用独立修正入口，不覆盖 12 月 23 日旧产物。P1 新增混合事件索引：提示表不是真值，确认记录按事件锚点配对，漏标只隔离该次。分类变换只在训练折拟合。旧批次一类一文件，标签保持文件级诊断用途。

| 项目 | 内容 |
|------|------|
| 观测量 | IPT 本地复数 `H_k[n]`，物理编号 0…74，结构缺口 21…23 |
| 核心窗 / 帧对 / STFT | 与 P0 修正版共用：`[t_s,t_e)`、严格相邻原始帧对、完整 0.5 s Hann 窗 |
| 标签 | 新数据必须有独立确认；旧批次 `label_source=file_level_old_batch` |
| 分类 | 无合法折，不训练 A–F，不报 accuracy / F1 |
| 测距 / 行程 | 主线 B 挂起，本轮不执行 |

---

## 3. 实验设置

| 场景 ID | 数据文件 | 备注 |
|---------|----------|------|
| ipt_20261223 | `D:/Work/atomic/blecs_data/IPT_frames_all_20261223_*.jsonl` 共 7 个 | 35 次，一类一文件，只作覆盖诊断 |
| 新十一类混合采集 | 尚未交接 | 提示表 440 行均未填 `actual_gesture` |

- **P0 报告**：[`docs/reports/ipt_diagnostic_correction_report.md`](ipt_diagnostic_correction_report.md)
- **Baseline**：本阶段不比较分类方法。旧六类 / 低采样率任务因协议不同，只登记为后续阻塞项。
- **指标**：自检通过项、旧批次完整谱窗 tone 数、实测时长。BPM、η、ρ 不适用。
- **命令**：
  - `python notebooks/scripts/chFusion_ipt_diagnostic_correction.py --config config/scenarios/ipt_amp_phase_20261223.json`
  - `python notebooks/scripts/chFusion_ipt_gesture_features.py --stage audit`

当前默认解释器为 WindowsApps Python 3.11.9，有 numpy / scipy / matplotlib，无 sklearn、无 torch。Anaconda 有 sklearn 1.3.0，仍无 torch。分类阶段需先固定解释器。

---

## 4. 结果

### 4.1 主结果表

**P0 诊断修正**（详见修正报告）

| 项目 | 结果 |
|------|------|
| 自检 / 恒等式 / 帧对上界 | 通过 |
| 旧产物哈希 | 未改变 |
| 推 / 拉 H 有符号旋向中位 | 0.0283 / -0.0529 |
| 完整 0.5 s 谱窗 tone 数中位 | 10 / 72 |
| 35 次整段固定孔径 | 均为 0 |
| 最长相位段 / 核心时长 | 约 0.026–0.074 |

**P1 自检与旧批次覆盖**

| 项目 | 结果 |
|------|------|
| 自检 | 12 项全部通过 |
| 提示表 | 440 行，`actual_gesture` 全空 |
| 旧批次试次 | 35 |
| 完整谱窗 tone 数 | 中位 10，范围 5–24；35 次均至少有 1 个 tone 形成完整窗 |
| 合法分类折 | 0 |
| 预测行 | 0（仅表头） |

旧批次按文件级动作的完整谱窗 tone 数中位：

| 文件级动作 | n | 时长中位 / s | 完整谱窗 tone 数中位 | 最小–最大 |
|------------|--:|-------------:|---------------------:|----------:|
| 单次伸出收回 | 5 | 6.18 | 10 | 8–12 |
| 伸出停顿收回 | 5 | 10.38 | 20 | 12–22 |
| 连续两次推拉 | 5 | 15.014 | 22 | 16–24 |
| 推 | 5 | 5.10 | 11 | 5–12 |
| 拉 | 5 | 4.38 | 9 | 7–10 |
| 左到右 | 5 | 4.38 | 7 | 6–17 |
| 右到左 | 5 | 4.77 | 8 | 5–11 |

数字来自 `outputs/reports/ipt_gesture_features_results.json` 与 `ipt_gesture_features_coverage.csv`。这些中位数与 P0 修正报告中的 H 原点 `stft_H_tone_ok_median` 一致。

### 4.2 与 plan 预期对比

| 预期（Plan） | 实际 | 是否一致 |
|--------------|------|----------|
| P0 先完成，不覆盖旧结果 | 修正报告已写，旧哈希未变 | 是 |
| 新数据到位前做接口、自检、旧批次覆盖 | 已完成 audit 阶段 | 是 |
| 提示表无独立确认不能当真值 | 440 行均未确认，未生成十一类标签 | 是 |
| 无合法折不训练、不写假预测 | `splits` 记阻塞，`predictions` 只有表头 | 是 |
| 收到首会话后做事件和完整窗审计 | 新 JSONL 尚未出现 | 等待外部输入 |
| H1–H3 跨日分类 | 未做 | 按数据条件阻塞 |
| 测距与运动行程 | 未执行 | 按用户要求挂起 |

### 4.3 现象与图

- 旧批次里，较长动作更容易攒出更多完整谱窗 tone。连续两次推拉中位 22，横划约 7–8。这首先是时长和缺测结构，不能读成类别可分。
- 35 次都至少有少数 tone 形成完整 0.5 s 窗，但中位只有 10 / 72。后续 D / E 谱分类必须先报覆盖，不能补零。
- 左到右有一次完整谱窗 tone 数到 17，明显高于同文件其余重复，只说明覆盖波动，不作方向结论。

图：

- `outputs/figures/ipt_gesture_features_old_stft_coverage.png`
- `outputs/figures/ipt_gesture_features_old_duration_vs_coverage.png`

P0 图见修正报告，不在此重复。

### 4.4 缺失与阻塞

| 项目 | 状态 | 原因 |
|------|------|------|
| 新十一类 JSONL 与确认表 | 阻塞 | 采集进行中，路径 `[待确认]` |
| 首会话事件 / 完整窗审计 | 等待 | 无新日志 |
| 留日 / 留会话分类 | 阻塞 | 无两天四会话 |
| 方法 A–F 与捷径 | 阻塞 | 无合法折；默认解释器无 sklearn / torch |
| 逐次 Z | 阻塞 | 旧批次无动作前独立静止确认；新采集卡要求补上 |
| 测距、几何标定、行程 | 不执行 | 主线 B 挂起 |

---

## 5. 结论

| 结论 | 证据强度 |
|------|----------|
| P0 工程修正通过，旧产物未覆盖 | **已验证**（计算检查） |
| 混合标签接口在合成事件上不会因漏标整体错位，提示表不会被自动当真值 | **已验证**（自检） |
| 旧批次完整谱窗只出现在少数 tone 上，且覆盖随时长上升 | **仅单场景** |
| H1 短时谱优于四段统计 | **未证实** |
| H2 小网络有跨日增益 | **未证实** |
| H3 有符号信息与频点身份有助反向动作 | **未证实** |

**相对 baseline**：本阶段没有分类分数，不能与旧六类或低采样率任务比较。

**部署建议**：不更新方法推荐榜。新数据交接后，先做首会话事件和完整窗审计，再决定能否建折。

---

## 6. 开放问题与下一步

| ID | 问题 | 建议 |
|----|------|------|
| Q1 | 新会话完整谱窗是否仍只有少数 tone | 首会话先报覆盖，不补零 |
| Q2 | 2 s / 3 s 实际时长是否重叠 | 按确认表和实测边界核对，避免时长捷径 |
| Q3 | 分类解释器 | 固定带 sklearn 的环境；CNN 分支另核 torch |
| Q4 | 推拉相对异号能否跨日复现 | 等独立确认后的留日，不沿用旧文件级标签 |

---

## 7. 复现

```bash
python notebooks/scripts/chFusion_ipt_diagnostic_correction.py --config config/scenarios/ipt_amp_phase_20261223.json
python notebooks/scripts/chFusion_ipt_gesture_features.py --stage audit
```

| 产出 | 路径 |
|------|------|
| P0 报告 | `docs/reports/ipt_diagnostic_correction_report.md` |
| 数值汇总 | `outputs/reports/ipt_gesture_features_results.json` |
| 事件 / 覆盖 / 划分 / 预测 / 配对 | `outputs/reports/ipt_gesture_features_{events,coverage,splits,predictions,paired}.csv` |
| 旧批次覆盖特征 | `outputs/reports/ipt_gesture_features_features.npz` |
| 图表 | `outputs/figures/ipt_gesture_features_old_*.png` |
| 本报告 | `docs/reports/ipt_gesture_features_report.md` |

---

## 8. Plan 回填（执行 Agent 更新 plan 末尾）

- **验证状态**：部分完成
- **实际脚本**：`notebooks/scripts/chFusion_ipt_gesture_features.py`
- **结论一句话**：P0 修正和 P1 接口自检已完成；新十一类数据未到，分类与 H1–H3 阻塞，旧批次只说明完整谱窗覆盖偏低且随时长上升。
