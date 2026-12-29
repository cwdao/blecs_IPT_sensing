# 从 WiFi 手势识别到 BLE IPT 输入表示

2026-12-29 · [回到手势分类计划](../plans/ipt_gesture_features_plan.md) · 范围为 2024–2026 年期刊、IMWUT 等连续出版物，含在线发表。方法调研，未复现实验。

本轮最值得做的是把同一条动作保留成三份输入。第一份记录每一阶段发生了什么，第二份保留频点间差异，第三份保留慢时间和有符号频率。用同一份跨日划分比较它们，才能知道哪类信息值得保留。WiFi 论文中的精度不作为 BLE 验收阈值。

## 检索和证据范围

用 OpenAlex 书目、RFBoost 的后续引用、出版方页面和公开论文交叉核对。主题词包括 WiFi CSI gesture recognition Doppler、cross domain、human activity recognition spectrogram 和 low transmission rates。去重后按处理链、动作和划分设计的相关度选取 23 篇，优先纳入有完整方法或摘要的期刊。排除仅做定位、呼吸、存在检测与其他射频制式的论文。第 8、19、20 篇提供评估方法，第 23 篇提供数据设计参考，不能把相同基准上的多篇文章当作独立重复。这是目的性选文，不能估计全领域采用各路线的比例。

下表 1–9 核对了方法、实验或图表对应的正文段落，其中 1、2 用公开作者稿核对。10–23 为摘要与题录级筛查，不能据此声称核实了全文设置。未核实的原始包率、天线或张量尺寸保留 [待确认]。论文中的信道维、速度网格和 BLE 频点并不等价。

## 九篇核心论文的处理链和迁移条件

| 论文与原文位置 | 测量、动作与输入规模 | 输入怎样形成、交给谁 | 评估条件与对本项目的含义 |
|---|---|---|---|
| 1 [RFBoost，图 3、表 2、§5](https://arxiv.org/html/2410.07230v1) | Widar3-G6 含推拉、横扫、拍手、滑动、画 O、折线，15 人，11,250 个样本。6 个接收端，本文对应原始包率 [待确认] | 比较 CSI、随时间变化的多普勒功率谱 DFS、人体坐标速度分布 BVP。逐子载波生成谱，按信息选择或成组混合，改变 STFT 窗长。多种骨干含 ResNet | 图 3 的多数模型用 DFS 优于原始 CSI，特定对照与 BVP 相近。跨接收端试验三台训练、三台测试。不能据此断言单链路低速 IPT 也受益。先固定谱再测网络，增强单列 |
| 2 [GesFi，§4.2–4.3、§5](https://arxiv.org/html/2601.03825v1) | Widar3、ARIL、XRF55 等。XRF55 选画圈、十字、推拉、上下左右划八项。各集原始包率 [待确认] | 选天线对取 CSI 比值，保留相位时间信息，高通后 STFT 得 DFS。分对生成相位与 DFS 热图后拼接，做潜在域划分及对抗学习 | 在 Widar3 区分位置、朝向、人员、环境留出。可借鉴分开检验幅相时序与谱，当前 IPT 无同步天线对，不照搬比值 |
| 3 [SE-WiGR，图 2–3、实验设置](https://www.mdpi.com/2076-3417/15/11/6346) | 单发三收，每路 30 子载波。上下左右、放大、缩小，每次 5 s。采样率 [待确认] | Hampel、Butterworth、小波平滑、PCA、局部方差切段，STFT 谱图送入 SE-VGG16 | 2,400 个样本，分层随机 80/10/10。支持直接用谱图这一做法，不能当作留日证据。滤波上限不能照搬到 33 Hz |
| 4 [Wi-AM，§5.1、图 14](https://www.mdpi.com/1424-8220/24/5/1354) | Widar3、SignFi、WiAR，含推拉与横扫例。各集包率及谱尺寸 [待确认] | 同网卡天线共轭相乘、滤波、PCA、STFT 得 DFS，再做对抗泛化与少样本元学习 | 目标域有少量标记用于适配。若允许第二天标定，须与零标注留日分表，不能把两者混报 |
| 5 [幅相互补，§3–4、图 6](https://www.mdpi.com/1424-8220/24/11/3414) | 每秒 100 个 CSI 样本，每帧 3 × 30，5 人六种手势，单次 3 s 内 | 相位线性校准、异常与背景抑制，分别求均值、方差、RMS、IQR、能量熵和功率谱熵，选特征、降维后用 SVM-Stacking 融合概率 | RBF 核、网格搜索与交叉验证，留人方式 [待确认]。IPT 频率轴的相位斜率可能有用，不做同样的线性去趋势 |
| 6 [Attention-GRU，图 1、表 2](https://www.mdpi.com/1424-8220/25/5/1547) | ARIL 有 192 × 52 时序，含四方向、圈和十字。StanWiFi 在该文记为 1,000 Hz，使用 500 个时间步。不能把此速率套给 ARIL | 每个时间点送入多个子载波特征，GRU 编码，注意力汇总后全连接。另考察增强、剪枝和微调 | ARIL 用原训练/测试划分，在训练集再取验证集。IPT 保留 20 格复时序，先用小 1D CNN 做对照，不把进度格当作物理采样率 |
| 7 [CSI-F，§3、图 3、图 10](https://www.mdpi.com/1424-8220/24/3/862) | 512 Hz、三发一收、三条链路。十种活动，含水平和竖直挥手 | 异常抑制、PCA 筛选、小波平滑、周期分割，利用卷积和 GRU 学习动作特征 | 报告大厅训练，实验室与会议室测试。借鉴完整时序和周期分段，不能拿不同活动、不同速率的结果给本数据定门槛 |
| 8 [CSI-HAR 泄漏复查，图 11–12](https://www.mdpi.com/1424-8220/24/24/8201) | 3 人，7 类全身动作，含步行、起坐和跌倒，52 信道，包率 [待确认] | 比较时序和图像化 CSI 输入的模型，包含二维 CNN | 样本随机切分与人员隔离表现存在差距。本项目对应的检查是隔离日期、会话和原动作全部派生样本，单人不测跨人 |
| 9 [BVP 开集识别，方法与实验](https://www.mdpi.com/1424-8220/26/21/6723) | Widar3 BVP 16 帧，含六种未知手势测试，输入端已是速度图，原始包率 [待确认] | 每帧二维 CNN 输出 64 维向量，GRU 学习帧序列，同骨干比较七种拒判策略 | 域隔离、三随机种子。只做十一类闭集不能证明系统能拒绝未知动作，更不能把类别置信度当作连续流误报率 |

## 最影响本轮设计的分歧

- **相位校准作用在哪个轴上。** 多天线比值、同频点相邻帧共轭积、跨频点相位斜率分别面向硬件偏差、时间变化、传播时延。先明确所需信息再处理，切勿将所有线性项清零。
- **谱图与时序各丢什么。** 等权融合的功率谱丢失固定的频点相位及频点身份。20 格 I/Q 保留频点结构但会平均短时旋转。只有同一输入分别用线性与卷积模型、同一分类器比较不同表示，才能拆开两种因素。
- **采样速率和独立样本量。** 25 包/s 的重构工作不证明 25 Hz 可直接观测特定多普勒。补点、频点、重叠窗、增强副本都不能增加独立试次数。先看有效窗与失效分母，再解释识别结果。
- **距离域何时值得保留。** MORIC 提供的是分离并利用多个运动投影的思路。单链路 IPT 应先在相同支持上比较逐频点、主瓣与多距离单元。距离格更密不代表可分路径更多。

## 题录与证据索引

末列为检索时 OpenAlex 的被引次数与开放获取标记，可能随时间变化。未标开放不等于没有作者稿。年份优先卷期，在线年有差异时注明。每行链接为 DOI。表中对 IPT 的判断均属于本项目待验假设。

| 编号 | 论文 | 作者、来源与年份 | 论文要点与迁移判断 | 被引 · 获取 |
|---|---|---|---|---|
| 1 | [RFBoost: Understanding and Boosting Deep WiFi Sensing via Physical Data Augmentation](https://doi.org/10.1145/3659620) | Weiying Hou 等，ACM IMWUT 2024 | 以 Widar3 比 CSI、DFS 和 BVP，研究频点选择、成组混合与多窗。先量化输入表示，再讨论增强。 | 50 · 开放 |
| 2 | [Beyond Physical Labels: Redefining Domains for Robust WiFi-based Gesture Recognition](https://doi.org/10.1145/3790114) | Xiang Zhang 等，ACM IMWUT 2026 | 相位和 DFS 分支、潜在域对齐。单链路借鉴信息互补，不能复制多天线 CSI 比值。 | 10 · 开放 |
| 3 | [SE-WiGR: A WiFi Gesture Recognition Approach Incorporating the Squeeze–Excitation Mechanism and VGG16](https://doi.org/10.3390/app15116346) | Fenfang Li 等，Applied Sciences 2025 | 微多普勒图直接输入带通道注意力的 CNN。 | 5 · 开放 |
| 4 | [Wi-AM: Enabling Cross-Domain Gesture Recognition with Commodity Wi-Fi](https://doi.org/10.3390/s24051354) | Jiahao Xie 等，Sensors 2024 | 跨天线共轭、去噪、PCA、DFS，目标域少样本适配需单列。 | 15 · 开放 |
| 5 | [Device-Free Wireless Sensing for Gesture Recognition Based on Complementary CSI Amplitude and Phase](https://doi.org/10.3390/s24113414) | Zhijia Cai 等，Sensors 2024 | 幅相统计量与熵，降维后融合两个分类器的概率。 | 20 · 开放 |
| 6 | [Human Activity Recognition Through Augmented WiFi CSI Signals by Lightweight Attention-GRU](https://doi.org/10.3390/s25051547) | Hari Kang 等，Sensors 2025 | 原始多通道时序建模，作为绕过 STFT 的对照。 | 48 · 开放 |
| 7 | [CSI-F: A Human Motion Recognition Method Based on Channel-State-Information Signal Feature Fusion](https://doi.org/10.3390/s24030862) | Juan Niu 等，Sensors 2024 | 信道筛选、分段和卷积与循环网络联合建模。 | 19 · 开放 |
| 8 | [Mitigating Data Leakage in a WiFi CSI Benchmark for Human Action Recognition](https://doi.org/10.3390/s24248201) | Domonkos Varga 等，Sensors 2024 | 复查 CSI-HAR 的划分与泛化差距。 | 25 · 开放 |
| 9 | [An Empirical Study of Open-Set Gesture Recognition on WiFi BVP Features](https://doi.org/10.3390/s26216723) | Zhenzhen Zhao 等，Sensors 2026 | 固定 BVP 特征与骨干，比较未知动作拒判方法。 | 1 · 开放 |
| 10 | [Pushing the Limits of WiFi Sensing With Low Transmission Rates](https://doi.org/10.1109/tmc.2024.3374046) | Xiaolong Zheng 等，IEEE TMC 2024 | WiImg2.0 把 CSI 转为图像并在空间和时间维度补全，含 25 包/s 工况。它的生成结果不能替代 IPT 实测频点，先检查缺失结构。 | 51 · 未标开放 |
| 11 | [MORIC: CSI Delay-Doppler Decomposition for Robust Wi-Fi-Based Human Activity Recognition](https://doi.org/10.1109/tpami.2026.3740360) | Navid Hasanzadeh 等，IEEE TPAMI 2026 在线 / 2027 卷 | MORIC 从时延剖面构造多个多普勒投影，对投影的排列及重复作不变处理。保留每条投影的时间顺序。先验证是否有互补投影，不能把 IFFT 补零格当独立路径。 | 9 · 开放 |
| 12 | [Cross-domain gesture recognition via WiFi signals with deep learning](https://doi.org/10.1016/j.adhoc.2024.103654) | Baogang Li 等，Ad Hoc Networks 2025 卷 | CSI 比值、子载波选择、低频重构、相位差图、动态卷积 DenseNet。二维图也可能来自相位差。 | 23 · 未标开放 |
| 13 | [EWiAR: Enhanced WiFi activity recognition using spectrogram analysis and cross-attention](https://doi.org/10.1016/j.adhoc.2026.104446) | Xinhang Xu 等，Ad Hoc Networks 2026 | 多尺度谱图分析、谱图细化和时频交叉注意力。先用两个物理窗长分开对照，暂不训练增强前端。 | 0 · 未标开放 |
| 14 | [WiGNN: WiFi-Based Cross-Domain Gesture Recognition Inspired by Dynamic Topology Structure](https://doi.org/10.1109/mwc.023.2200610) | Yinan Chen 等，IEEE Wireless Communications 2024 | 多接收器的时空拓扑图加多尺度时频特征。频点不同于接收器位置。 | 32 · 未标开放 |
| 15 | [Real-Time Cross-Domain Gesture and User Identification via COTS WiFi](https://doi.org/10.1109/tmc.2025.3532295) | Chenhong Cao 等，IEEE TMC 2025 | WiDual 将 CSI 可视化，空间与通道注意力联合身份、手势。识别手势时用户特征也可能成为捷径。 | 32 · 未标开放 |
| 16 | [Wi-SFDAGR: WiFi-Based Cross-Domain Gesture Recognition via Source-Free Domain Adaptation](https://doi.org/10.1109/jiot.2025.3554228) | Huan Yan 等，IEEE IoT J. 2025 | Wi-SFDAGR 使用源模型及无标签目标域样本，在邻域中约束预测一致性。主测试不能暗中使用该设定。 | 36 · 未标开放 |
| 17 | [A Robust Signal Processing Framework for CSI-Based Bangla Sign Language Recognition via Doppler-Based Subcarrier Selection, Complex ICA, and Energy-Based Fusion](https://doi.org/10.1109/access.2025.3626888) | Mahian Kabir Joarder 等，IEEE Access 2025 | SCANEM 按多普勒筛选子载波，复独立成分分析和能量融合后接轻量 CNN。可作为将来的等权谱融合对照。 | 1 · 开放 |
| 18 | [Wi-TCG: a WiFi gesture recognition method based on transfer learning and conditional generative adversarial networks](https://doi.org/10.1088/2631-8695/ad9981) | Fenfang Li 等，Engineering Research Express 2024 | 以多普勒图作条件生成与迁移学习。增强样本只能跟随训练母样本。 | 3 · 未标开放 |
| 19 | [Why Partitioning Matters: Revealing Overestimated Performance in WiFi-CSI-Based Human Action Recognition](https://doi.org/10.3390/signals6040059) | Domonkos Varga 等，Signals 2025 | 比较随机划分与人员隔离后的 CSI 图像识别。单人两天无法验收跨人泛化。 | 6 · 开放 |
| 20 | [Critical Analysis of Data Leakage in WiFi CSI-Based Human Action Recognition Using CNNs](https://doi.org/10.3390/s24103159) | Domonkos Varga 等，Sensors 2024 | 审查不同划分间受试者重合及 CNN 性能高估。做方法学核对，不重复计为新的动作数据集。 | 22 · 开放 |
| 21 | [Imbalanced Semi-Supervised Learning for WiFi Gesture Recognition via Dynamic Threshold-Based Spatio-Temporal Attention Networks](https://doi.org/10.1109/tmc.2025.3592965) | Qihua Feng 等，IEEE TMC 2025 | 类别不平衡时引入时空注意力与动态伪标签阈值。本轮先记录每类有效率，保留原始标签。 | 7 · 未标开放 |
| 22 | [Human Activity Recognition Based on Self-Attention Mechanism in WiFi Environment](https://doi.org/10.1109/access.2024.3415359) | Fei Ge 等，IEEE Access 2024 | ConTransEn 利用卷积提取空间特征，再以 Transformer 建模时间关系。短序列下先验证顺序是否有用。 | 31 · 开放 |
| 23 | [Descriptor: The WiFi-Based Human Activity Recognition Under Everyday Life Changes Dataset (WiFi-Wild)](https://doi.org/10.1109/ieeedata.2026.3681245) | Amany Elkelany 等，IEEE Data Descriptions 2026 | WiFi-Wild 记录家具、收发位置及干扰等日常变化。留日和留布局分开报告。 | 4 · 开放 |

## 对照物理机制的补充资料

下列资料不计入 23 篇。用于区分时延、多径投影和天线角度，不以单篇结果推断 BLE 可达精度。

- [Bluetooth Core 6.3 架构 §9.2](https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/Core_v6.3/out/en/architecture%2C-change-history%2C-and-conventions/architecture.html) 与 [IPT 技术概览 §3.3](https://www.bluetooth.com/bluetooth-core-6-3-technical-overview/)。
- [SpotFi](https://courses.grainger.illinois.edu/CS598WSI/fa2024/Papers/SpotFi_SIGCOMM15.pdf)、[Chronos](https://www.usenix.org/conference/nsdi16/technical-sessions/presentation/vasisht) 分别涉及角度与时延联合估计、跨信道飞行时间估计。
- [WiTrace](https://www.wfl818.com/ww/papers/TMC2019_leiwang.pdf)、[FingerDraw](https://taogu.site/pub/paper/FingerDraw-%20Sub-wavelength%20Level%20Finger%20Motion%20Tracking%20with%20WiFi%20Signals.pdf)、[BeSense](https://arxiv.org/abs/1907.06005) 用于核对动态路径与菲涅耳几何。
- [多站 UWB 无设备人体跟踪](https://ieeexplore.ieee.org/abstract/document/9677997) 利用 CIR 及其变化估计运动者反射的飞行时间。两台设备的基线测距与人体反射时延应单独评估。
