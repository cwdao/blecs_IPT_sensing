# 参考文献库（docs/reference/）

BLE CS / IPT 感知相关的参考文献库。每篇相关文献以「题录 + BibTeX + 摘要 + 与项目的相关性」的形式单独成文件，本文件是总索引和添加规则。

## 添加规则（所有相关文献都按此办理）

1. 每篇一个文件，文件名用英文短名 `<slug>.md`，slug 用「第一作者姓 + 年份 + 关键词」，如 `nakata2025_respiration.md`。
2. 文件按 `_template.md` 的结构写，必须包含四节：题录、BibTeX、摘要、与项目的相关性。
3. 诚实性：作者、卷、期、页、DOI 等字段**必须**从 DBLP / CrossRef / 原文核对后填写，**不得凭检索摘要或记忆编造**。AI 检索到的题录先标 `待核` / `待补`，引用前必须核对。
4. 只读过摘要的，在「摘要」和「置信度」里写明「摘要级」，可转述但不定轻重、不据此说某个方向没人做。
5. 与项目的相关性要写清楚：对应项目的哪个方法/变量/问题，可借鉴什么、不适用什么。
6. 找到新文献，先在下面总索引加一行，再按模板建单篇文件。

## 总索引

| 短名 | 题录（题录级，部分待核） | 链接 | 相关性 | 单篇文件 |
|---|---|---|---|---|
| hkust_ble_cs_device_free | Wang et al., "Exploration of Device-Free Sensing Ability Based on Bluetooth 6.0 Channel Sounding", UbiComp Companion 2025 | https://dl.acm.org/doi/10.1145/3714394.3754369 | 用户自己的第一篇（Exploration），BLE CS 传感开山 | ✅ |
| bt63_ipt_spec | Bluetooth Core Specification 6.3, Inline PCT Transfer (IPT), Bluetooth SIG 2026 | https://www.bluetooth.com/bluetooth-core-6-3-technical-overview/ | 第四篇的核心信号源定义 | ✅ |
| nakata2025_respiration | Nakata & Erdelyi, "A Preliminary Study on Estimating Human Respiration Rate with Bluetooth Channel Sounding", IEICE 2025 | https://jglobal.jst.go.jp/detail?from=API&JGLOBAL_ID=202502290330988653 | 最接近的竞争者（呼吸，标准 CS 相位） | ✅ |
| kth_bluetooth_inertial | "A Bluetooth-Inertial Sensing System for Motion Pattern Discrimination and Side-of-Door Inference", KTH thesis 2026 | https://kth.diva-portal.org/smash/get/diva2:2112175/FULLTEXT01.pdf | BLE CS 运动判别，PBR+RSSI+IMU | ✅ |
| kansai_cs_crowd | "Outdoor Crowd Monitoring using Bluetooth Channel Sounding", Kansai Univ, IEICE 2025 | https://ken.ieice.org/ken/paper/20251120AcQI/ | BLE CS 人数估计 | 待建 |
| bluebreathe_ble_csi | "Bluebreathe: A Bluetooth Based Human Respiration Monitoring System", IEEE APMC 2023 | https://ieeexplore.ieee.org/document/10439758 | 早于 CS 6.0 的 BLE CSI 呼吸 | 待建 |
| calstate_ble_rssi_gesture | "Gesture Detection Exclusively Through BLE RSSI Based Propagation Signatures", Cal State thesis | https://scholarworks.calstate.edu/concern/theses/jm215074s | BLE RSSI 手势（非 CS） | 待建 |
| wifimg2_low_rate | "Pushing the Limits of WiFi Sensing With Low Transmission Rates (WiImg2.0)", IEEE TMC 2024 | 检索结果 | 低速率传感模板，对齐 CS 速率限制 | ✅ |
| brinke2023_low_sampling | Brinke, Chiumento, Havinga, "Channel State Information for Human Activity Recognition with Low Sampling Rates", PerCom Workshops 2023 | https://www.computer.org/csdl/proceedings-article/percom-workshops/2023/10150403/1O9TSMWlgAg | 低采样率动作识别 | ✅ |
| kleinbrinke2025_variable_rate | Klein Brinke & Chiumento, "Variable Packet Arrival Rates and Activity Durations in HAR with Wi-Fi CSI", IntelliSys 2025 | https://research.utwente.nl/en/publications/variable-packet-arrival-rates-and-activity-durations-in-human-act/ | 变包率动作识别 | 待建 |
| yu2023_attention_gesture | Gu et al., "Attention-based gesture recognition using commodity wifi devices", IEEE Sensors Journal 2023 | 检索结果 | WiFi 手势 SOTA（Widar3，跨域） | ✅ |
| wifgrunt_dual_attention | "WiGRUNT: WiFi-enabled Gesture Recognition Using Dual-attention Network", TechRxiv | https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.13846052.v1 | WiFi 手势 SOTA | 待建 |
| mmwave_wifi_gesture_wowmom2023 | "Gesture Recognition with mmWave Wi-Fi Access Points: Lessons Learned", IEEE WoWMoM 2023 | https://ieeexplore.ieee.org/abstract/document/10195292 | 60 GHz 手势 + 跨环境泛化教训 | ✅ |
| finegrained_csi_cga | "A Fine-grained Channel State Information-based Deep Learning System for Dynamic Gesture Recognition", Information Sciences 2023 | https://www.sciencedirect.com/science/article/abs/pii/S002002552300467X | CSI 相位差 + CNN-GRU-Attention | 待建 |
| mmwave_radar_har_review2024 | "A Review of Human Activity Recognition Based on Millimeter-Wave Radar", IEEE 2024 | https://ieeexplore.ieee.org/document/10450249 | 雷达动作识别综述（range-Doppler 信号类比） | ✅ |
| mmwave_radar_survey2024 | "A Survey of mmWave Radar-Based Sensing in Autonomous Vehicles, Smart Homes and Industry", IEEE COMST 2024 | https://ieeexplore.ieee.org/abstract/document/10554983 | 雷达感知综述 | 待建 |
| fmcw_rdm_resnet | "A Human Micro-Scale Activities Recognition Method Based on Range-Doppler Matrix of FMCW Radar", IEEE | https://ieeexplore.ieee.org/document/11409496/ | range-Doppler 图 + 网络（信号类比） | 待建 |
| lora_gesture_sensors2025 | Zhang & Zhao, "Gesture Recognition Achieved by Utilizing LoRa Signals and Deep Learning", Sensors 25(5):1446, 2025 | https://pubmed.ncbi.nlm.nih.gov/40096281/ | LoRa 手势 first-in-domain 模板 | ✅ |
| csur_wifi_sensing_har | "Wi-Fi Sensing Techniques for Human Activity Recognition: Brief Survey...", ACM Computing Surveys 2024/2025 | https://dl.acm.org/doi/10.1145/3705893 | WiFi CSI 动作识别综述 | 待建 |
| computcomm_csi_survey | Armenta-Garcia & Gonzalez-Navarro, "Wireless sensing applications with Wi-Fi Channel State Information...", Computer Communications 2024 | https://www.sciencedirect.com/science/article/abs/pii/S0140366424002214 | WiFi CSI 管线综述 | 待建 |
| csi_ratio_zeng2021 | Zeng et al., "Boosting WiFi sensing performance via CSI ratio", IEEE Pervasive Computing 2021 | 检索结果 | CSI ratio（CFO/SFO 抵消）基础技术 | 待建 |
| bleselect_aoa_gesture | Zhang et al., "BLEselect: Gestural IoT Device Selection via Bluetooth Angle of Arrival Estimation from Smart Glasses", ACM IMWUT 6(4) 2022 | https://ir.pku.edu.cn/handle/20.500.11897/669169 | BLE 5.1 AoA 手势，贡献 framing 范本 | ✅ |
| unifi_multi_device_gesture | "UniFi: A Unified Framework for Generalizable Gesture Recognition with Wi-Fi Signals Using Consistency-guided Multi-View Networks", ACM IMWUT 2024 | https://acm-stag.literatumonline.com/doi/10.1145/3631429 | 多设备多视图融合 + 跨设备一致性 | 待建 |
| multi_wifi_ap_dscnn | "A Multiple WiFi Sensors Assisted Human Activity Recognition Scheme for Smart Home", IEEE Sensors Journal 2024 | 检索结果 | 多 AP CSI 融合（DSCNN + 多视图） | 待建 |
| cellfree_isac_survey | "Cell-Free Integrated Sensing and Communication: Principles, Advances, and Future Directions", Proceedings of the IEEE 2025 | https://www.cqvip.com/authorservice/00854JP1MNC04J51MFC09JP1MPDO8 | 分布式 AP 协作感知（同步/相位相干挑战） | 待建 |
| 80211bf_multistatic | "IEEE 802.11bf DMG Sensing: Enabling High-Resolution mmWave Wi-Fi Sensing", IEEE | https://ieeexplore.ieee.org/document/10018014 | 单站/双站/多站 sensing 架构 | 待建 |
