# mmwave_wifi_gesture_wowmom2023

- 题录："Gesture Recognition with mmWave Wi-Fi Access Points: Lessons Learned", 2023 IEEE 24th International Symposium on a World of Wireless, Mobile and Multimedia Networks (WoWMoM)
- 链接：https://ieeexplore.ieee.org/abstract/document/10195292
- 置信度：摘要级（作者待核）

## BibTeX

```bibtex
@inproceedings{mmwavewifi2023gesture,
  title = {Gesture Recognition with mmWave Wi-Fi Access Points: Lessons Learned},
  booktitle = {2023 IEEE 24th International Symposium on a World of Wireless, Mobile and Multimedia Networks (WoWMoM)},
  year = {2023},
  note = {作者待核}
}
```

## 摘要（检索结果转述，摘要级）

用 60 GHz 802.11ad 的波束训练空间 beam SNR 与 5 GHz 802.11ac 的 CSI 做手势识别；DNN 单环境 96.7%；关键教训是 CSI 特征可跨环境泛化而 beam SNR 不行。附公开数据集。

## 与项目的相关性

- 对应：贡献模板 4/5，以及「哪些测量量能跨环境泛化」的判断。
- 可借鉴：把「特征是否可泛化」作为测量量选择标准，可类比到你的「幅度/相位/range-Doppler 哪个更稳」。
- 不适用/差异：mmWave 有波束/角度，BLE CS IPT 单链路无角度；它仍属高采样手势，非低速率。
