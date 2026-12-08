# E1 M2 VGG-16 驗證結果

**第 10 個 epoch 的 val accuracy 最高，為 96.04%。同一輪的 macro-F1 為 0.9477。**

## 實驗設定

- Run ID 為 `e1-m2-s42-20261205T110501465785Z`。
- 使用 [共用 Dataset](../../src/dataset.py) 與 [split_v1](../../data/manifests/split_v1.csv)，包含 30,400 張訓練影像與 6,521 張驗證影像。`heldout` 尚未評估。
- VGG-16 使用隨機初始化，輸出 38 類。RTX 3080 上共跑 10 個 epochs，batch size 8，seed 42。
- 使用 AdamW，學習率 `1e-4`、weight decay `0.01`、label smoothing `0.0`。訓練與驗證合計約 49.1 分鐘。

## 逐輪驗證結果

依最高 `val` accuracy 選出 checkpoint，macro-F1 取自同一個 epoch。

| Epoch | Val accuracy | Val macro-F1 |
| ---: | ---: | ---: |
| 1 | 67.12% | 0.5383 |
| 2 | 83.07% | 0.7519 |
| 3 | 88.77% | 0.8491 |
| 4 | 90.38% | 0.8725 |
| 5 | 93.36% | 0.9155 |
| 6 | 94.16% | 0.9193 |
| 7 | 92.99% | 0.9070 |
| 8 | 94.20% | 0.9247 |
| 9 | 94.60% | 0.9273 |
| **10** | **96.04%** | **0.9477** |
