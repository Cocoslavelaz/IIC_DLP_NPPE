# E1 Random Search 結果

搜尋固定 `split_v1`，每種架構使用同一組 seed `42` 抽出的 10 種超參數，從隨機權重開始訓練 20 個 epochs。所有 30 組均在 RTX 3080 上完成，共 600 個 epochs；訓練與驗證迴圈合計約 24.11 小時。

## 各模型最佳設定

每個 trial 依最高 Val accuracy 選 epoch，各模型再依該指標選最佳 trial。macro-F1 取自同一個 epoch，相同 accuracy 時保留最早達成的 epoch 或 trial。

| 模型 | Trial | Batch size | Optimizer | LR | Scheduler | Label smoothing | Weight decay | 最佳 epoch | Val accuracy | Val macro-F1 |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| M1 Custom CNN C | trial-08 | 32 | AdamW | `3e-4` | Cyclical LR | 0.1 | `0` | 16 | **99.43%** | **0.9898** |
| M2 VGG-16 | trial-07 | 8 | AdamW | `1e-4` | Exponential Decay | 0.1 | `1e-3` | 17 | **99.19%** | **0.9892** |
| M3 ResNet-34 | trial-08 | 32 | AdamW | `3e-4` | Cyclical LR | 0.1 | `0` | 20 | **99.49%** | **0.9927** |

Cyclical LR 每 4 個 epochs 完成一個週期，`base_lr = LR / 3`、`max_lr = LR × 10 / 3`，逐 batch 更新。Exponential Decay 每個 epoch 乘 `gamma=0.95`。SGD momentum 為 `0.9`。

| 模型 | 最佳 trial 的訓練與驗證時間（min） | 峰值 PyTorch GPU allocated（MiB） |
| --- | ---: | ---: |
| M1 | 21.5 | 327 |
| M2 | 97.4 | 2658 |
| M3 | 34.1 | 1291 |

## 全部 30 組驗證結果

三個模型共用以下 10 組超參數。

| Trial | Batch size | Optimizer | LR | Scheduler | Label smoothing | Weight decay |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| trial-01 | 8 | AdamW | `3e-4` | Fixed LR | 0.1 | `0` |
| trial-02 | 8 | Adam | `1e-4` | Exponential Decay | 0.0 | `0` |
| trial-03 | 16 | Adam | `3e-4` | Exponential Decay | 0.0 | `1e-2` |
| trial-04 | 16 | Adam | `1e-4` | Exponential Decay | 0.1 | `1e-2` |
| trial-05 | 16 | Adam | `1e-4` | Cyclical LR | 0.0 | `0` |
| trial-06 | 8 | AdamW | `3e-4` | Exponential Decay | 0.1 | `1e-2` |
| trial-07 | 8 | AdamW | `1e-4` | Exponential Decay | 0.1 | `1e-3` |
| trial-08 | 32 | AdamW | `3e-4` | Cyclical LR | 0.1 | `0` |
| trial-09 | 8 | AdamW | `1e-4` | Cyclical LR | 0.0 | `1e-2` |
| trial-10 | 32 | SGD | `1e-2` | Exponential Decay | 0.0 | `1e-2` |

各格依序為最佳 epoch、Val accuracy、同一輪的 macro-F1。粗體標示該模型最佳 trial。

| Trial | M1 | M2 | M3 |
| --- | --- | --- | --- |
| trial-01 | 19 / 99.11% / 0.9861 | 20 / 95.83% / 0.9408 | 14 / 99.16% / 0.9853 |
| trial-02 | 19 / 98.82% / 0.9831 | 20 / 98.30% / 0.9752 | 20 / 99.11% / 0.9874 |
| trial-03 | 16 / 97.56% / 0.9434 | 20 / 84.68% / 0.7738 | 20 / 96.99% / 0.9502 |
| trial-04 | 16 / 97.18% / 0.9375 | 20 / 91.50% / 0.8691 | 20 / 98.21% / 0.9771 |
| trial-05 | 20 / 99.19% / 0.9883 | 20 / 98.19% / 0.9747 | 20 / 99.26% / 0.9893 |
| trial-06 | 17 / 99.26% / 0.9888 | 20 / 98.24% / 0.9740 | 18 / 99.31% / 0.9897 |
| trial-07 | 19 / 99.05% / 0.9844 | **17 / 99.19% / 0.9892** | 20 / 99.29% / 0.9904 |
| trial-08 | **16 / 99.43% / 0.9898** | 12 / 96.33% / 0.9480 | **20 / 99.49% / 0.9927** |
| trial-09 | 20 / 99.11% / 0.9860 | 16 / 97.58% / 0.9676 | 20 / 99.11% / 0.9860 |
| trial-10 | 18 / 91.32% / 0.8653 | 20 / 83.65% / 0.7744 | 20 / 95.03% / 0.9272 |

## 訓練曲線與最佳權重

Run ID 為 `e1-random-search-s42-20261218T092751070131Z`。各 trial 含 `config.json`、`history.jsonl`、`summary.json`、`learning_curves.png` 與 `best.pt`。三個最佳 trial 的合併圖如下。

![E1 Random Search 最佳 trial 的 learning curves](best_learning_curves.png)

| 模型 | Checkpoint（相對於 run 根目錄） | Learning curves（相對於 run 根目錄） |
| --- | --- | --- |
| M1 | `M1/trial-08/attempt-01/best.pt` | `M1/trial-08/attempt-01/learning_curves.png` |
| M2 | `M2/trial-07/attempt-01/best.pt` | `M2/trial-07/attempt-01/learning_curves.png` |
| M3 | `M3/trial-08/attempt-01/best.pt` | `M3/trial-08/attempt-01/learning_curves.png` |

表中皆為驗證集結果。最終 heldout 指標見 [Heldout 正式評估結果](heldout_results.md)。
