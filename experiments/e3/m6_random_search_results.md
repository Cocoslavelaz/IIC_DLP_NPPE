# E3 M6 ConvNeXt-Tiny Random Search 結果

使用 `data/manifests/split_v2.csv`、ImageNet-1K V1 預訓練權重、all-layer fine-tuning、seed 42。
全部 10 組、200 個 epochs 已完成，訓練與驗證合計 14.66 小時。
所有結果均為 validation 指標，依最高 val accuracy 選 checkpoint，macro-F1 取自同一輪。

## 最佳模型設定

| Trial | Batch size | Optimizer | LR | Scheduler | Label smoothing | Weight decay | 最佳 epoch | Val accuracy | Val macro-F1 |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **trial-05** | 16 | Adam | 0.0001 | Cyclical LR | 0 | 0 | **16** | **99.85%** | **0.9980** |

最佳 trial 的完整 20 epochs 耗時 111.0 分鐘，峰值 PyTorch allocated 顯存 2027 MiB；可訓練參數量為 27,849,350。

![M6 最佳 trial 的 learning curves](m6_best_learning_curves.png)

## 全部試驗結果

| Trial | Batch size | Optimizer | LR | Scheduler | Label smoothing | Weight decay | 最佳 epoch | Val accuracy | Macro-F1 | 時間 (min) | 峰值顯存 (MiB) | Learning curves |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| trial-01 | 8 | AdamW | 0.0003 | Fixed LR | 0.1 | 0 | 20 | 99.23% | 0.9895 | 77.4 | 1204 | [圖](../../runs/e3-m6-v2-random-search-s42/M6/trial-01/attempt-01/learning_curves.png) |
| trial-02 | 8 | Adam | 0.0001 | Exponential Decay | 0 | 0 | 10 | 99.80% | 0.9973 | 76.5 | 1203 | [圖](../../runs/e3-m6-v2-random-search-s42/M6/trial-02/attempt-01/learning_curves.png) |
| trial-03 | 16 | Adam | 0.0003 | Exponential Decay | 0 | 0.01 | 19 | 97.74% | 0.9671 | 111.3 | 2028 | [圖](../../runs/e3-m6-v2-random-search-s42/M6/trial-03/attempt-01/learning_curves.png) |
| trial-04 | 16 | Adam | 0.0001 | Exponential Decay | 0.1 | 0.01 | 17 | 98.57% | 0.9808 | 111.4 | 2027 | [圖](../../runs/e3-m6-v2-random-search-s42/M6/trial-04/attempt-01/learning_curves.png) |
| trial-05 | 16 | Adam | 0.0001 | Cyclical LR | 0 | 0 | 16 | **99.85%** | **0.9980** | 111.0 | 2027 | [圖](../../runs/e3-m6-v2-random-search-s42/M6/trial-05/attempt-01/learning_curves.png) |
| trial-06 | 8 | AdamW | 0.0003 | Exponential Decay | 0.1 | 0.01 | 19 | 99.55% | 0.9930 | 76.8 | 1203 | [圖](../../runs/e3-m6-v2-random-search-s42/M6/trial-06/attempt-01/learning_curves.png) |
| trial-07 | 8 | AdamW | 0.0001 | Exponential Decay | 0.1 | 0.001 | 17 | 99.71% | 0.9957 | 76.7 | 1203 | [圖](../../runs/e3-m6-v2-random-search-s42/M6/trial-07/attempt-01/learning_curves.png) |
| trial-08 | 32 | AdamW | 0.0003 | Cyclical LR | 0.1 | 0 | 20 | 99.80% | 0.9974 | 81.1 | 3720 | [圖](../../runs/e3-m6-v2-random-search-s42/M6/trial-08/attempt-01/learning_curves.png) |
| trial-09 | 8 | AdamW | 0.0001 | Cyclical LR | 0 | 0.01 | 8 | 99.66% | 0.9945 | 76.4 | 1203 | [圖](../../runs/e3-m6-v2-random-search-s42/M6/trial-09/attempt-01/learning_curves.png) |
| trial-10 | 32 | SGD | 0.01 | Exponential Decay | 0 | 0.01 | 20 | 88.49% | 0.8434 | 80.7 | 3613 | [圖](../../runs/e3-m6-v2-random-search-s42/M6/trial-10/attempt-01/learning_curves.png) |

## 實驗產物

- Run ID `e3-m6-v2-random-search-s42`。
- [搜尋設定](../../runs/e3-m6-v2-random-search-s42/plan.json)。
- [完整結果 JSON](../../runs/e3-m6-v2-random-search-s42/summary.json)。
- [最佳模型權重](../../runs/e3-m6-v2-random-search-s42/M6/trial-05/attempt-01/best.pt)。
- [最佳 trial 逐輪紀錄](../../runs/e3-m6-v2-random-search-s42/M6/trial-05/attempt-01/history.jsonl)。
- 所有權重保存在原 run 目錄；未執行 heldout 評估。
