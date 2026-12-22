# E3 M4 ResNet-34 Random Search 結果

使用 `data/manifests/split_v2.csv`、ImageNet-1K V1 預訓練權重、all-layer fine-tuning、seed 42。
全部 10 組、200 個 epochs 已完成，訓練與驗證合計 6.41 小時。
所有結果均為 validation 指標，依最高 val accuracy 選 checkpoint，macro-F1 取自同一輪。

## 最佳模型設定

| Trial | Batch size | Optimizer | LR | Scheduler | Label smoothing | Weight decay | 最佳 epoch | Val accuracy | Val macro-F1 |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **trial-08** | 32 | AdamW | 0.0003 | Cyclical LR | 0.1 | 0 | **20** | **99.78%** | **0.9964** |

最佳 trial 的完整 20 epochs 耗時 33.1 分鐘，峰值 PyTorch allocated 顯存 1299 MiB；可訓練參數量為 21,304,166。

![M4 最佳 trial 的 learning curves](m4_best_learning_curves.png)

## 全部試驗結果

| Trial | Batch size | Optimizer | LR | Scheduler | Label smoothing | Weight decay | 最佳 epoch | Val accuracy | Macro-F1 | 時間 (min) | 峰值顯存 (MiB) | Learning curves |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| trial-01 | 8 | AdamW | 0.0003 | Fixed LR | 0.1 | 0 | 14 | 99.34% | 0.9885 | 43.9 | 568 | [圖](../../runs/e3-m4-v2-random-search-s42/M4/trial-01/attempt-01/learning_curves.png) |
| trial-02 | 8 | Adam | 0.0001 | Exponential Decay | 0 | 0 | 18 | 99.58% | 0.9932 | 41.9 | 571 | [圖](../../runs/e3-m4-v2-random-search-s42/M4/trial-02/attempt-01/learning_curves.png) |
| trial-03 | 16 | Adam | 0.0003 | Exponential Decay | 0 | 0.01 | 20 | 98.34% | 0.9794 | 35.8 | 807 | [圖](../../runs/e3-m4-v2-random-search-s42/M4/trial-03/attempt-01/learning_curves.png) |
| trial-04 | 16 | Adam | 0.0001 | Exponential Decay | 0.1 | 0.01 | 19 | 99.31% | 0.9901 | 35.7 | 806 | [圖](../../runs/e3-m4-v2-random-search-s42/M4/trial-04/attempt-01/learning_curves.png) |
| trial-05 | 16 | Adam | 0.0001 | Cyclical LR | 0 | 0 | 20 | 99.71% | 0.9951 | 34.5 | 806 | [圖](../../runs/e3-m4-v2-random-search-s42/M4/trial-05/attempt-01/learning_curves.png) |
| trial-06 | 8 | AdamW | 0.0003 | Exponential Decay | 0.1 | 0.01 | 14 | 99.38% | 0.9916 | 43.5 | 570 | [圖](../../runs/e3-m4-v2-random-search-s42/M4/trial-06/attempt-01/learning_curves.png) |
| trial-07 | 8 | AdamW | 0.0001 | Exponential Decay | 0.1 | 0.001 | 18 | 99.63% | 0.9939 | 43.9 | 570 | [圖](../../runs/e3-m4-v2-random-search-s42/M4/trial-07/attempt-01/learning_curves.png) |
| trial-08 | 32 | AdamW | 0.0003 | Cyclical LR | 0.1 | 0 | 20 | **99.78%** | **0.9964** | 33.1 | 1299 | [圖](../../runs/e3-m4-v2-random-search-s42/M4/trial-08/attempt-01/learning_curves.png) |
| trial-09 | 8 | AdamW | 0.0001 | Cyclical LR | 0 | 0.01 | 20 | 99.69% | 0.9950 | 39.8 | 571 | [圖](../../runs/e3-m4-v2-random-search-s42/M4/trial-09/attempt-01/learning_curves.png) |
| trial-10 | 32 | SGD | 0.01 | Exponential Decay | 0 | 0.01 | 20 | 94.47% | 0.9098 | 32.1 | 1217 | [圖](../../runs/e3-m4-v2-random-search-s42/M4/trial-10/attempt-01/learning_curves.png) |

## 實驗產物

- Run ID `e3-m4-v2-random-search-s42`。
- [搜尋設定](../../runs/e3-m4-v2-random-search-s42/plan.json)。
- [完整結果 JSON](../../runs/e3-m4-v2-random-search-s42/summary.json)。
- [最佳模型權重](../../runs/e3-m4-v2-random-search-s42/M4/trial-08/attempt-01/best.pt)。
- [最佳 trial 逐輪紀錄](../../runs/e3-m4-v2-random-search-s42/M4/trial-08/attempt-01/history.jsonl)。
- 所有權重保存在原 run 目錄；未執行 heldout 評估。
