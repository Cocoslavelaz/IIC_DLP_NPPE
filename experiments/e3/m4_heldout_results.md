# E3 M4 ResNet-34 — split_v2 Heldout 正式評估

M4 使用完成 10 組 Random Search 後依最高 validation accuracy 選定的 trial-08、epoch 20 checkpoint。模型由 ImageNet-1K V1 預訓練權重進行 all-layer fine-tuning。Heldout 使用組員的 `split_v2.csv`，共 6,496 張、38 類，與實際訓練計畫的 manifest SHA-256 及類別索引一致。

## 正式結果

| 模型 | 最佳 trial / epoch | Val accuracy | Val macro-F1 | Heldout accuracy | Heldout macro-F1 | 正確 | 誤判 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 ResNet-34 | trial-08 / 20 | 99.78% | 0.9964 | **99.58%** | **0.9942** | 6,469 | 27 |

最佳訓練設定為 batch size 32、AdamW、nominal LR `3e-4`、Cyclical LR、label smoothing 0.1、weight decay 0。評估使用 RTX 3080、batch size 32、4 workers、固定 RGB 224×224 與 ImageNet normalization、無隨機增強。推論以 `model.eval()` 和 `torch.inference_mode()` 完成，無額外訓練或超參數選擇。

27 張誤判中，最常見方向為 Corn Gray Leaf Spot → Corn Northern Leaf Blight（7 張），反向混淆 4 張。完整逐類指標與各混淆方向保存在下方檔案。

## Confusion matrix

![M4 ResNet-34 split_v2 heldout confusion matrix](m4_heldout_confusion_matrix.png)

Row 為真實類別，column 為預測類別。顏色按真實類別樣本數正規化，格內標註為原始張數。Accuracy 為全部 6,496 張影像的正確預測比例，macro-F1 為 38 類 F1 的等權重平均。

## 輸出與重現

Run ID `e3-m4-heldout-v2-20261221T143751575381Z`。

| 檔案 | 內容 |
| --- | --- |
| [predictions.csv](../../runs/e3-m4-heldout-v2-20261221T143751575381Z/M4/predictions.csv) | 6,496 張的影像路徑、group ID、真實及預測類別、correct、信心、真實類別機率與全部 38 類 softmax 機率 |
| [confusion_matrix.csv](../../runs/e3-m4-heldout-v2-20261221T143751575381Z/M4/confusion_matrix.csv) | 38×38 原始混淆計數 |
| [class_metrics.csv](../../runs/e3-m4-heldout-v2-20261221T143751575381Z/M4/class_metrics.csv) | 每類 support、precision、recall、F1 |
| [metrics.json](../../runs/e3-m4-heldout-v2-20261221T143751575381Z/M4/metrics.json) | Accuracy、macro-F1、checkpoint 路徑及 SHA-256 |
| [class_to_idx.json](../../runs/e3-m4-heldout-v2-20261221T143751575381Z/class_to_idx.json) | 類別與機率欄位索引對應 |
| [summary.json](../../runs/e3-m4-heldout-v2-20261221T143751575381Z/summary.json) | 評估配置與結果 |

已獨立從逐張預測重建 confusion matrix，確認全部影像路徑、標籤、group ID 與 manifest 完全一致，38 類機率皆為有限值且加總近似 1，重算 accuracy 和 macro-F1 與報告一致。

```powershell
python -m experiments.e3.evaluate_heldout --model M4 --device cuda --batch-size 32 --num-workers 4
```

本結果與 M6 使用同一份 `split_v2`，兩者可進行逐張配對比較。v2 具有 241 組跨子集的候選同源關聯，詳細資料稽核見 [E1 v2](../e1/v2/README.md)。
