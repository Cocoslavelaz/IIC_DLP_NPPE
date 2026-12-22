# E3 M6 ConvNeXt-Tiny — split_v2 Heldout 正式評估

M6 使用完成全部 10 組 Random Search 後，依最高 validation accuracy 選定的 trial-05、epoch 16 checkpoint。模型由 ImageNet-1K V1 預訓練權重進行 all-layer fine-tuning。Heldout 使用組員資料切分的 `split_v2.csv`，共 6,496 張、38 類，與實際訓練計畫的 manifest SHA-256 和類別索引完全一致。

## 正式結果

| 模型 | 最佳 trial / epoch | Val accuracy | Val macro-F1 | Heldout accuracy | Heldout macro-F1 | 正確 | 誤判 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M6 ConvNeXt-Tiny | trial-05 / 16 | 99.85% | 0.9980 | **99.69%** | **0.9952** | 6,476 | 20 |

最佳設定為 batch size 16、Adam、nominal LR `1e-4`、Cyclical LR、label smoothing 0、weight decay 0。評估使用 RTX 3080、batch size 32、4 workers、固定 RGB 224×224 與 ImageNet normalization、無隨機增強。以 `model.eval()` 和 `torch.inference_mode()` 載入最佳模型完成推論，無額外訓練或超參數選擇。

20 張誤判中，最常見方向為 Corn Gray Leaf Spot → Corn Northern Leaf Blight（5 張）。完整逐類指標、各混淆方向及逐張預測保存在下方檔案，以利後續 Error Analysis。

## Confusion matrix

![M6 ConvNeXt-Tiny split_v2 heldout confusion matrix](m6_heldout_confusion_matrix.png)

Row 為真實類別、column 為預測類別，顏色按真實類別樣本數正規化，格內標註為原始張數。Accuracy 以全部 6,496 張的正確預測比例計算，macro-F1 為 38 類 F1 的等權重平均。

## 輸出與重現

Run ID `e3-m6-heldout-v2-20261221T061121398152Z`。

| 檔案 | 內容 |
| --- | --- |
| [predictions.csv](../../runs/e3-m6-heldout-v2-20261221T061121398152Z/M6/predictions.csv) | 6,496 張的影像路徑、group ID、真實及預測類別、correct、預測信心、真實類別機率與 `prob_0` 至 `prob_37` |
| [confusion_matrix.csv](../../runs/e3-m6-heldout-v2-20261221T061121398152Z/M6/confusion_matrix.csv) | 38×38 原始混淆計數 |
| [class_metrics.csv](../../runs/e3-m6-heldout-v2-20261221T061121398152Z/M6/class_metrics.csv) | 每類 support、precision、recall、F1 |
| [metrics.json](../../runs/e3-m6-heldout-v2-20261221T061121398152Z/M6/metrics.json) | 整體 accuracy、macro-F1、checkpoint 路徑及 SHA-256 |
| [class_to_idx.json](../../runs/e3-m6-heldout-v2-20261221T061121398152Z/class_to_idx.json) | 38 類機率與索引對應 |
| [summary.json](../../runs/e3-m6-heldout-v2-20261221T061121398152Z/summary.json) | 評估配置與完整結果 |

已獨立由逐張預測重建 confusion matrix，驗證所有影像路徑、標籤、group ID 和 manifest 完全一致，全部 38 類機率有限且加總近似 1，並重算 accuracy 與 macro-F1 確認與報告一致。

評估指令（由專案根目錄執行）：

```powershell
python -m experiments.e3.evaluate_heldout --device cuda --batch-size 32 --num-workers 4
```

使用 `split_v2` 的結果可和採同一份切分的 M4/M5 比較。v1 與 v2 有不同子集成員，且 v2 具 241 組跨子集的候選同源關聯；相關資料稽核見 [E1 v2](../e1/v2/README.md)。
