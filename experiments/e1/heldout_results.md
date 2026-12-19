# E1 Heldout 正式評估

使用 `split_v1` 的 6,508 張 heldout 影像，涵蓋 38 類。M1、M2、M3 使用 30 組 Random Search 中各自依 Val accuracy 選出的最佳 checkpoint，MLP 使用先前 20-epoch 訓練中依 Val accuracy 選出的最佳 checkpoint。評估時使用共用的固定 RGB 轉換、224×224 縮放及 ImageNet 正規化。

| 模型 | 驗證選定 trial | 最佳 epoch | Heldout accuracy | Heldout macro-F1 | 正確數 | 誤判數 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **M1 Custom CNN（C）** | trial-08 | 16 | **99.54%** | **0.9938** | 6,478 | 30 |
| M2 VGG-16 | trial-07 | 17 | 99.17% | 0.9880 | 6,454 | 54 |
| M3 ResNet-34 | trial-08 | 20 | 99.51% | 0.9934 | 6,476 | 32 |
| MLP baseline | `[128, 64]` ReLU | 20 | 78.06% | 0.7093 | 5,080 | 1,428 |

M1 與 M3 的 heldout accuracy 相差兩張正確分類，約 0.031 個百分點。四個模型皆使用同一份 heldout，結果可作配對的誤分類分析。

## Confusion matrices

各圖依真實類別正規化，格內數字為原始影像張數。

| 模型 | 圖檔 |
| --- | --- |
| M1 Custom CNN | [M1 confusion matrix](heldout_confusion_matrices/M1.png) |
| M2 VGG-16 | [M2 confusion matrix](heldout_confusion_matrices/M2.png) |
| M3 ResNet-34 | [M3 confusion matrix](heldout_confusion_matrices/M3.png) |
| MLP baseline | [MLP confusion matrix](heldout_confusion_matrices/MLP.png) |

## 評估資料輸出

本機 run ID 為 `e1-heldout-20261219T114229303093Z`。其 `M1/`、`M2/`、`M3/`、`MLP/` 各子目錄皆包含以下檔案。

| 檔案 | 內容 |
| --- | --- |
| `predictions.csv` | 6,508 張影像的相對路徑、group ID、真實與預測類別、是否正確、預測信心，以及全部 38 類 softmax 機率 |
| `confusion_matrix.csv` | 38×38 的原始混淆矩陣計數，列為真實類別，欄為預測類別 |
| `confusion_matrix.png` | 按真實類別正規化的混淆矩陣，標註原始計數 |
| `class_metrics.csv` | 每類 support、precision、recall 和 F1 |
| `metrics.json` | 整體 accuracy、macro-F1、驗證選定的 epoch、checkpoint 路徑與 SHA-256 |

根目錄的 `class_to_idx.json` 定義 `prob_0` 至 `prob_37` 的對應類別，`summary.json` 匯整四個模型。評估腳本為 [evaluate_heldout.py](evaluate_heldout.py)。
