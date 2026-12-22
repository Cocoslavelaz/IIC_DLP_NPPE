# E1 模型驗證結果比較

## Heldout 正式評估

四個模型使用各自依 Val accuracy 選出的 checkpoint，在同一份 6,508 張 heldout 影像上完成正式評估。

| 模型 | 最佳 epoch | Heldout accuracy | Heldout macro-F1 | 誤判數 |
| --- | ---: | ---: | ---: | ---: |
| **M1 Custom CNN（C）** | 16 | **99.54%** | **0.9938** | 30 |
| M2 VGG-16 | 17 | 99.17% | 0.9880 | 54 |
| M3 ResNet-34 | 20 | 99.51% | 0.9934 | 32 |
| MLP baseline | 20 | 78.06% | 0.7093 | 1,428 |

完整評估與逐張預測的檔案位置見 [Heldout 正式評估結果](heldout_results.md)。

Kaggle 的 Public / Private Score 另見 [跨實驗 Kaggle 提交結果](../kaggle_results.md)。

## 最新結果：20 個 epochs Random Search

M1（架構 C）、M2 和 M3 共用固定 seed `42` 抽出的 10 組超參數，每組皆從隨機權重開始訓練 20 個 epochs，共 30 組、600 個 epochs。三者使用 RTX 3080、共用前處理及 `split_v1` 的 `train` 和 `val`。下表的 checkpoint 均依最高 Val accuracy 選取，macro-F1 取自同一輪。

| 模型 | 最佳 trial | Batch size | Optimizer | LR | Scheduler | Label smoothing | Weight decay | 最佳 epoch | Val accuracy | Val macro-F1 |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 Custom CNN（C） | 08 | 32 | AdamW | `3e-4` | Cyclical LR | 0.1 | `0` | 16 | 99.43% | 0.9898 |
| M2 VGG-16 | 07 | 8 | AdamW | `1e-4` | Exponential Decay | 0.1 | `1e-3` | 17 | 99.19% | 0.9892 |
| **M3 ResNet-34** | **08** | 32 | AdamW | `3e-4` | Cyclical LR | 0.1 | `0` | **20** | **99.49%** | **0.9927** |

MLP baseline 先前的 20-epoch 最佳結果為第 20 輪的 Val accuracy 77.55%、macro-F1 0.7064，使用固定學習率 `1e-4`、AdamW、batch size 32、weight decay `1e-2`、label smoothing 0.0。

完整 30 組結果見 [Random Search 結果表](random_search_results.md)。下圖比較各模型最佳 trial 的 learning curves，圓點為依 accuracy 選取的 checkpoint。

![E1 Random Search 最佳 trial 的 learning curves](best_learning_curves.png)

## 先前固定設定的 20 個 epochs 結果

四個模型均在 RTX 3080 上從隨機權重訓練 20 個 epochs，使用共用前處理及 [split_v1](../../data/manifests/split_v1.csv) 的 `train` 和 `val`。Optimizer 為 AdamW，seed 為 `42`，weight decay 為 `0.01`。每個模型依最高 `val` accuracy 選取 checkpoint，表中的 macro-F1 取自同一輪。

| 模型 | Batch size | 學習率 | Label smoothing | 最佳 epoch | Val accuracy | Val macro-F1 | Run ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **M1 Custom CNN（C）** | 32 | `3e-4` | 0.1 | **17** | **98.99%** | **0.9845** | `e1-m1-s42-20261217T064652448224Z` |
| M2 VGG-16 | 8 | `1e-4` | 0.0 | 18 | 97.53% | 0.9675 | `e1-m2-s42-20261217T071645214085Z` |
| M3 ResNet-34 | 32 | `1e-4` | 0.0 | 20 | 97.93% | 0.9716 | `e1-m3-s42-20261217T061407784308Z` |
| MLP baseline（`[128, 64]`，ReLU） | 32 | `1e-4` | 0.0 | 20 | 77.55% | 0.7064 | `e1-mlp-s42-20261217T070155168696Z` |

Learning curves 匯出到本機 `runs/e1-learning-curves-20-epochs.png`，包含逐輪訓練 loss、驗證 loss、驗證 accuracy 和 macro-F1。驗證指標圖的圓點標示依 accuracy 選出的 checkpoint。M1 的訓練 loss 使用 label smoothing，各模型的驗證 loss 使用同一套 cross-entropy。

## 先前 10 個 epochs 的結果

三個已完成的模型皆從隨機權重開始訓練，使用共用 Dataset、前處理與 [split_v1](../../data/manifests/split_v1.csv) 的訓練集與驗證集。每次訓練使用 RTX 3080、seed `42`、10 個 epochs 和 AdamW，weight decay 固定為 `0.01`。這些歷史結果均為驗證集指標。

| 模型 | 架構 | Batch size | 學習率 | Label smoothing | 最佳 epoch | Val accuracy | 同一輪 Val macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [M1 Custom CNN](m1_results.md) | 架構 C，5 層 `3×3` 卷積，通道 `[32, 64, 128, 256, 256]`，前三層後 MaxPool | 32 | `3e-4` | `0.1` | **10** | **98.14%** | **0.9731** |
| [M2 VGG-16](m2_results.md) | 標準 VGG-16，輸出 38 類 | 8 | `1e-4` | `0.0` | 10 | 96.04% | 0.9477 |
| MLP baseline（額外基準） | 隱藏層 `[128, 64]`，ReLU | 32 | `1e-4` | `0.0` | 9 | 73.92% | 0.6647 |

每列依最高 `val` accuracy 選擇 epoch。M1 經過兩輪搜尋，MLP 經過四組架構搜尋，M2 使用一次固定設定訓練。表中的分數反映各模型與其實際訓練設定的整體表現。

## M1 與 MLP baseline 的架構差異

| 比較項目 | M1 Custom CNN（架構 C） | MLP baseline |
| --- | --- | --- |
| 輸入表示 | 保留 `3 × 224 × 224` 的空間排列 | 攤平成 150,528 個像素值 |
| 特徵提取 | 五層 `3×3` 卷積在不同位置共用濾波器，前三層後用 MaxPool 下採樣，再用全域平均池化彙整特徵 | 兩個 ReLU 全連接隱藏層 `[128, 64]`，每個輸入位置都有各自的權重 |
| 可訓練參數量 | **988,998** | **19,278,438** |

對葉片影像而言，相似的病斑可能出現在不同位置。卷積能在不同位置重用同一組濾波器，而 MLP 的第一層需要為每個像素位置學習獨立的連接權重。M1 的參數量約為 MLP 的 **1/19.5**。

在同一份 `val` 上，M1 的 accuracy 比 MLP 高 **24.23 個百分點**，兩者在各自最佳 epoch 的 macro-F1 分別為 **0.9731** 和 **0.6647**。這支持選用 M1 作為目前的模型設定。兩者的學習率、label smoothing 和搜尋範圍有差異，因此無法從這次比較量化卷積架構本身帶來的改善。

## Run ID

| 模型 | Run ID |
| --- | --- |
| M1 | `e1-m1-search-s42-20261205T085528616441Z` |
| M2 | `e1-m2-s42-20261205T110501465785Z` |
| MLP baseline | `e1-mlp-s42-20261202T114838375489Z` |
