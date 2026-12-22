# E3 M4 ResNet-34、M5 VGG-16 與 M6 ConvNeXt-Tiny

M4 使用 torchvision ResNet-34 的 `ResNet34_Weights.IMAGENET1K_V1` 預訓練權重，將最後全連接層替換為 Linear(512,38)。所有參數均參與 fine-tuning，沿用相同 10 組搜尋設定；每組重新載入相同的預訓練權重與隨機初始化的新分類頭。

M5 使用標準 torchvision VGG-16 的 `VGG16_Weights.IMAGENET1K_V1` 預訓練權重，保留所有卷積層及前兩個全連接層的預訓練參數，將最後 Linear(4096,1000) 替換為 Linear(4096,38)。所有參數均參與 fine-tuning，使用同一 trial 的 optimizer 與 LR。每組重新載入同一份 ImageNet 權重並隨機初始化新分類頭。

M6 使用 torchvision ConvNeXt-Tiny，載入固定版本的 ImageNet-1K 預訓練權重 `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`，替換最後的 Linear 分類層為 38 類。Backbone、normalization、分類頭均參與更新，所有參數 `requires_grad=True`。每個 trial 重新載入相同 ImageNet 權重，重新隨機初始化分類頭，seed 固定 42；分類頭與 backbone 使用該 trial 相同的 optimizer 和 LR，沒有額外凍結或 warm-up 階段。

## 資料與訓練規則

預設使用組員的 `split_v2.csv`（train 30,316、val 6,496、heldout 6,496），與 M4、M5、M6 的資料條件對齊。共用 38 類索引，資料前處理為確定 RGB、224×224、ImageNet normalization，訓練集才啟用水平及垂直隨機翻轉、小角度旋轉。資料稽核與候選同源跨子集情形見 [E1 v2](../e1/v2/README.md)。如需重現 v1，可傳入 `--split-manifest data/manifests/split_v1.csv`。

搜尋完全沿用 E1 的固定 10 組 trial，未重新抽樣。每組 20 epochs，seed 42、4 workers、CrossEntropyLoss。由最高 validation accuracy 選取最佳 checkpoint，macro-F1 取自同一輪；若相同則保留較早的 epoch 或 trial。搜尋階段只使用 train/val，不評估 heldout。

| Trial | Batch size | Optimizer | LR | Scheduler | Label smoothing | Weight decay |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| 01 | 8 | AdamW | 3e-4 | Fixed LR | 0.1 | 0 |
| 02 | 8 | Adam | 1e-4 | Exponential Decay | 0 | 0 |
| 03 | 16 | Adam | 3e-4 | Exponential Decay | 0 | 1e-2 |
| 04 | 16 | Adam | 1e-4 | Exponential Decay | 0.1 | 1e-2 |
| 05 | 16 | Adam | 1e-4 | Cyclical LR | 0 | 0 |
| 06 | 8 | AdamW | 3e-4 | Exponential Decay | 0.1 | 1e-2 |
| 07 | 8 | AdamW | 1e-4 | Exponential Decay | 0.1 | 1e-3 |
| 08 | 32 | AdamW | 3e-4 | Cyclical LR | 0.1 | 0 |
| 09 | 8 | AdamW | 1e-4 | Cyclical LR | 0 | 1e-2 |
| 10 | 32 | SGD | 1e-2 | Exponential Decay | 0 | 1e-2 |

Cyclical LR 為 triangular mode，base LR = LR/3，max LR = LR×10/3，每 4 epochs 一週期、逐 batch 更新。Exponential Decay 每 epoch 乘 0.95；SGD momentum 0.9。這些共同設定由 E1 搜尋模組直接共用。

## 執行方式

只列出搜尋計畫（不讀取影像、不下載權重、不訓練）：

```powershell
python -m experiments.e3.random_search --dry-run
python -m experiments.e3.random_search --model M4 --dry-run
python -m experiments.e3.random_search --model M5 --dry-run
```

未來正式開始時，於專案根目錄執行。首次使用會由 torchvision 取得預訓練權重，之後共用本機快取。

```powershell
python -m experiments.e3.random_search --device cuda --num-workers 4
```

M5 使用相同 10 組 trial 的正式命令如下。依 M2 的 VGG-16 實測時間估計約 14–15 小時，實際時間待正式訓練確認。

```powershell
python -m experiments.e3.random_search --model M5 --device cuda --num-workers 4 --run-dir runs/e3-m5-v2-random-search-s42
```

M4 的 ResNet-34 正式搜尋可執行：

```powershell
python -m experiments.e3.random_search --model M4 --device cuda --num-workers 4 --run-dir runs/e3-m4-v2-random-search-s42
```

輸出位於 `runs/e3-m6-random-search-s42-<timestamp>/`。每個 trial 保留 `config.json`、`history.jsonl`、`summary.json`、`learning_curves.png` 和 `best.pt`，並記錄學習率、訓練與驗證時間、峰值 GPU allocated memory 及最佳 accuracy/同一輪 macro-F1。`plan.json` 記錄模型初始化、各 trial 和資料清單（v2 同時記錄 SHA-256）。根目錄 `summary.json` 彙整所有已完成的 trial 與最佳模型。中斷後可用 `--run-dir <原本目錄>` 重跑，復用已完成 trial，未完成 trial 從相同初始權重重新訓練。

本次正式 v2 run 使用專案本機權重快取與固定 run 目錄。恢復訓練時可執行：

```powershell
$env:TORCH_HOME = Join-Path (Get-Location).Path 'runs/torch-cache'
python -m experiments.e3.random_search --device cuda --num-workers 4 --run-dir runs/e3-m6-v2-random-search-s42
```

全部 10 組結束後產生完整結果表及最佳 learning curves：

```powershell
python -m experiments.e3.report_results --run-dir runs/e3-m6-v2-random-search-s42
python -m experiments.e3.report_results --run-dir runs/e3-m4-v2-random-search-s42
python -m experiments.e3.report_results --run-dir runs/e3-m5-v2-random-search-s42
```

正式 heldout 評估可由 `python -m experiments.e3.evaluate_heldout --model M4 --device cuda` 或 `--model M6` 重現。已完成的評估與逐張預測路徑見 [M4 heldout 結果](m4_heldout_results.md) 和 [M6 heldout 結果](m6_heldout_results.md)。

M4、M5、M6 的 Kaggle 外部評分見 [跨實驗 Kaggle 提交結果](../kaggle_results.md)。
