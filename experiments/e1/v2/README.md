# E1 v2 — 組員資料切分上的 M2 VGG-16

本次使用組員提供的 train.csv、val.csv、test.csv，維持其資料篩選結果、標籤與原始子集分配。將來源 test.csv 對應為專案內部 `heldout`，與 Kaggle 無標籤 `test/` 區別。共用原本的 `class_to_idx.json`，因此 38 類模型輸出語意相同。

| 子集 | v1 | v2 |
| --- | ---: | ---: |
| Train | 30,400 | 30,316 |
| Validation | 6,521 | 6,496 |
| Heldout | 6,508 | 6,496 |
| 合計 | 43,429 | 43,308 |

全部 43,308 筆均以完整類別資料夾與影像檔名對應到原始檔案，無遺漏、標籤衝突或相同路徑重複。與 v1 相比少 121 張影像；各子集的類別均涵蓋 38 類。v2 另保留組員 CSV 的 `overlaps_original_test` 欄位（train 39、val 6、heldout 6 張標為 1）。

依 v1 的稽核資料，v2 無已知檔案／解碼 RGB SHA-256 完全重複鍵跨內部子集，但有 241 個檔名規則認定的候選同源群組跨子集。這些仍待人工確認。為了重現組員的資料條件，v2 不重新分配或移除這些影像；與 v1 的差異同時包含資料篩選與切分，解讀兩者結果時應注意可能的資料洩漏與樣本難度差異。

資料輸出：[split_v2.csv](../../../data/manifests/split_v2.csv)、[split_v2_audit.json](../../../data/audit/split_v2_audit.json)。v1 清單與原始影像維持原狀。

## M2 搜尋設定

與 E1 v1 相同的 VGG-16 從 scratch 開始，不使用 ImageNet 預訓練權重，完整更新所有層。共用原本 224×224 RGB、ImageNet normalization、train-only 隨機翻轉與小角度旋轉、CrossEntropyLoss、seed 42、4 workers、同樣 10 個凍結 Random Search trial、每組 20 epochs。Val accuracy 選 checkpoint，同一 epoch 記錄 macro-F1、learning curves、訓練時間及峰值 GPU memory。此階段只使用 v2 train/val，不評估 heldout。

```powershell
python -m experiments.e1.v2.prepare_split --source-dir "C:\Users\jeffr\Downloads"
python -m experiments.e1.random_search --models M2 --split-manifest data/manifests/split_v2.csv --device cuda --num-workers 4 --run-dir runs/e1-v2-m2-random-search-s42
```

同一 `--run-dir` 可在中斷後重跑，會復用已完成的 trial。`plan.json` 會保存 v2 manifest SHA-256；每個 trial 的 `config.json` 都標示 `split_v2.csv`。結果以 `runs/e1-v2-m2-random-search-s42/summary.json`、各 trial 的 learning curves 與 best.pt 為準。
