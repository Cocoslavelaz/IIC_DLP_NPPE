# 植物葉片病害分類

本專案比較六種 CNN 架構與初始化設定在 38 類植物葉片影像上的表現。三位組員各負責一組實驗分析，並引用共用的正式模型結果。第一輪以六個模型各完成一個可重現的正式 run 為目標。

## 三人分工

| 組員 | 負責的實驗分析 | 負責產出的模型與共用工作 |
| --- | --- | --- |
| 張緯平 | E1 比較從頭訓練的 M1、M2、M3 | M1 Custom CNN、M2 VGG-16（隨機初始化），以及共用切分與前處理 |
| Wei-To Ho | E2 成對比較 M2 與 M5、M3 與 M4，評估 ImageNet 預訓練的影響 | M3 ResNet-34（隨機初始化）、M4 ResNet-34（ImageNet 預訓練） |
| Hsi-Chen | E3 比較 M4、M5、M6 的預測表現與運算成本 | M5 VGG-16、M6 ConvNeXt-Tiny（皆為 ImageNet 預訓練），以及協調正式評估 |

M1 至 M3 訓練全部層，M4 至 M6 使用 ImageNet 權重初始化並微調全部層。各實驗在自己的目錄記錄比較條件、引用的 `run_id` 與分析。E1 引用 M3，E2 引用 M2、M5，E3 引用 M4，各組使用對應模型在共用協議下的正式結果。

## 建立 Conda 環境

以下步驟適用於 Windows x64 和使用 NVIDIA GPU 的組員。可使用 Anaconda、[Miniforge](https://github.com/conda-forge/miniforge#download) 或既有的 Conda。在 Anaconda Prompt、Miniforge Prompt 或已啟用 Conda 的終端機切換至專案根目錄，再執行以下指令。`.venv` 是此專案的 Conda 環境目錄，已由 `.gitignore` 排除。

```text
conda create --prefix ./.venv --override-channels -c conda-forge python=3.12 pip -y
conda run --prefix ./.venv python -m pip install -r requirement.txt
```

`requirement.txt` 固定了 [CUDA 12.8 版 PyTorch](https://pytorch.org/get-started/previous-versions/) 與 Pillow。GPU 執行需要相容的 [NVIDIA 驅動程式](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/)。PyTorch 的 wheel 已包含所需的 CUDA 執行庫。

以下指令只驗證 CUDA 與 Pillow。成功時會印出套件版本、GPU 名稱及 `cuda:0 6.0`。

```text
conda run --prefix ./.venv python -c "import torch; from PIL import Image; print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda, 'Pillow', Image.__version__); assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.cuda.get_device_name(0)); x = torch.tensor([1., 2.], device='cuda') * 2; assert x.sum().item() == 6; print(x.device, x.sum().item())"
```

## 專案目錄

```text
project/
├── train/                   # 現有的標籤影像，依類別存放
├── test/                    # 現有的 Kaggle 無標籤競賽影像
├── sample_submission.csv    # 現有的 Kaggle 提交範本
├── data/
│   ├── manifests/            # 切分清單與類別映射
│   └── audit/                # 重複及同源影像查核紀錄
├── configs/
│   └── models/               # M1–M6 的模型設定
├── src/                      # 共用資料載入、訓練與評估程式
├── experiments/
│   ├── e1/
│   ├── e2/
│   └── e3/
└── runs/                     # 每次執行的本機輸出
```

共用設定預定放在 `configs/common.yaml`，模型設定預定放在 `configs/models/m1.yaml` 至 `m6.yaml`。共用切分清單與類別映射已放在 `data/manifests/`，模型設定與訓練程式由各組實作後加入。

## 共用資料切分規則

1. 以 `train/` 內的有標籤影像建立固定且近似分層的 70% 訓練、15% 驗證、15% 保留測試切分。保留測試在清單中標為 `heldout`。根目錄的 `test/` 保留作 Kaggle 推論，提交格式依 `sample_submission.csv`。
2. 先查核完全重複及可確認的同源影像，將同組影像分配到同一子集。群組完整性優先於精確類別比例。檔名相似可作為查核線索，確認後才依同源群組處理。將組別與查核依據記在 `data/audit/image_groups.csv`，並記錄跨 `train/` 與競賽 `test/` 的重複項。
3. 將定版清單存為 `data/manifests/split_v1.csv`，欄位為 `relative_path,class_idx,group_id,split`。影像路徑相對於專案根目錄，`split` 使用 `train`、`val` 或 `heldout`。共用的 38 類索引存為 `data/manifests/class_to_idx.json`。定版時記錄切分 seed 和各子集類別數，先確認各子集間沒有重疊的群組，再交給六個模型使用。切分變更時建立新版本。
4. 所有影像轉為 RGB，將整張圖縮放至 224×224，並使用 ImageNet 通道統計做正規化。輕量翻轉和旋轉只用於 `train`，`val` 與 `heldout` 採用確定性的前處理。
5. 用 `train` 訓練，透過 `val` 選超參數、停止時點與 checkpoint。等設定定稿後，再用 `heldout` 做正式評估。E2 的每一對模型應沿用相同的切分、前處理、評估方式與可比的訓練預算，並記錄各自調出的學習率。


### `split_v1` 紀錄

此版使用固定 seed `42`。類別依資料夾名稱排序後由 0 編號。各類別按 70/15/15 取整分配名額，同分時依 `train`、`val`、`heldout` 順序補足餘數。分配前用 seed 打散群組，再優先處理較大的群組。

43,429 張有標籤影像分為 `train` 30,400 張、`val` 6,521 張、`heldout` 6,508 張。共 477 個包含多張有標籤影像的群組，均在單一子集內。

`data/audit/image_groups.csv` 記錄檔案及解碼後 RGB 像素的 SHA-256 比對結果。兩種比對都找到相同的 16 對 `train/` 內重複影像，以及 4 對橫跨 `train/` 與 Kaggle `test/` 的重複影像。`filename_candidate` 紀錄依類別內的來源名稱及 `_copy`／`_Day_` 命名規則保守合併的候選群組。這些候選仍待人工確認，任何之後確認的新關聯應在下一版切分處理。

<details>
<summary>各類別在三個子集的影像數</summary>

| 類別 | train | val | heldout |
| --- | ---: | ---: | ---: |
| Apple_Apple_scab | 353 | 76 | 75 |
| Apple_Black_rot | 347 | 75 | 74 |
| Apple_Cedar_apple_rust | 154 | 33 | 33 |
| Apple_healthy | 921 | 198 | 197 |
| Blueberry_healthy | 841 | 180 | 180 |
| Cherry_including_sour_healthy | 478 | 103 | 102 |
| Cherry_including_sour_Powdery_mildew | 589 | 126 | 126 |
| Corn_maize_Cercospora_leaf_spot_Gray_leaf_spot | 287 | 62 | 61 |
| Corn_maize_Common_rust_ | 667 | 143 | 143 |
| Corn_maize_healthy | 650 | 140 | 139 |
| Corn_maize_Northern_Leaf_Blight | 552 | 118 | 118 |
| Grape_Black_rot | 661 | 142 | 141 |
| Grape_Esca_Black_Measles_ | 774 | 166 | 166 |
| Grape_healthy | 236 | 51 | 51 |
| Grape_Leaf_blight_Isariopsis_Leaf_Spot_ | 602 | 129 | 129 |
| Orange_Haunglongbing_Citrus_greening_ | 3083 | 661 | 661 |
| Peach_Bacterial_spot | 1286 | 276 | 275 |
| Peach_healthy | 202 | 43 | 43 |
| Pepper,_bell_Bacterial_spot | 558 | 120 | 119 |
| Pepper,_bell_healthy | 828 | 177 | 177 |
| Potato_Early_blight | 560 | 120 | 120 |
| Potato_healthy | 85 | 18 | 18 |
| Potato_Late_blight | 560 | 120 | 120 |
| Raspberry_healthy | 207 | 45 | 44 |
| Soybean_healthy | 2850 | 611 | 611 |
| Squash_Powdery_mildew | 1028 | 220 | 220 |
| Strawberry_healthy | 255 | 55 | 54 |
| Strawberry_Leaf_scorch | 621 | 133 | 133 |
| Tomato_Bacterial_spot | 1191 | 255 | 255 |
| Tomato_Early_blight | 560 | 120 | 120 |
| Tomato_healthy | 890 | 191 | 191 |
| Tomato_Late_blight | 1069 | 229 | 229 |
| Tomato_Leaf_Mold | 533 | 114 | 114 |
| Tomato_Septoria_leaf_spot | 991 | 213 | 212 |
| Tomato_Spider_mites_Two-spotted_spider_mite | 938 | 201 | 201 |
| Tomato_Target_Spot | 786 | 169 | 168 |
| Tomato_Tomato_mosaic_virus | 208 | 45 | 45 |
| Tomato_Tomato_Yellow_Leaf_Curl_Virus | 2999 | 643 | 643 |

</details>

## 結果交接

- 每次執行使用唯一的 `run_id`，例如 `m3-s42-001`。在 `runs/<run_id>/` 保存實際設定、seed、切分版本、程式版本、GPU 型號、曲線、評估指標與 checkpoint。
- 正式結果記錄 accuracy、macro-F1、各類別指標、混淆矩陣、訓練時間、參數量及峰值 GPU 記憶體。E3 若使用不同 GPU，在表格標明各自硬體。
- 將程式、設定、切分清單與整理後的結果放入版控。整理後的表格可放在各自的 `experiments/` 子目錄，並附上 `run_id` 及共用儲存空間中的 checkpoint 位置。原始影像和本機執行輸出由 `.gitignore` 排除。
