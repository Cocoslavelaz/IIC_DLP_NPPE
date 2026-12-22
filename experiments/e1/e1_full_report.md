# E1 實驗完整報告：從隨機初始化比較植物葉片病害分類架構

張緯平｜Deep Learning 期末專題｜資料截至 2026 年 12 月 22 日

## 摘要

本實驗探討不同神經網路架構在植物葉片 38 類影像分類任務中的表現。主要比較從隨機初始化開始訓練的 M1 Custom CNN、M2 VGG-16、M3 ResNet-34，並加入非卷積的 MLP 作為基準。使用固定 seed 42 建立共用的 70/15/15 近似分層切分，以群組完整性避免已知重複或同源影像跨內部子集。所有模型共用 RGB、224×224、ImageNet normalization，以及只作用在訓練集的輕量資料增強。

實驗先搜尋 MLP 的全連接架構及 M1 的卷積架構，接著將訓練延長至 20 epochs，最後對三種 CNN 使用相同的 10 組隨機搜尋設定，各自訓練 20 epochs。正式 Random Search 共 30 次訓練、600 epochs、約 24.11 小時。以 validation accuracy 選擇 checkpoint，再在 6,508 張獨立 heldout 影像上評估 accuracy、macro-F1 與 confusion matrix。

M1 的 heldout accuracy 為 **99.54%**、macro-F1 為 **0.9938**，參數量僅 988,998，為三種 CNN 中表現最佳且最節省資源的單一模型。M3 的 validation accuracy 最高（99.49%），heldout accuracy 99.51%，與 M1 僅差兩張影像。M2 達到 99.17% heldout accuracy，但計算與參數成本較高。MLP 的 heldout accuracy 為 78.06%，macro-F1 0.7093。三個 CNN 的等權重 Soft Voting 在報告整理時以既有 heldout 機率重新計算，得到 99.74% accuracy 與 0.9963 macro-F1，反映三個模型有部分互補的錯誤。

進一步使用 Grad-CAM 和 Occlusion Sensitivity 觀察共同誤判案例，分析最常見的玉米灰葉斑病與北方葉枯病、番茄早疫病與晚疫病混淆。Kaggle 的無標籤 test 與內部 heldout 屬不同評估資料，競賽首次回報約 0.58 的分數，排查發現類別排序差異可能導致提交編號不一致。修正後最新提交截圖顯示 M1 的 Public/Private Score 皆為 0.9961，M2 為 0.9904/0.9924，M3 為 0.9957/0.9963，與編號問題的解釋一致。

**關鍵詞**　植物病害分類、CNN、VGG-16、ResNet-34、MLP、Random Search、Grad-CAM、Soft Voting

## 1. 研究動機與實驗設計

### 1.1 研究問題

1. 在相同資料、前處理與訓練預算下，從零訓練的輕量自訂 CNN、VGG-16 和 ResNet-34，有何分類表現與資源需求差異？
2. 卷積網路能否比直接攤平影像的 MLP 更有效學習病斑的空間與局部紋理特徵？
3. 在固定 20 epochs 及相同 10 組超參數候選的條件下，不同架構偏好的訓練設定為何？
4. 最佳模型對哪些病害最容易混淆，模型對相同影像的視覺解釋有何異同？
5. 三個 CNN 的機率平均是否能減少單一模型的部分錯誤？

### 1.2 E1 的定位

| 模型 | 架構 | 初始化 | 實驗角色 |
| --- | --- | --- | --- |
| Baseline | MLP（Multilayer Perceptron） | 隨機 | 比較卷積空間特徵的價值 |
| M1 | Custom CNN（架構 C） | 隨機 | 輕量自訂架構 |
| M2 | VGG-16 | 隨機 | 經典深層串接式 CNN |
| M3 | ResNet-34 | 隨機 | 具有 residual connections 的更深 CNN |

E1 比較三種從頭訓練的架構。E2 可使用 M2、M3 與相應 ImageNet 預訓練模型進行配對比較，E3 另分析預訓練架構與計算成本。E1 本身沒有測試 pretrained initialization 的增益。

### 1.3 控制條件與分析因素

共同條件為資料切分、類別索引、影像尺寸、前處理、訓練集增強、訓練 seed、評估指標與三個 CNN 的超參數候選表。模型架構為主要分析因素，batch size、optimizer、learning rate、scheduler、label smoothing、weight decay 為 Random Search 的可調因素。

正式搜尋以固定 20 epochs 比較，因此控制的是資料走訪輪數和搜尋次數。不同 batch size 的梯度更新次數與各模型算力需求天然不同，須在分析時同時報告訓練時間和顯存。MLP 先前使用自己的架構搜尋及固定設定，定位為額外 baseline，三種 CNN 的共同搜尋表並未套用至 MLP。

## 2. 資料集與資料切分

### 2.1 資料集概況

任務是單標籤、多類別分類，每張影像屬於 38 種植物與健康／疾病組合中的一類。原始 `train/` 內有 43,429 張有標籤影像，類別透過父資料夾名稱取得。Kaggle 獨立 `test/` 內有 10,876 張無標籤影像，兩者共 54,305 張，提交範本為 `sample_submission.csv`。

| 子集 | 來源 | 影像數 | 占有標籤影像比例 | 用途 |
| --- | --- | ---: | ---: | --- |
| Train | 原始 train/ | 30,400 | 約 70% | 更新模型參數 |
| Validation | 原始 train/ | 6,521 | 約 15% | 選最佳超參數、epoch 和 checkpoint |
| Heldout | 原始 train/ | 6,508 | 約 15% | 正式內部評估和 error analysis |
| Kaggle test | 原始 test/ | 10,876 | — | 最終推論及外部競賽評分 |
| 有標籤合計 | 原始 train/ | 43,429 | 100% | 建立 split_v1 |

類別分布不均衡。樣本數最多的 Orange Citrus Greening 有 4,405 張，最少的 Potato healthy 只有 121 張，約 36.4 倍的差距。因此同時使用整體 accuracy 與 macro-F1 評估模型。38 類的完整樣本數與誤判數列於附錄 A。

![38 類在 train、val、heldout 的數量分布](report_figures/dataset_distribution.png)

### 2.2 固定分層切分與防止資料洩漏

1. 依資料夾名稱取得類別與建立本機 `class_to_idx.json`。現行索引以不區分英文字母大小寫的字母順序編排，範圍 0–37。
2. 使用檔案 SHA-256 與解碼後 RGB 像素 SHA-256 檢查完全重複影像。兩種比對皆找到 16 對原始 train 內的完全重複影像，以及 4 對跨 train 與 Kaggle test 的重複影像。
3. 依已確認同源關係以及保守的檔名規則建立 group ID。`filename_candidate` 包含來源名稱或 `_copy`、`_Day_` 規則判定的候選關聯，仍有待人工確認。
4. 每個類別按 70/15/15 計算目標名額，使用 seed 42 打散群組，優先分配較大的群組。群組完整性優先於精確比例，結果為近似分層。
5. 將同組內有標籤影像分配在同一子集，輸出 `split_v1.csv`。本次再次查核共 42,846 個 group ID，其中 477 個由多張有標籤影像構成，跨 train/val/heldout 的 group ID 數為 0。

| 檔案 | 功能 |
| --- | --- |
| [split_v1.csv](../../data/manifests/split_v1.csv) | relative_path、class_idx、group_id、split |
| [class_to_idx.json](../../data/manifests/class_to_idx.json) | 本機類別名稱對 0–37 索引 |
| [image_groups.csv](../../data/audit/image_groups.csv) | 重複影像與候選同源關聯稽核 |

各實驗沿用共同 manifest，原始影像保持原位置。完全重複與已分組的同源候選都集中於單一內部子集，但其餘尚未辨認的近似影像仍可能存在。先前發現的四對跨競賽 test 重複影像已記錄在稽核表，競賽推論沿用模型正常預測流程，未以其已知標籤覆蓋提交答案。

### 2.3 為何使用 70/15/15

本實驗需要大量模型訓練，固定切分可讓組員重用同一 Dataset 並保留可比較的獨立 heldout。五折交叉驗證通常需要每組設定訓練五個模型，當設定增至每個架構 10 組，計算成本會大幅增加，因此正式實驗採單次固定切分。相對應的限制是結果未涵蓋不同切分的變動程度。

## 3. 共用資料前處理與資料增強

共用實作為 [src/dataset.py](../../src/dataset.py)，由 `PlantDiseaseDataset` 讀取 `split_v1.csv` 與 `class_to_idx.json`，回傳 `(image_tensor, class_idx)`；`preprocess_image` 同時提供 Kaggle test 推論。

### 3.1 固定前處理

| 順序 | 操作 | 實際設定 | 目的 |
| --- | --- | --- | --- |
| 1 | RGB 轉換 | Pillow `convert("RGB")` | 統一為三色彩通道 |
| 2 | 影像縮放 | 224×224，Bilinear interpolation | 固定網路輸入尺寸 |
| 3 | Tensor 化 | HWC → CHW，float32 | PyTorch 輸入格式為 3×224×224 |
| 4 | 像素縮放 | pixel / 255 | 將 0–255 強度轉至 [0,1] |
| 5 | 通道正規化 | ImageNet mean/std | 統一各模型輸入的數值尺度 |

ImageNet 正規化的實際公式為 `x_norm[c] = (x[c] / 255 - mean[c]) / std[c]`。

| Channel | Mean | Std |
| --- | ---: | ---: |
| R | 0.485 | 0.229 |
| G | 0.456 | 0.224 |
| B | 0.406 | 0.225 |

這是逐通道標準化。即使模型皆由隨機權重開始訓練，共用 ImageNet 統計仍能提供一致的資料尺度，也讓後續與預訓練模型的輸入規則對齊。使用 ImageNet 統計本身並不代表使用 ImageNet 預訓練權重。

### 3.2 Train-only Data Augmentation

| 資料增強 | 機率 | 實際實作 |
| --- | ---: | --- |
| Random horizontal flip | 50% | 水平鏡射 |
| Random vertical flip | 50% | 垂直鏡射 |
| Small-angle rotation | 30% | 均勻取樣 −10° 至 +10° |

三項隨機決定彼此獨立。旋轉使用 bilinear interpolation、`expand=True` 保留旋轉後畫面，再用 `ImageOps.pad` 等比例縮放並補至 224×224，填補顏色 RGB `(124,116,104)`，在 ImageNet 正規化後接近零。若未旋轉，最後直接縮放整張圖至 224×224。翻轉與小角度旋轉保留葉片病害標籤，同時提供不同影像方向，減少位置依賴。

Val、heldout 與 Kaggle test 一律使用確定性前處理，沒有隨機翻轉、旋轉或 test-time augmentation（TTA）。沒有使用 ColorJitter、Cutout、MixUp、CutMix、重採樣、class weighting 或額外影像去背。所有增強於 Dataset 讀取時即時發生，不修改原始檔案。

```mermaid
flowchart LR
    A[原始有標籤影像] --> B[split_v1 群組與分層切分]
    B --> C[Train 30,400]
    B --> D[Validation 6,521]
    B --> E[Heldout 6,508]
    C --> F[RGB + 隨機翻轉及旋轉]
    D --> G[RGB]
    E --> G
    T[Kaggle test 10,876] --> G
    F --> H[224×224 + CHW float32 + ImageNet normalization]
    G --> H
    H --> I[MLP / Custom CNN / VGG-16 / ResNet-34]
```

## 4. 模型架構與初始化

### 4.1 MLP baseline

MLP 將 3×224×224 的 RGB Tensor 攤為 150,528 維向量，經由兩層全連接隱藏層 `[128, 64]` 與 ReLU，再輸出 38 個 logits，最終模型參數量為 **19,278,438**。

```text
3×224×224 → Flatten (150,528)
→ Linear(150528,128) → ReLU
→ Linear(128,64) → ReLU
→ Linear(64,38) → logits
```

MLP 支援設定隱藏層數量、各層寬度、ReLU/GELU activation。實際初期只比較 ReLU 的四種寬度組合，沒有執行 GELU 或不同初始化方法的搜尋。大部分參數位於輸入至第一隱藏層，像素位置各有獨立權重，缺乏卷積的局部權重共享。其角色是檢驗缺少卷積空間歸納偏好的簡單基準，而非代表所有可能的 MLP 影像架構。

### 4.2 M1 Custom CNN（架構 C）

經七種候選比較，選用五層卷積的 C 架構。每個卷積之後使用 BatchNorm2d 與 ReLU。第一次卷積 stride 2，其他 stride 1，kernel 3×3、padding 1、bias=False。前三個卷積區塊後使用 2×2 stride 2 MaxPool，末端全域平均池化後接 Linear(256,38)。

| 階段 | Layer | 輸出形狀（C×H×W） |
| --- | --- | --- |
| Input | RGB | 3×224×224 |
| Block 1 | Conv(3→32, stride 2) + BN + ReLU + MaxPool | 32×56×56 |
| Block 2 | Conv(32→64) + BN + ReLU + MaxPool | 64×28×28 |
| Block 3 | Conv(64→128) + BN + ReLU + MaxPool | 128×14×14 |
| Block 4 | Conv(128→256) + BN + ReLU | 256×14×14 |
| Block 5 | Conv(256→256) + BN + ReLU | 256×14×14 |
| Classifier | AdaptiveAvgPool(1) + Flatten + Linear | 38 logits |

參數量 **988,998**。局部卷積可重複偵測不同位置的病斑與紋理，全域平均池化以較少的分類頭參數整合空間特徵。M1 比 MLP 少約 19.5 倍參數。

### 4.3 M2 VGG-16

使用 torchvision `vgg16(weights=None, num_classes=38)`。標準 VGG-16 包含 13 層卷積及 3 層全連接，卷積 kernel 為 3×3、stride 1、padding 1，五個區塊各在末端使用 MaxPool2d(2,2)。使用 ReLU、標準 Dense 分類頭，兩個隱藏層後各有 dropout 0.5。此版本為標準 `vgg16`，沒有額外加入 BatchNorm 的 `vgg16_bn` 變體。

| 區塊 | 卷積層數 / 通道 | Pooling 後尺寸 |
| --- | --- | --- |
| 1 | 2 / 64 | 64×112×112 |
| 2 | 2 / 128 | 128×56×56 |
| 3 | 3 / 256 | 256×28×28 |
| 4 | 3 / 512 | 512×14×14 |
| 5 | 3 / 512 | 512×7×7 |
| 分類頭 | AdaptiveAvgPool(7×7) → Flatten → 4096 → 4096 → 38 | 38 logits |

參數量 **134,416,230**。大量參數來自全連接分類頭，提供高表示容量，也帶來較大的記憶體及訓練時間需求。架構文獻為 [Simonyan & Zisserman, VGG](https://arxiv.org/abs/1409.1556)。

### 4.4 M3 ResNet-34

使用 torchvision `resnet34(weights=None, num_classes=38)`。由 7×7 stride 2 初始卷積、BN、ReLU 與 3×3 stride 2 MaxPool 開始，經四個 residual stages，BasicBlock 數量為 `[3,4,6,3]`，每個 BasicBlock 包含兩層 3×3 卷積和 identity/投影 shortcut。最後使用 AdaptiveAvgPool(1×1) 及 Linear(512,38)。

| 階段 | BasicBlock 數 / 通道 | 輸出形狀 |
| --- | --- | --- |
| Stem | Conv7×7 + BN + ReLU + MaxPool | 64×56×56 |
| layer1 | 3 / 64 | 64×56×56 |
| layer2 | 4 / 128 | 128×28×28 |
| layer3 | 6 / 256 | 256×14×14 |
| layer4 | 3 / 512 | 512×7×7 |
| Classifier | Global Average Pooling + Linear | 38 logits |

Residual connection 以 `F(x) + x` 的型式讓訊息通過捷徑路徑，在尺寸變化時搭配投影，有助於訓練更深的網路。參數量 **21,304,166**，介於 M1 和 M2 之間。架構文獻為 [He et al., ResNet](https://arxiv.org/abs/1512.03385)。

### 4.5 架構總結與初始化方法

| 模型 | 主要可學習層 | 參數量 | 模型相對 M1 的參數倍數 |
| --- | --- | ---: | ---: |
| MLP | 3 個全連接層 | 19,278,438 | 19.49× |
| M1 | 5 Conv + 1 Linear | 988,998 | 1.00× |
| M2 | 13 Conv + 3 Linear | 134,416,230 | 135.91× |
| M3 | ResNet-34，16 個 BasicBlock | 21,304,166 | 21.54× |

所有模型皆使用隨機初始化且不凍結層。M1 和 MLP 使用各 PyTorch layer 預設的初始化（Conv2d/Linear 的預設 Kaiming-uniform 型式，BN 預設 scale 1、bias 0）。Torchvision VGG-16 對卷積採 Kaiming normal，Linear 權重採標準差 0.01 的 normal；ResNet-34 對卷積採 Kaiming normal，BN scale 1、bias 0，最後 Linear 依 PyTorch 預設初始化。初始化方法因架構而有不同的 library 預設，本實驗沒有將初始化種類設定為獨立搜尋因素，也沒有針對單獨的 Dropout、BN 設計進行消融實驗。

## 5. 訓練流程、評估指標與環境

### 5.1 軟硬體環境

| 項目 | 實際紀錄 |
| --- | --- |
| OS / 環境 | Windows，Conda 專案 prefix `.venv`，Python 3.12.16 |
| GPU | NVIDIA GeForce RTX 3080（10 GiB 顯存） |
| PyTorch | 2.11.0+cu128（CUDA build 12.8） |
| torchvision | 0.26.0+cu128 |
| Pillow / NumPy / Matplotlib | 13.0.0 / 2.5.5 / 3.11.2（依 `requirement.txt`） |
| DataLoader | 4 workers（正式搜尋），train shuffle=True，val/heldout/test 固定順序 |
| 隨機 seed | 資料切分、抽樣及每次訓練均以 42 固定 |
| 精度 | float32 正常訓練；未使用 AMP 或梯度累積 |

模型建構前設定 `torch.manual_seed(42)`，建完模型後再次設定種子，DataLoader 使用固定 generator，以控制不同模型的初始 shuffle 與增強隨機狀態。但 GPU 算子沒有設定 deterministic algorithms 強制模式，跨硬體或版本仍可能出現微小數值／訓練結果差異，本實驗也未重複多個訓練 seed。

### 5.2 每個 epoch 的訓練與驗證

1. 建立固定的 train/val Dataset、model、optimizer、loss 與 scheduler。
2. 使用 `model.train()` 開啟訓練模式，讀取一批 train 影像與真實類別並移至 GPU。
3. `optimizer.zero_grad(set_to_none=True)` 清除上一輪梯度，forward 計算 38 維 logits。
4. 使用 cross-entropy 計算 batch loss，執行 `loss.backward()` 與 `optimizer.step()`，若使用 Cyclical LR 則逐 batch 更新 scheduler。
5. 累積按樣本數加權的 train loss，完成整個 epoch 後以 `model.eval()` 和 `torch.inference_mode()` 進行完整 validation。
6. 驗證使用不加 label smoothing 的 CrossEntropyLoss，計算 val loss、accuracy、macro-F1；若為 Exponential Decay 則每 epoch 更新學習率。
7. 將逐輪 loss、accuracy、macro-F1 和 learning rate 資訊寫入 `history.jsonl`。若 val accuracy 嚴格高於已保存最佳值，保存當前 `best.pt`。
8. 完成全部 epochs，輸出 summary、時間和峰值顯存；每個模型依最高 Val accuracy 選出最佳 trial，再使用對應 checkpoint 評估 heldout。

```mermaid
flowchart TD
    A[固定 seed 與 split_v1] --> B[選擇架構和一組超參數]
    B --> C[隨機初始化]
    C --> D[Train epoch：forward / loss / backward / update]
    D --> E[Validation：loss / accuracy / macro-F1]
    E --> F{Val accuracy 改善?}
    F -->|是| G[更新 best.pt]
    F -->|否| H[保留先前最佳]
    G --> I{完成 20 epochs?}
    H --> I
    I -->|否| D
    I -->|是| J[比較各 Trial 的最佳 accuracy]
    J --> K[鎖定最佳 checkpoint]
    K --> L[Heldout 正式評估]
    L --> M[Error analysis 與 Kaggle test 推論]
```

### 5.3 Loss function

使用多類別 Cross Entropy Loss。模型輸出為 logits `z`，內部轉換為 softmax 機率 `p_c = exp(z_c) / Σ exp(z_j)` 並計算交叉熵。模型 forward 中不額外放 Softmax，推論時才明確轉換為機率。

Label smoothing 使用 PyTorch 的均勻分布混合規則 `q_c = (1 − ε) × 1[c=y] + ε / K`，`K=38`，loss 為 `−Σ q_c log(p_c)`。正式搜尋的 `ε` 為 0 或 0.1。當 `ε=0.1`，真實類別目標為約 0.90263，其餘每類約 0.00263。Validation 和 heldout 皆使用硬標籤計算評估指標，validation loss 無 smoothing，因此 ε=0.1 的 train loss 與無 smoothing 的 val loss 含不同目標分布，讀取曲線時須考慮此差異。

### 5.4 指標定義與 checkpoint 原則

- Accuracy = 正確預測張數 / 全部影像數。
- 每類 Precision = TP / (TP+FP)，Recall = TP / (TP+FN)。
- 每類 F1 = `2 × TP / (真實屬於此類的樣本數 + 預測為此類的樣本數)`，分母為零時該類設為 0。
- Macro-F1 = 38 個類別 F1 的算術平均，每個類別權重相同。
- Confusion matrix 為 38×38，row 是真實標籤，column 是預測標籤；正規化圖以各真實類別樣本數為分母。

超參數與 checkpoint 的唯一選擇指標為 Val accuracy，最高 accuracy 相同時保留最早達成的 epoch 或在候選順序較早的 trial。Macro-F1 始終呈現 accuracy 選定的同一個 epoch。正式搜尋並未使用 early stopping，仍完成每組 20 epochs，即使最佳 checkpoint 早於第 20 輪。Heldout 在模型設定與超參數選定後才執行。

## 6. 初期模型與架構搜尋

### 6.1 MLP 基準架構搜尋（10 epochs）

4 組隱藏層設定使用相同條件：ReLU、AdamW、learning rate 1e-4、batch size 32、weight decay 0.01、無 label smoothing、固定 LR、10 epochs。

| 隱藏層 | 最佳 epoch | Val accuracy | 同 epoch Val macro-F1 |
| --- | ---: | ---: | ---: |
| [64] | 10 | 64.91% | 0.5433 |
| [128] | 9 | 67.61% | 0.5799 |
| [64,32] | 10 | 67.43% | 0.5760 |
| **[128,64]** | **9** | **73.92%** | **0.6647** |

選定 `[128,64]` ReLU，後續延長至 20 epochs，繼續由新的獨立隨機初始化開始訓練。初期結果來自 `e1-mlp-s42-20261202T114838375489Z`。

### 6.2 M1 第一輪 CNN 架構搜尋（7 種）

共同條件為 10 epochs、batch size 32、AdamW、weight decay 0.01、seed 42、固定 LR 3e-4、label smoothing 0.0。架構 A 為四層卷積基準，通道 [32,64,128,256]，前三層後 MaxPool。所有架構皆使用 global average pooling 與 Linear 分類頭。

| 架構 | 變更 | 最佳 epoch | Val accuracy | Val macro-F1 |
| --- | --- | ---: | ---: | ---: |
| A | 四層基準 [32,64,128,256] | 10 | 96.21% | 0.9470 |
| B | 三層 [32,64,128] | 8 | 91.81% | 0.8913 |
| **C** | 五層 [32,64,128,256,256] | **9** | **96.90%** | **0.9566** |
| D | 首層卷積改為 5×5 | 10 | 95.66% | 0.9376 |
| E | 局部 pooling 改用 AvgPool | 10 | 95.66% | 0.9303 |
| F | 取消第一個 MaxPool | 10 | 94.54% | 0.9167 |
| G | 通道減半 [16,32,64,128] | 10 | 93.31% | 0.9049 |

在這組固定設定中，C（5 層）比 A（4 層）高 0.69 個百分點；移除第四層或縮減通道後表現下降。C 與 A 晉級第二輪。

### 6.3 M1 第二輪學習率與 Label Smoothing

針對 C/A 分別比較 learning rate（1e-4、3e-4）與 label smoothing（0、0.1）。兩組基準結果沿用第一輪，因此兩輪合計實際訓練 13 次（7+6），每組皆 10 epochs。

| 架構 | LR | Label smoothing | 最佳 epoch | Val accuracy | Val macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 1e-4 | 0 | 9 | 96.66% | 0.9513 |
| C | 1e-4 | 0.1 | 9 | 97.16% | 0.9572 |
| C | 3e-4 | 0 | 9 | 96.90% | 0.9566 |
| **C** | **3e-4** | **0.1** | **10** | **98.14%** | **0.9731** |
| A | 1e-4 | 0 | 9 | 95.15% | 0.9291 |
| A | 1e-4 | 0.1 | 9 | 95.23% | 0.9300 |
| A | 3e-4 | 0 | 10 | 96.21% | 0.9470 |
| A | 3e-4 | 0.1 | 10 | 96.92% | 0.9526 |

最終 C 搭配 3e-4 和 label smoothing 0.1，表現較 C 的無 smoothing 基準提升 1.24 個百分點。這是特定架構、學習率與單一 seed 下的有控制設定比較。後續所有 M1 正式 Random Search 固定沿用 C。

### 6.4 早期 M2 VGG-16（10 epochs）

標準 VGG-16、隨機初始化、AdamW、batch size 8、固定 LR 1e-4、weight decay 0.01、label smoothing 0.0。10 epochs 約 49.1 分鐘，val accuracy 由 epoch 1 的 67.12% 提升至 epoch 10 的 **96.04%**，macro-F1 為 0.9477。完整逐輪結果在 [m2_results.md](m2_results.md)。

## 7. 20 epochs 固定設定與正式 Random Search

### 7.1 先前固定超參數的 20 epochs 實驗

以相同 seed 與固定 LR、AdamW、weight decay 0.01 各自重新訓練，不接續早期 checkpoint。四種模型均完成 20 epochs。

| 模型 | Batch size | LR | Smoothing | 最佳 epoch | Val accuracy | Val macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 C | 32 | 3e-4 | 0.1 | 17 | 98.99% | 0.9845 |
| M2 | 8 | 1e-4 | 0 | 18 | 97.53% | 0.9675 |
| M3 | 32 | 1e-4 | 0 | 20 | 97.93% | 0.9716 |
| MLP [128,64] | 32 | 1e-4 | 0 | 20 | 77.55% | 0.7064 |

相較早期 10 epochs 的最佳結果，重新訓練 20 epochs 後 M1、M2 和 MLP 的 Val accuracy 分別提高約 0.84、1.49 和 3.63 個百分點（依未四捨五入紀錄計算）。M3 從 20 epochs 階段加入。

![四模型 20 epochs 固定設定的 learning curves](../../runs/e1-learning-curves-20-epochs.png)

### 7.2 Random Search 的超參數空間

同一組候選表適用 M1、M2、M3，避免各架構使用不同搜尋機會。原搜尋規劃為 324 種可能組合，固定 seed 42 從中抽 10 組候選並保留在 [random_search.py](random_search.py) 和 run 的 `plan.json`。Optimizer 的具體 learning rate 配置以可重現的凍結候選表為準。

| 超參數 | 搜尋因子 / 本次已執行的取值 |
| --- | --- |
| Batch size | 8、16、32 |
| Optimizer | Adam、AdamW、SGD（momentum=0.9） |
| Learning rate | 已抽中的取值為 1e-4、3e-4（Adam/AdamW），1e-2（SGD） |
| LR scheduler | Fixed LR、Cyclical LR、Exponential Decay |
| Label smoothing | 0.0、0.1 |
| Weight decay | 0、1e-3、1e-2 |
| Epochs | 固定 20 |
| Architecture | 每模型固定 M1 C / 標準 VGG-16 / 標準 ResNet-34 |

凍結的正式 10 組清單與完整 30 組結果列於附錄 B。這是依候選組合進行 Random Search，不足以從單一對比獨立估計 optimizer、scheduler 與其他超參數的因果效果。

### 7.3 Learning rate scheduler 實作

| Scheduler | 具體規則 | 更新頻率 |
| --- | --- | --- |
| Fixed LR | 維持設定 learning rate | 無 |
| Cyclical LR | Triangular；base_lr = LR/3，max_lr = LR×10/3；上升 2 epochs、下降 2 epochs；cycle_momentum=False | 每 batch |
| Exponential Decay | `lr_t = lr_0 × 0.95^t`，gamma=0.95 | 每 epoch 完成後 |

以最佳 M1/M3 trial-08 的 nominal LR 3e-4 為例，每個週期從 1e-4 上升至 1e-3，再降低回 1e-4，4 epochs 完成一個週期。batch size 32 時每輪 950 batches，因此 `step_size_up=1900`、`step_size_down=1900`。

M2 最佳 trial-07 起始 LR 1e-4，逐 epoch 乘 0.95。Optimizer 的 weight decay 係數為 1e-3，AdamW 採用其 decoupled weight decay 實作；Adam/SGD 則使用 PyTorch 預設的 weight decay 行為。SGD momentum 固定 0.9，Adam/AdamW 其餘 optimizer 設定使用預設值。

### 7.4 正式搜尋最佳超參數與 Validation 結果

| 模型 | 最佳 Trial | Batch size | Optimizer | Nominal LR | Scheduler | Smoothing | Weight decay | Best epoch | Val accuracy | Val macro-F1 |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| M1 C | 08 | 32 | AdamW | 3e-4 | Cyclical LR | 0.1 | 0 | 16 | 99.43% | 0.9898 |
| M2 VGG-16 | 07 | 8 | AdamW | 1e-4 | Exponential Decay | 0.1 | 1e-3 | 17 | 99.19% | 0.9892 |
| **M3 ResNet-34** | **08** | **32** | **AdamW** | **3e-4** | **Cyclical LR** | **0.1** | **0** | **20** | **99.49%** | **0.9927** |

三個最佳模型皆選到 AdamW 與 label smoothing 0.1。M1/M3 同樣偏好 trial-08，M2 在 trial-08 只有 96.33% Val accuracy，最高結果出現在小 batch 的指數衰減 trial-07（99.19%）。這表示不同架構的最佳訓練設定可能不同，並顯示共用候選表的重要性。

### 7.5 跨十組設定的結果分布

對每個架構的十個 trial，統計其最佳 epoch 的 Val accuracy。

| 模型 | 最低 | 平均 | 中位數 | 最高 | 十次總訓練/驗證時間 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 91.32% | 98.00% | 99.08% | 99.43% | 3.46 小時 |
| M2 | 83.65% | 94.35% | 96.96% | 99.19% | 14.45 小時 |
| M3 | 95.03% | 98.50% | 99.13% | 99.49% | 6.20 小時 |
| 合計 | — | — | — | — | **24.11 小時** |

在本次 10 組候選內，M3 的最差結果與平均值均為三者最高；M2 的區間較寬（83.65%–99.19%）。trial-10 的 SGD 組合在三個模型分數都偏低。trial-03、04 的 Adam、指數衰減、weight decay 0.01 設定對 M2 也表現相對較弱。這些是多個超參數共同變動的觀察，後續如需確認某一因子應設計單因素消融或增加種子重複。

### 7.6 Learning curves

![正式 Random Search 各 CNN 最佳 trial 的 learning curves](best_learning_curves.png)

圖包含 train loss、validation loss、validation accuracy、validation macro-F1 四項。圓點標示各模型依 validation accuracy 選取的 epoch。各 trial 也記錄 learning rate 的逐 epoch 起訖值與 batch 內最小／最大值。

下表列出三個最佳 trial 的關鍵輪次。每格皆為同一 epoch 的實際紀錄，Val accuracy 與 Val macro-F1 同時列出，方便直接轉為折線圖或簡報數據。

| Epoch | M1 Val accuracy / macro-F1 | M2 Val accuracy / macro-F1 | M3 Val accuracy / macro-F1 |
| ---: | --- | --- | --- |
| 1 | 73.15% / 0.6317 | 70.86% / 0.5780 | 54.87% / 0.4699 |
| 5 | 96.27% / 0.9365 | 94.07% / 0.8991 | 92.72% / 0.8670 |
| 10 | 96.60% / 0.9514 | 98.21% / 0.9756 | 96.46% / 0.9507 |
| 15 | 98.88% / 0.9849 | 98.90% / 0.9843 | 97.98% / 0.9737 |
| 20 | 99.39% / 0.9899 | 98.90% / 0.9839 | **99.49% / 0.9927** |

| 模型 | Best epoch | Train loss | Val loss | Val accuracy | Val macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 16 | 0.7534 | 0.1260 | 99.43% | 0.9898 |
| M2 | 17 | 0.7073 | 0.1387 | 99.19% | 0.9892 |
| M3 | 20 | 0.7002 | 0.1155 | 99.49% | 0.9927 |

M1 在第 5 輪已達 96.27%，M3 前期較慢，後段提升並在第 20 輪達最高 accuracy。M1 和 M2 的最高 Val accuracy 分別出現在第 16、17 輪，說明保存中途最佳 checkpoint 有實際價值。三種模型的曲線皆受 scheduler 影響，本實驗固定訓練預算 20 epochs，特別是 M3 仍有可能從更長訓練受益，需要額外實驗驗證。

### 7.7 計算成本與資源需求

| 模型 | 參數量 | 最佳 Trial 完整 20 epochs 時間 | 每 epoch 平均時間 | 峰值 PyTorch allocated |
| --- | ---: | ---: | ---: | ---: |
| M1 C | 988,998 | 21.5 分鐘 | 64.4 秒 | 327 MiB |
| M2 VGG-16 | 134,416,230 | 97.4 分鐘 | 292.3 秒 | 2,658 MiB |
| M3 ResNet-34 | 21,304,166 | 34.1 分鐘 | 102.4 秒 | 1,291 MiB |

![三個最佳 CNN trial 的參數、時間與峰值顯存](report_figures/cnn_resource_comparison.png)

時間包含每輪 train/validation、逐輪紀錄及 checkpoint 保存，不含整個系統所有前置工作。顯存量使用 `torch.cuda.max_memory_allocated`，只代表 PyTorch 峰值 allocated tensor memory，通常低於 NVIDIA 工具顯示的整張 GPU 使用量。附錄 B 有全部 30 個 trial 的資源資訊。MLP 的早期訓練腳本沒有記錄同樣的計時／峰值顯存欄位，資源表保留實際可取得的三個 CNN 紀錄。

相較 M2，M1 只有約 1/136 的參數，所需完整訓練時間約為 22%，峰值 PyTorch allocated 約為 12%。相較 M3，M1 約為其 1/21.5 的參數與 63% 的時間，heldout 結果仍相近。這些資源值含各模型最佳設定的 batch size 差異，代表實際最佳 trial 的成本，無法解讀為純粹架構速度比較。

## 8. Heldout 最終評估

### 8.1 評估協議

正式 heldout 在三個 CNN 的 30 組 Random Search 全部完成、三個最佳 checkpoint 選定後執行，MLP 用先前 20 epochs 的 `[128,64]` 最佳 checkpoint。四個模型使用同一份 6,508 張資料，前處理固定，batch size 32，無 TTA。每個模型以 `model.eval()`、`torch.inference_mode()` 進行推論，產出完整逐張預測和 38×38 confusion matrix。

### 8.2 正式個別模型結果

| 模型 | 最佳 epoch | Val accuracy | Val macro-F1 | Heldout accuracy | Heldout macro-F1 | 正確 / 6,508 | 錯誤 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP baseline | 20 | 77.55% | 0.7064 | 78.06% | 0.7093 | 5,080 | 1,428 |
| **M1 Custom CNN** | **16** | 99.43% | 0.9898 | **99.54%** | **0.9938** | **6,478** | **30** |
| M2 VGG-16 | 17 | 99.19% | 0.9892 | 99.17% | 0.9880 | 6,454 | 54 |
| M3 ResNet-34 | 20 | **99.49%** | **0.9927** | 99.51% | 0.9934 | 6,476 | 32 |

M1 的 heldout accuracy 與 macro-F1 均為單模型最高。相較 MLP，M1 的 heldout accuracy 增加約 21.48 個百分點，macro-F1 由 0.7093 提升至 0.9938。M3 的最高 validation accuracy 為 99.49%，並在 heldout 中與 M1 只差兩個正確樣本（0.031 個百分點）。如此小的差異不宜直接推論架構在其他資料或 seed 下仍有穩定優劣。M1 的成本優勢則可由上述實測參數、時間及顯存量具體呈現。

### 8.3 Confusion matrix

以下四張矩陣均依真實類別正規化，對角線是正確分類，非對角線為混淆。矩陣圖片格內註記為原始影像張數。

| 模型 | Confusion matrix |
| --- | --- |
| M1 | [M1.png](heldout_confusion_matrices/M1.png) |
| M2 | [M2.png](heldout_confusion_matrices/M2.png) |
| M3 | [M3.png](heldout_confusion_matrices/M3.png) |
| MLP | [MLP.png](heldout_confusion_matrices/MLP.png) |

![M1 Confusion Matrix](heldout_confusion_matrices/M1.png)

![MLP Confusion Matrix](heldout_confusion_matrices/MLP.png)

由 M1 與 MLP 的矩陣可觀察到 M1 高度集中在對角線，MLP 在多個番茄、葡萄及玉米類別間出現跨類混淆。完整各類別 precision、recall、F1 與原始矩陣均由正式 run 保存。

## 9. Error Analysis

### 9.1 最常誤判的真實類別

以下依錯誤張數排序，括號內為該類誤判數 / heldout 支持度及誤判率。

| 模型 | Top 1 | Top 2 | Top 3 |
| --- | --- | --- | --- |
| M1 | Tomato Early Blight (6/120, 5.00%) | Corn Northern Leaf Blight (5/118, 4.24%) | Corn Gray Leaf Spot (4/61, 6.56%) |
| M2 | Tomato Early Blight (10/120, 8.33%) | Corn Northern Leaf Blight (7/118, 5.93%) | Tomato Target Spot (5/168, 2.98%) |
| M3 | Corn Gray Leaf Spot (8/61, 13.11%) | Tomato Bacterial Spot (5/255, 1.96%) | Tomato Early Blight (3/120, 2.50%) |
| MLP | Tomato Early Blight (91/120, 75.83%) | Tomato Late Blight (85/229, 37.12%) | Tomato Septoria Leaf Spot (83/212, 39.15%) |

若使用類別內錯誤率排行，M1 是 Corn Gray Leaf Spot（6.56%），M2 為 Tomato Early Blight（8.33%），M3 為 Corn Gray Leaf Spot（13.11%），MLP 為 Apple Cedar Apple Rust（81.82%）。這補足類別支持度差異對錯誤總數排序的影響。

### 9.2 主要混淆方向

| 模型 | 真實標籤 → 錯誤預測（次數） |
| --- | --- |
| M1 | Corn Gray Leaf Spot → Corn Northern Leaf Blight（4）；反向（4）；Tomato Early Blight → Tomato Late Blight（3） |
| M2 | Corn Northern Leaf Blight → Corn Gray Leaf Spot（6）；Tomato Early Blight → Tomato Late Blight（5）；Corn Gray Leaf Spot → Corn Northern Leaf Blight（3）；Tomato Early Blight → Potato Late Blight（3） |
| M3 | Corn Gray Leaf Spot → Corn Northern Leaf Blight（8）；Tomato Early Blight → Tomato Late Blight（3）；Tomato Bacterial Spot → Tomato Yellow Leaf Curl Virus（3） |
| MLP | Grape Black Rot → Grape Esca（32）；Tomato Bacterial Spot → Tomato Yellow Leaf Curl Virus（27）；Corn Gray Leaf Spot → Corn Northern Leaf Blight（26） |

特別明顯的兩組是玉米 Gray Leaf Spot 與 Northern Leaf Blight，以及番茄 Early Blight 與 Late Blight。M3 在 Gray Leaf Spot 的 8 張誤判全部被分為 Northern Leaf Blight。相似病斑外觀是後續影像檢視中值得考察的因素。

### 9.3 多模型共同誤判

| 條件 | 張數 |
| --- | ---: |
| 至少兩個模型判錯 | 69 |
| 三個 CNN 同時判錯 | 7 |
| 四個模型同時判錯 | 6 |
| 四個模型都判對 | 5,058 |

| 共同錯誤交集 | M1 | M2 | M3 | MLP |
| --- | ---: | ---: | ---: | ---: |
| M1 | 30 | 13 | 13 | 25 |
| M2 | 13 | 54 | 9 | 38 |
| M3 | 13 | 9 | 32 | 27 |
| MLP | 25 | 38 | 27 | 1,428 |

三個 CNN 同時錯的 7 張中，三者皆做出相同的錯誤類別預測；其中 6 張也被 MLP 判錯，5 張為四模型完全一致的錯誤類別。共同錯誤揭示單純增加模型可能無法消除的難例，其他錯誤的交集較小，則為 ensemble 提供一定的互補空間。

## 10. 視覺化解釋：Grad-CAM 與 Occlusion Sensitivity

### 10.1 分析設定

使用正式評估相同 checkpoint，在相同影像（224×224）上分析 7 張 CNN 共同誤判案例，另加入 1 張 Corn Gray Leaf Spot 的四模型共同正確案例作對照。對照影像選擇不同 group、四模型預測置信度總和的中位附近樣本。

| 模型 | Explainability method | 實際 target layer / 參數 |
| --- | --- | --- |
| M1 Custom CNN | Grad-CAM | `features[-1]`，最後卷積區塊 ReLU（14×14 spatial map） |
| M2 VGG-16 | Grad-CAM | `features[-2]`，最後一個 MaxPool 前 ReLU（14×14） |
| M3 ResNet-34 | Grad-CAM | `layer4[-1]`，最後 residual block（7×7） |
| MLP | Occlusion Sensitivity | 32×32 patch、stride 16、遮罩填寫 normalized zero（ImageNet mean） |

**Grad-CAM** 以目標類別 logit 對空間 feature maps 的梯度加權，取得 `α_k^c = mean_ij(∂z_c / ∂A^k_ij)`，熱圖為 `ReLU(Σ_k α_k^c A^k)`，經 bilinear interpolation 放大至 224×224。Grad-CAM 選用 CNN 最終空間特徵，以類別特定的正向貢獻觀察定位。[Grad-CAM 原始研究](https://arxiv.org/abs/1610.02391)

**Occlusion Sensitivity** 逐步移動 32×32 遮罩，將區域填為 ImageNet mean，比較遮蔽前後目標 logit 的差值 `Δz_c = z_c(x) − z_c(x_occluded)`，重疊區域以平均結果彙整。正值表示遮住該區域使原目標分數下降。圖只顯示正向反應，原始 signed maps 保存在 NPZ。[Zeiler & Fergus, 遮蔽視覺化研究](https://arxiv.org/abs/1311.2901)

每個熱圖獨立正規化至 [0,1]，疊在同一張輸入。共同錯誤案例的上排以三 CNN 一致的錯誤類別為 target，下排是實際真實類別。標題包含各模型 top-1 預測、信心及當排 target 機率。個別模型熱圖適合比較位置與範圍，顏色強度會受各自正規化、feature map 解析度與方法差異影響。案例 05 的 MLP 出現不同錯誤預測，因此另有其自身 top-1 的解釋圖。

### 10.2 代表案例與觀察

| 案例 | 真實類別 | CNN 共同預測 | MLP 預測 | 主要視覺觀察 |
| --- | --- | --- | --- | --- |
| [01](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/case-01.png) | Corn Gray Leaf Spot | Northern Leaf Blight | 同 CNN | M1/M2 關注狹長斑紋，M3 偏右側；MLP 上下緣有反應。 |
| [02](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/case-02.png) | Corn Gray Leaf Spot | Northern Leaf Blight | 同 CNN | CNN 熱圖涵蓋長條病斑附近，MLP 包含圖像下緣。 |
| [03](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/case-03.png) | Corn Gray Leaf Spot | Northern Leaf Blight | 同 CNN | M1 涵蓋葉緣及背景，M2/M3 反應偏葉片下部，MLP 偏上緣。 |
| [04](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/case-04.png) | Grape Esca | Grape Black Rot | **Grape Esca** | CNN 對上方孤立斑點有反應，VGG-16 的真實類別熱圖另涵蓋下方成群病斑。 |
| [05](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/case-05.png) | Tomato Early Blight | Tomato Late Blight | Orange Citrus Greening | CNN 真實及誤判類別的熱圖於左側受損區重疊。 |
| [06](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/case-06.png) | Tomato Early Blight | Tomato Late Blight | 同 CNN | 大面積褐化，CNN 對受損組織、MLP 對邊角背景有反應。 |
| [07](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/case-07.png) | Tomato Yellow Leaf Curl Virus | Tomato Spider Mites | 同 CNN | CNN 反應含上方皺褶與紋理，MLP 涵蓋外側灰色背景。 |
| [08](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/case-08.png) | Corn Gray Leaf Spot | **正確** | **正確** | CNN 強調葉片病斑/葉脈，MLP 仍在部分背景及邊界有明顯反應。 |

![案例 01，同一玉米影像的共同誤判](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/case-01.png)

![案例 06，番茄早疫病被共同判為晚疫病](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/case-06.png)

![案例 08，四模型共同正確的玉米影像](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/case-08.png)

### 10.3 視覺解釋的研究意義

在這些案例可觀察到 CNN 對葉片受損區、病斑紋路及周圍組織的反應。MLP 的部分高敏感區域落於影像背景或邊界，與缺乏卷積權重共享的架構設計相符，可能提供其弱點的線索。共同錯誤案例中的類別外觀相近，真實與錯誤類別熱圖有時高度重疊，可作為下一步設計細粒度病害辨識方法的參考。

這是 8 張影像的定性分析，未取得 all-image 的病斑像素標註；Grad-CAM 與 Occlusion Sensitivity 的空間解析度也不同。因此無法從這些結果定量證明背景依賴程度或誤判的因果機制。正式分析腳本確認四個 checkpoint 的 SHA-256 與 heldout 評估一致，八例×四模型共 32 次 top-1 重現全部一致。

## 11. Soft Voting Ensemble 與 Kaggle 推論

### 11.1 機率式整合方法

令三個 CNN 對同一張影像的 38 類 softmax 機率分別為 `p_M1`、`p_M2`、`p_M3`，採用等權重 Soft Voting：

`p_ensemble(c|x) = (p_M1(c|x) + p_M2(c|x) + p_M3(c|x)) / 3`

最後以 `argmax_c p_ensemble(c|x)` 選擇預測類別。模型各使用先前依 validation accuracy 選出的最佳權重，沒有調整 ensemble 權重或使用 heldout 尋找最佳組合。

### 11.2 Heldout 補充分析（報告整理時重新合併既有機率）

為完整比較 ensemble 與單模型，此次報告使用正式 heldout 的模型 `predictions.csv`（已保存所有 38 類 softmax 機率與真實標籤），按相同影像路徑及類別順序計算等權重平均。此為事後描述性結果，原始四個模型的正式評估表保持獨立。

| 模型 | Heldout accuracy | Macro-F1 | 正確 | 誤判 |
| --- | ---: | ---: | ---: | ---: |
| MLP | 78.06% | 0.7093 | 5,080 | 1,428 |
| M1 | 99.54% | 0.9938 | 6,478 | 30 |
| M2 | 99.17% | 0.9880 | 6,454 | 54 |
| M3 | 99.51% | 0.9934 | 6,476 | 32 |
| **M1+M2+M3 Soft Voting** | **99.74%** | **0.9963** | **6,491** | **17** |

![正式個別模型與事後 Soft Voting 的 heldout 表現](report_figures/heldout_comparison.png)

相較 heldout 最佳單模型 M1，Soft Voting 淨減少 13 張錯誤（30 → 17），accuracy 增加約 0.20 個百分點，錯誤數相對減少 43.3%。Ensemble 需要對相同影像執行三次 CNN forward，推論成本較單獨模型高，適合追求最高預測表現時使用。

### 11.3 Kaggle 的 test 推論與提交檔

Kaggle test 共 10,876 張影像，採用同一組固定前處理。根據 `sample_submission.csv` 中的 Image_ID 建立確定性 Dataset，以影像檔名 stem 一對一對應；完整驗證無遺漏或重複，且輸出列順序和範本完全一致。推論以 RTX 3080 進行，使用的三個 checkpoint SHA-256 與正式 heldout 完全一致。每份 CSV 有 `Image_ID,Label` 兩欄及 10,876 筆資料，Label 為 0–37 整數。

Kaggle Soft Voting 與單模型的預測差異張數為 M1 31、M2 84、M3 25，並保存每張影像、每模型及 ensemble 的機率於 `soft_voting_probabilities.npz`。這些差異只表示模型預測不同，test 無公開真實標籤，因此無法自行計算其 accuracy。

| 檔案 | 原始提交 | 重映射候選檔 |
| --- | --- | --- |
| M1 | [submission_M1.csv](../../runs/e1-kaggle-20261219T123315933762Z/submission_M1.csv) | [candidate M1](../../runs/e1-kaggle-20261219T123315933762Z/case_sensitive_mapping/submission_M1.csv) |
| M2 | [submission_M2.csv](../../runs/e1-kaggle-20261219T123315933762Z/submission_M2.csv) | [candidate M2](../../runs/e1-kaggle-20261219T123315933762Z/case_sensitive_mapping/submission_M2.csv) |
| M3 | [submission_M3.csv](../../runs/e1-kaggle-20261219T123315933762Z/submission_M3.csv) | [candidate M3](../../runs/e1-kaggle-20261219T123315933762Z/case_sensitive_mapping/submission_M3.csv) |
| Ensemble | [submission_ensemble_soft_voting.csv](../../runs/e1-kaggle-20261219T123315933762Z/submission_ensemble_soft_voting.csv) | [candidate ensemble](../../runs/e1-kaggle-20261219T123315933762Z/case_sensitive_mapping/submission_ensemble_soft_voting.csv) |

### 11.4 Kaggle 0.58 的分數與類別映射問題

原始提交在 Kaggle 的回報得分約 0.58，與內部 heldout 的約 99% 明顯不同。內部的模型輸出、manifest 與真實標籤皆採相同的本機類別索引，因此內部 accuracy 和 macro-F1 的計算仍一致。Kaggle 提交的數字 Label 則需要遵守競賽官方映射。

實際稽核發現本機 `class_to_idx.json` 的類別順序等於 `sorted(names, key=str.casefold)`，而 torchvision ImageFolder 使用 `sorted(names)` 區分大小寫。[Torchvision 官方原始碼](https://docs.pytorch.org/vision/stable/_modules/torchvision/datasets/folder.html) 兩種順序造成 17/38 個類別的數字編號不同，部分對照如下。

| 類別 | 訓練使用的本機索引 | ImageFolder 排序候選索引 |
| --- | ---: | ---: |
| Cherry healthy | 5 | 6 |
| Cherry Powdery Mildew | 6 | 5 |
| Corn healthy | 9 | 10 |
| Corn Northern Leaf Blight | 10 | 9 |
| Tomato healthy | 30 | 37 |
| Tomato Yellow Leaf Curl Virus | 37 | 35 |

依實際四份 test CSV 計算，兩種 label 編碼維持同一數字的比例為 M1 57.77%、M2 57.73%、M3 57.72%、ensemble 57.78%（6,284/10,876）；ensemble 中 4,592 筆會改變數字 Label。這與回報 0.58 接近，提供強烈的 label mapping 問題線索。此比例是映射前後的數值 Label 一致率，競賽的真實 accuracy 仍由 Kaggle 決定。

已保留原始提交，依同一類別名稱轉換出四份使用 ImageFolder 排序的候選提交，沒有重新訓練、改變模型辨識結果或以 test 資料挑選模型。完整映射見 [label_mapping.csv](../../runs/e1-kaggle-20261219T123315933762Z/case_sensitive_mapping/label_mapping.csv)。2026 年 12 月 22 日提供的 Kaggle 截圖已顯示以下 E1 提交分數。

| 模型 | Public Score | Private Score |
| --- | ---: | ---: |
| M1 Custom CNN | 0.9961 | 0.9961 |
| M2 VGG-16 | 0.9904 | 0.9924 |
| M3 ResNet-34 | 0.9957 | 0.9963 |
| M1+M2+M3 Soft Voting | 待提供 | 待提供 |

高分支持類別映射差異為首次低分的原因。競賽官方類別對照表尚未獨立取得。包含 M4、M5、M6 的完整外部評分與截圖見 [Kaggle 提交結果](../kaggle_results.md)。

## 12. 討論與研究結論

### 12.1 卷積特徵與 MLP baseline

MLP 的 19.28M 參數取得 78.06% heldout accuracy，而 M1 只使用 0.99M 便取得 99.54%。結果支持此植物葉片分類資料中的局部空間特徵與權重共享是有效的影像分類設計。由於模型架構、優化策略、搜尋範圍不同，這是完整模型方案之間的比較，無法單獨估計卷積本身帶來的 accuracy 增幅。

### 12.2 深度、參數與最終效能

本資料上 M1 和 M3 達到非常接近的 accuracy 與 macro-F1。M1 更少的參數與較低資源需求，使其成為 E1 中最容易部署且整體表現優秀的單一候選模型。M3 在多組搜尋設定下較穩定，最佳 validation 指標也居首。M2 達高準確率但訓練較耗時，顯示模型參數量與實際 accuracy 的關係受到任務特性、架構設計與訓練設定共同影響。

### 12.3 超參數選擇的觀察

早期 M1 架構搜尋支持 C 的五層設計，後續延長 epochs 與共同 Random Search 進一步提升結果。AdamW + label smoothing 0.1 出現在三個最佳 CNN trial；M1、M3 較佳候選為 Cyclical LR，M2 則在 Exponential Decay 加小 batch 下得到最佳結果。這些結果可作後續訓練設定的起點，但不應據此宣稱某種 optimizer 或 scheduler 對所有 CNN 必然最好。

### 12.4 錯誤模式與 ensemble

即使三個 CNN heldout accuracy 均超過 99%，不同病害的細節外觀仍可能造成難以區分的共同錯誤。Error Analysis 發現共 7 張 CNN 共同錯誤、69 張至少兩模型錯誤的案例。Soft Voting 減少部分互補錯誤，在事後同一 heldout 機率合併得到 99.74%，但增加推論成本。Kaggle 最新提交已取得 M1、M2、M3 的外部分數，ensemble 分數待提供。

## 13. 研究限制與可延伸工作

1. **資料代表性與資料洩漏檢查範圍**　目前使用相同來源的資料切分，已控制可辨認重複影像群組；未知近似影像、拍攝背景或資料來源的相關性仍可能使內部結果偏樂觀。真實農田場景的泛化能力尚未測試。
2. **單一切分、單一 seed**　無交叉驗證或多 seed 重複，未提供分數的跨 seed 信賴區間。M1/M3 僅兩張正確影像差距，不宜過度排名。
3. **有限 Random Search 空間**　只有 10 組共同設定，未做完全格點或各超參數的系統性單因素消融，也未對所有模型搜尋自訂架構、初始化方法或更長 epoch。
4. **訓練時間預算與模型成本**　相同 epochs、不同 batch size 代表 optimizer 更新次數不同，最佳設定的資源成本包含 batch size 與 scheduler 設定的影響。
5. **解釋性方法**　Grad-CAM 和 Occlusion Sensitivity 是定性歸因，圖中的亮度不直接可比較，案例只涵蓋選定的少數影像，且缺乏病斑分割標註。
6. **事後 ensemble 分析**　等權重設定未依 heldout 最佳化，然而其補充 heldout 數據是在正式分析後整理，適合描述性比較。如需宣稱獨立的 ensemble 泛化表現，應再取新的有標籤測試資料。
7. **Kaggle label mapping**　最新 M1、M2、M3 提交分數支持修正後的類別映射，競賽官方對照表尚未獨立取得。內部 heldout 與 Kaggle test 分數須分別記錄，ensemble 的競賽分數待提供。

可延伸研究包括在固定架構下控制 label smoothing 或 scheduler 的單因素實驗、加入多 seed 評估、以分組式 cross-validation 或外部資料檢驗泛化能力、病斑遮罩定位與背景消融，以及基於 validation 預測評估 Weighted Soft Voting。這些均是後續方向，本報告的正式數據未包含此類新訓練。

## 14. 可重現性與主要檔案

### 14.1 環境重建

```powershell
conda create --prefix ./.venv --override-channels -c conda-forge python=3.12 pip -y
conda run --prefix ./.venv python -m pip install -r requirement.txt
```

在專案根目錄執行，原始 train、test、sample_submission.csv 必須依 [README.md](../../README.md) 放置。正式訓練程式、前處理和結果檔均可由程式庫追溯；本機 runs 及權重需獨立保存。以下指令用於重現，正式訓練需重新花費相應時間。

```powershell
# MLP 初期四組架構搜尋
python -m experiments.e1.train_mlp --device cuda --epochs 10 --num-workers 4
# M1 初期兩輪架構／學習率／smoothing 搜尋
python -m experiments.e1.search_cnn --device cuda --num-workers 4
# 三個 CNN 共同 10 組超參數的正式搜尋
python -m experiments.e1.random_search --device cuda --num-workers 4
# 正式 heldout 評估（預設現有 Random Search / MLP run 路徑）
python -m experiments.e1.evaluate_heldout --device cuda
# 已有正式 heldout 預測的 error analysis
python -m experiments.e1.error_analysis --device cuda
# Kaggle test 個別模型推論
python -m experiments.e1.predict_test --device cuda
# 對現有三模型 Kaggle run 產生 Soft Voting（以下為本次 run）
python -m experiments.e1.predict_test --device cuda --ensemble-from-run runs/e1-kaggle-20261219T123315933762Z
```

### 14.2 正式 run ID

| 階段 | Run ID |
| --- | --- |
| MLP 10 epochs 架構搜尋 | `e1-mlp-s42-20261202T114838375489Z` |
| M1 10 epochs 兩輪搜尋 | `e1-m1-search-s42-20261205T085528616441Z` |
| M2 10 epochs | `e1-m2-s42-20261205T110501465785Z` |
| M1 20 epochs 固定設定 | `e1-m1-s42-20261217T064652448224Z` |
| M2 20 epochs 固定設定 | `e1-m2-s42-20261217T071645214085Z` |
| M3 20 epochs 固定設定 | `e1-m3-s42-20261217T061407784308Z` |
| MLP 20 epochs | `e1-mlp-s42-20261217T070155168696Z` |
| 三個 CNN Random Search | `e1-random-search-s42-20261218T092751070131Z` |
| 正式 Heldout | `e1-heldout-20261219T114229303093Z` |
| Kaggle test 推論 / Ensemble | `e1-kaggle-20261219T123315933762Z` |

### 14.3 最佳模型權重與輸出

| 模型 | `best.pt` 相對於 `runs/` 的路徑 |
| --- | --- |
| M1 | `e1-random-search-s42-20261218T092751070131Z/M1/trial-08/attempt-01/best.pt` |
| M2 | `e1-random-search-s42-20261218T092751070131Z/M2/trial-07/attempt-01/best.pt` |
| M3 | `e1-random-search-s42-20261218T092751070131Z/M3/trial-08/attempt-01/best.pt` |
| MLP | `e1-mlp-s42-20261217T070155168696Z/128-64/best.pt` |

| 主要程式檔案 | 內容 |
| --- | --- |
| [dataset.py](../../src/dataset.py) | Dataset、前處理及增強 |
| [mlp.py](mlp.py) / [train_mlp.py](train_mlp.py) | MLP 實作及架構搜尋 |
| [custom_cnn.py](custom_cnn.py) / [search_cnn.py](search_cnn.py) | M1 架構、兩輪搜尋 |
| [vgg16.py](vgg16.py) / [train_vgg16.py](train_vgg16.py) | 隨機初始化 VGG-16 與訓練 |
| [train_resnet34.py](train_resnet34.py) | 隨機初始化 ResNet-34 與訓練 |
| [training.py](training.py) | 統一 optimizer、scheduler、訓練及 validation |
| [random_search.py](random_search.py) | 正式 30 組共同 Random Search |
| [evaluate_heldout.py](evaluate_heldout.py) | Heldout 評估及 confusion matrix |
| [error_analysis.py](error_analysis.py) | 逐類錯誤、交集及歸因熱圖 |
| [predict_test.py](predict_test.py) | Kaggle submissions 與 ensemble |

### 14.4 報告數據來源

- [M1 兩輪搜尋結果](m1_results.md)、[M2 十輪驗證結果](m2_results.md)、[E1 模型比較](e1_comparison.md)、[正式 30 組搜尋結果](random_search_results.md)、[Heldout 結果](heldout_results.md)、[Error Analysis](error_analysis.md) 為現有階段報告。
- [Random Search 正式 summary.json](../../runs/e1-random-search-s42-20261218T092751070131Z/summary.json) 與各 trial 的 `config.json`、`history.jsonl`、`summary.json`、`learning_curves.png` 為最終訓練設定和數值的直接來源。
- [Heldout summary.json](../../runs/e1-heldout-20261219T114229303093Z/summary.json) 與各模型的 `predictions.csv`、`class_metrics.csv`、`confusion_matrix.csv` 為評估和事後 Soft Voting 的資料來源。
- [Error Analysis summary.json](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/summary.json) 與 [shared_errors.csv](../../runs/e1-heldout-20261219T114229303093Z/error_analysis/shared_errors.csv) 為錯誤統計來源。
- [Kaggle summary.json](../../runs/e1-kaggle-20261219T123315933762Z/summary.json) 與 [soft_voting_probabilities.npz](../../runs/e1-kaggle-20261219T123315933762Z/soft_voting_probabilities.npz) 為競賽推論來源。

方法及架構相關文獻（供簡報引用）

- Simonyan & Zisserman, 2014. [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556).
- He et al., 2016. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- Selvaraju et al., 2017. [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391).
- Zeiler & Fergus, 2014. [Visualizing and Understanding Convolutional Networks](https://arxiv.org/abs/1311.2901).
- [Torchvision DatasetFolder / ImageFolder 原始碼](https://docs.pytorch.org/vision/stable/_modules/torchvision/datasets/folder.html)（類別索引排序）。

## 15. 後續簡報的建議敘事順序

這份報告保留了完整技術設定與數表，轉為簡報時可依下列內容安排，報告附錄中的完整 38 類及 30 個 trial 可作備用頁。

| 建議頁次 | 主題 | 建議圖表／主要數字 |
| ---: | --- | --- |
| 1 | 研究目的與 E1 定位 | 三種從零訓練 CNN + MLP baseline |
| 2 | Dataset 與 split_v1 | 43,429 有標籤、70/15/15、10,876 Kaggle test；group-aware split |
| 3 | 資料前處理 | 224×224、RGB、ImageNet normalization、train-only augmentation |
| 4 | MLP vs Custom CNN | 架構流程、參數量 19.28M vs 0.99M |
| 5 | VGG-16 vs ResNet-34 | 串接式 CNN vs residual blocks、134.42M vs 21.30M |
| 6 | Training protocol | 隨機初始化、CE、val accuracy checkpoint、macro-F1 |
| 7 | 前期架構搜尋 | MLP 四配置、M1 七架構及兩輪搜尋選 C |
| 8 | Random Search | 10 共同設定 × 3 模型 × 20 epochs、六類超參數 |
| 9 | Validation 最佳結果 | 最佳設定表，M3 99.49% |
| 10 | Learning curves | `best_learning_curves.png`、不同最佳 epoch |
| 11 | Heldout 模型比較 | 99.54%、99.17%、99.51%、78.06%，macro-F1 |
| 12 | 計算效率 | 0.99M/21.5 min/327 MiB 等資源比較 |
| 13 | Confusion Matrix / Error Analysis | Corn Gray Leaf Spot、Tomato Early Blight 混淆；7 張共同 CNN 錯誤 |
| 14 | Explainability | Grad-CAM vs occlusion，共誤判 case-01 和正確 case-08 |
| 15 | Soft Voting / Kaggle | 99.74% 事後 heldout ensemble；競賽 label mapping 問題及確認狀態 |
| 16 | 結論及限制 | M1 效率、M3 驗證表現、seed 與泛化限制 |

## 附錄 A. 完整 38 類 split_v1 與 Heldout 誤判張數

本表的 class index 為訓練時使用的本機索引。M1、M2、M3、MLP 為該真實類別在 heldout 被判錯的張數，可搭配 heldout 欄位轉為逐類 recall。資料直接統計自 manifest 與正式逐張預測分析輸出。


| ID | 類別 | Train | Val | Heldout | 合計 | M1 errors | M2 errors | M3 errors | MLP errors |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Apple_Apple_scab | 353 | 76 | 75 | 504 | 1 | 2 | 0 | 37 |
| 1 | Apple_Black_rot | 347 | 75 | 74 | 496 | 0 | 0 | 0 | 29 |
| 2 | Apple_Cedar_apple_rust | 154 | 33 | 33 | 220 | 0 | 0 | 0 | 27 |
| 3 | Apple_healthy | 921 | 198 | 197 | 1,316 | 1 | 1 | 0 | 45 |
| 4 | Blueberry_healthy | 841 | 180 | 180 | 1,201 | 0 | 1 | 0 | 35 |
| 5 | Cherry_including_sour_healthy | 478 | 103 | 102 | 683 | 0 | 0 | 0 | 16 |
| 6 | Cherry_including_sour_Powdery_mildew | 589 | 126 | 126 | 841 | 0 | 1 | 0 | 25 |
| 7 | Corn_maize_Cercospora_leaf_spot_Gray_leaf_spot | 287 | 62 | 61 | 410 | 4 | 3 | 8 | 41 |
| 8 | Corn_maize_Common_rust_ | 667 | 143 | 143 | 953 | 0 | 0 | 1 | 6 |
| 9 | Corn_maize_healthy | 650 | 140 | 139 | 929 | 0 | 0 | 0 | 2 |
| 10 | Corn_maize_Northern_Leaf_Blight | 552 | 118 | 118 | 788 | 5 | 7 | 1 | 24 |
| 11 | Grape_Black_rot | 661 | 142 | 141 | 944 | 1 | 2 | 0 | 55 |
| 12 | Grape_Esca_Black_Measles_ | 774 | 166 | 166 | 1,106 | 2 | 1 | 1 | 18 |
| 13 | Grape_healthy | 236 | 51 | 51 | 338 | 0 | 1 | 0 | 32 |
| 14 | Grape_Leaf_blight_Isariopsis_Leaf_Spot_ | 602 | 129 | 129 | 860 | 0 | 0 | 0 | 14 |
| 15 | Orange_Haunglongbing_Citrus_greening_ | 3,083 | 661 | 661 | 4,405 | 0 | 0 | 0 | 43 |
| 16 | Peach_Bacterial_spot | 1,286 | 276 | 275 | 1,837 | 1 | 1 | 2 | 48 |
| 17 | Peach_healthy | 202 | 43 | 43 | 288 | 0 | 0 | 1 | 10 |
| 18 | Pepper,_bell_Bacterial_spot | 558 | 120 | 119 | 797 | 0 | 1 | 0 | 68 |
| 19 | Pepper,_bell_healthy | 828 | 177 | 177 | 1,182 | 1 | 1 | 0 | 55 |
| 20 | Potato_Early_blight | 560 | 120 | 120 | 800 | 0 | 0 | 0 | 19 |
| 21 | Potato_healthy | 85 | 18 | 18 | 121 | 0 | 0 | 0 | 6 |
| 22 | Potato_Late_blight | 560 | 120 | 120 | 800 | 0 | 2 | 0 | 53 |
| 23 | Raspberry_healthy | 207 | 45 | 44 | 296 | 0 | 0 | 0 | 16 |
| 24 | Soybean_healthy | 2,850 | 611 | 611 | 4,072 | 1 | 1 | 1 | 47 |
| 25 | Squash_Powdery_mildew | 1,028 | 220 | 220 | 1,468 | 0 | 0 | 0 | 21 |
| 26 | Strawberry_healthy | 255 | 55 | 54 | 364 | 0 | 0 | 0 | 15 |
| 27 | Strawberry_Leaf_scorch | 621 | 133 | 133 | 887 | 0 | 0 | 0 | 18 |
| 28 | Tomato_Bacterial_spot | 1,191 | 255 | 255 | 1,701 | 0 | 3 | 5 | 74 |
| 29 | Tomato_Early_blight | 560 | 120 | 120 | 800 | 6 | 10 | 3 | 91 |
| 30 | Tomato_healthy | 890 | 191 | 191 | 1,272 | 0 | 0 | 0 | 48 |
| 31 | Tomato_Late_blight | 1,069 | 229 | 229 | 1,527 | 0 | 4 | 2 | 85 |
| 32 | Tomato_Leaf_Mold | 533 | 114 | 114 | 761 | 0 | 0 | 0 | 29 |
| 33 | Tomato_Septoria_leaf_spot | 991 | 213 | 212 | 1,416 | 2 | 1 | 2 | 83 |
| 34 | Tomato_Spider_mites_Two-spotted_spider_mite | 938 | 201 | 201 | 1,340 | 1 | 3 | 1 | 64 |
| 35 | Tomato_Target_Spot | 786 | 169 | 168 | 1,123 | 2 | 5 | 2 | 43 |
| 36 | Tomato_Tomato_mosaic_virus | 208 | 45 | 45 | 298 | 0 | 0 | 0 | 6 |
| 37 | Tomato_Tomato_Yellow_Leaf_Curl_Virus | 2,999 | 643 | 643 | 4,285 | 2 | 3 | 2 | 80 |
| **合計** | 38 類 | **30,400** | **6,521** | **6,508** | **43,429** | **30** | **54** | **32** | **1,428** |

## 附錄 B. 全部 10 組超參數與 30 組正式訓練紀錄

### B.1 三個 CNN 共用的 10 組超參數

| Trial | Batch size | Optimizer | LR | Scheduler | Label smoothing | Weight decay |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| trial-01 | 8 | AdamW | 0.0003 | Fixed LR | 0.1 | 0 |
| trial-02 | 8 | Adam | 0.0001 | Exponential Decay | 0 | 0 |
| trial-03 | 16 | Adam | 0.0003 | Exponential Decay | 0 | 0.01 |
| trial-04 | 16 | Adam | 0.0001 | Exponential Decay | 0.1 | 0.01 |
| trial-05 | 16 | Adam | 0.0001 | Cyclical LR | 0 | 0 |
| trial-06 | 8 | AdamW | 0.0003 | Exponential Decay | 0.1 | 0.01 |
| trial-07 | 8 | AdamW | 0.0001 | Exponential Decay | 0.1 | 0.001 |
| trial-08 | 32 | AdamW | 0.0003 | Cyclical LR | 0.1 | 0 |
| trial-09 | 8 | AdamW | 0.0001 | Cyclical LR | 0 | 0.01 |
| trial-10 | 32 | SGD | 0.01 | Exponential Decay | 0 | 0.01 |

### B.2 各 Trial 的最佳 epoch、Val accuracy、macro-F1、時間與顯存

各列使用最高 Val accuracy 選出的 epoch；時間與顯存針對完整 20 epochs，粗體為該模型最佳 trial。

| 模型 | Trial | 最佳 epoch | Val accuracy | Val macro-F1 | 時間 (min) | 峰值 GPU allocated (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M1 | trial-01 | 19 | 99.11% | 0.9861 | 21.7 | 108 |
| M1 | trial-02 | 19 | 98.82% | 0.9831 | 21.1 | 108 |
| M1 | trial-03 | 16 | 97.56% | 0.9434 | 18.9 | 182 |
| M1 | trial-04 | 16 | 97.18% | 0.9375 | 18.8 | 182 |
| M1 | trial-05 | 20 | 99.19% | 0.9883 | 18.7 | 182 |
| M1 | trial-06 | 17 | 99.26% | 0.9888 | 22.3 | 108 |
| M1 | trial-07 | 19 | 99.05% | 0.9844 | 23.5 | 108 |
| **M1** | **trial-08** | **16** | **99.43%** | **0.9898** | **21.5** | **327** |
| M1 | trial-09 | 20 | 99.11% | 0.9860 | 21.8 | 108 |
| M1 | trial-10 | 18 | 91.32% | 0.8653 | 19.0 | 323 |
| M2 | trial-01 | 20 | 95.83% | 0.9408 | 95.9 | 2657 |
| M2 | trial-02 | 20 | 98.30% | 0.9752 | 95.2 | 2658 |
| M2 | trial-03 | 20 | 84.68% | 0.7738 | 81.8 | 3213 |
| M2 | trial-04 | 20 | 91.50% | 0.8691 | 82.0 | 3213 |
| M2 | trial-05 | 20 | 98.19% | 0.9747 | 80.1 | 3213 |
| M2 | trial-06 | 20 | 98.24% | 0.9740 | 97.5 | 2658 |
| **M2** | **trial-07** | **17** | **99.19%** | **0.9892** | **97.4** | **2658** |
| M2 | trial-08 | 12 | 96.33% | 0.9480 | 70.7 | 4512 |
| M2 | trial-09 | 16 | 97.58% | 0.9676 | 97.3 | 2658 |
| M2 | trial-10 | 20 | 83.65% | 0.7744 | 69.1 | 3996 |
| M3 | trial-01 | 14 | 99.16% | 0.9853 | 39.8 | 565 |
| M3 | trial-02 | 20 | 99.11% | 0.9874 | 39.2 | 565 |
| M3 | trial-03 | 20 | 96.99% | 0.9502 | 34.2 | 809 |
| M3 | trial-04 | 20 | 98.21% | 0.9771 | 34.3 | 809 |
| M3 | trial-05 | 20 | 99.26% | 0.9893 | 34.2 | 809 |
| M3 | trial-06 | 18 | 99.31% | 0.9897 | 40.2 | 565 |
| M3 | trial-07 | 20 | 99.29% | 0.9904 | 40.2 | 565 |
| **M3** | **trial-08** | **20** | **99.49%** | **0.9927** | **34.1** | **1291** |
| M3 | trial-09 | 20 | 99.11% | 0.9860 | 42.5 | 565 |
| M3 | trial-10 | 20 | 95.03% | 0.9272 | 33.5 | 1208 |

附註：完整 learning-rate 範圍、逐 epoch 指標以及 per-trial learning curve 保存於正式搜尋 run；報告依紀錄四捨五入，checkpoint 選擇使用未四捨五入的 accuracy。
