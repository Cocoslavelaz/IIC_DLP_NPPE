# E1 Heldout Error Analysis

使用正式 heldout run `e1-heldout-20261219T114229303093Z` 的 6,508 張影像、38 個類別與四個模型的逐張預測。所有分析均以 `split_v1` 的 heldout 為基礎，使用正式評估時所選定的 checkpoint，無重新訓練或模型選擇。影像與完整分析產物存放在本機該 run 下的 `error_analysis/`。

## 1. 各模型最常誤判的類別

依真實類別的誤判張數排序。括號中為該類別的誤判張數 / heldout 樣本數與誤判率。

| 模型 | 總誤判張數（整體誤判率） | 第 1 名 | 第 2 名 | 第 3 名 |
| --- | ---: | --- | --- | --- |
| M1 Custom CNN | 30 (0.46%) | Tomato Early blight (6/120, 5.00%) | Corn Northern Leaf Blight (5/118, 4.24%) | Corn Gray leaf spot (4/61, 6.56%) |
| M2 VGG-16 | 54 (0.83%) | Tomato Early blight (10/120, 8.33%) | Corn Northern Leaf Blight (7/118, 5.93%) | Tomato Target Spot (5/168, 2.98%) |
| M3 ResNet-34 | 32 (0.49%) | Corn Gray leaf spot (8/61, 13.11%) | Tomato Bacterial spot (5/255, 1.96%) | Tomato Early blight (3/120, 2.50%) |
| MLP baseline | 1,428 (21.94%) | Tomato Early blight (91/120, 75.83%) | Tomato Late blight (85/229, 37.12%) | Tomato Septoria leaf spot (83/212, 39.15%) |

各類樣本數不一，因此另依類別內誤判率排序。

| 模型 | 誤判率最高的三個真實類別 |
| --- | --- |
| M1 | Corn Gray leaf spot (6.56%)、Tomato Early blight (5.00%)、Corn Northern Leaf Blight (4.24%) |
| M2 | Tomato Early blight (8.33%)、Corn Northern Leaf Blight (5.93%)、Corn Gray leaf spot (4.92%) |
| M3 | Corn Gray leaf spot (13.11%)、Tomato Early blight (2.50%)、Peach healthy (2.33%) |
| MLP | Apple Cedar apple rust (81.82%, 27/33)、Tomato Early blight (75.83%, 91/120)、Corn Gray leaf spot (67.21%, 41/61) |

## 2. 最常見的混淆方向

表中箭頭由真實標籤指向模型的錯誤預測，數字為影像張數。

| 模型 | 主要混淆方向 |
| --- | --- |
| M1 | Corn Gray leaf spot → Corn Northern Leaf Blight (4)；反向 (4)；Tomato Early blight → Tomato Late blight (3) |
| M2 | Corn Northern Leaf Blight → Corn Gray leaf spot (6)；Tomato Early blight → Tomato Late blight (5)；Corn Gray leaf spot → Corn Northern Leaf Blight (3)；Tomato Early blight → Potato Late blight (3) |
| M3 | Corn Gray leaf spot → Corn Northern Leaf Blight (8)；Tomato Bacterial spot → Tomato Yellow Leaf Curl Virus (3)；Tomato Early blight → Tomato Late blight (3) |
| MLP | Grape Black rot → Grape Esca (32)；Tomato Bacterial spot → Tomato Yellow Leaf Curl Virus (27)；Corn Gray leaf spot → Corn Northern Leaf Blight (26) |

玉米 Gray leaf spot 和 Northern Leaf Blight，以及番茄 Early blight 和 Late blight，是跨 CNN 皆可觀察到的混淆組合。Gray leaf spot 尤其值得注意，M3 的八張該類誤判全部被判成 Northern Leaf Blight。

## 3. 共同誤判

- 至少兩個模型判錯的影像有 **69 張**（1.06%）。
- M1、M2、M3 同時判錯的影像有 **7 張**，七張的 CNN 錯誤預測類別皆一致。
- 四個模型都判錯的影像有 **6 張**，其中五張的四個預測類別皆一致。
- 四個模型都判對的影像有 **5,058 張**。

### 兩兩誤判交集（張數）

| 模型 | M1 | M2 | M3 | MLP |
| --- | ---: | ---: | ---: | ---: |
| M1 | 30 | 13 | 13 | 25 |
| M2 | 13 | 54 | 9 | 38 |
| M3 | 13 | 9 | 32 | 27 |
| MLP | 25 | 38 | 27 | 1,428 |

對角線代表單一模型的誤判張數。完整交集包含於 `shared_errors.csv`，保留原始影像路徑、group ID、各模型標籤與信心值。

## 4. Grad-CAM 與 Occlusion Sensitivity

選擇全部七張 CNN 共同誤判影像，另外加入一張同為 Corn Gray leaf spot、四個模型皆判對且 group ID 不同的影像作為對照。對照樣本按四模型預測信心總和取中位附近的案例。每張比較圖包含相同的 224×224 heldout 輸入、三個 CNN 的 Grad-CAM 與 MLP 的 Occlusion Sensitivity。

共同誤判圖的上排以三個 CNN 一致的錯誤預測類別為目標，下排以真實類別為目標。對照圖只需解釋正確類別。圖上另外標示各模型原本的 top-1 預測與信心值、以及當排目標類別的 softmax 機率。

| 模型 | 解釋方法 | 設定 |
| --- | --- | --- |
| M1 | Grad-CAM | `features[-1]`，最後卷積區塊空間特徵 |
| M2 | Grad-CAM | `features[-2]`，最後 MaxPool 之前的 ReLU 特徵 |
| M3 | Grad-CAM | `layer4[-1]`，最後殘差區塊輸出 |
| MLP | Occlusion Sensitivity | 32×32 遮罩、16 pixel stride，填入 ImageNet mean，計算遮蔽前後目標 logit 的差值；重疊區域取平均 |

Grad-CAM 以目標類別 logit 對空間特徵的梯度平均作為權重，加權後經 ReLU 並插值至 224×224。MLP 遮蔽圖中的正值表示遮蔽該區域後目標 logit 下降。參考 [Grad-CAM (Selvaraju et al., ICCV 2017)](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf) 與 [Visualizing and Understanding Convolutional Networks (Zeiler & Fergus, 2014)](https://arxiv.org/abs/1311.2901)。

亮色區域表示對當排目標類別的較高正向貢獻。所有圖分別正規化至 [0, 1]，適合比較空間分布，顏色強度無法作為跨模型的絕對重要性數值。原始遮蔽差值與 Grad-CAM map 均保存在對應的 NPZ。

### 代表案例觀察

| 案例 / 檔名後綴 | 真實類別 | CNN 預測 | MLP 預測 | 圖像與熱圖觀察 |
| --- | --- | --- | --- | --- |
| `case-01` / `RS_GLSp_4685.JPG` | Corn Gray leaf spot | Corn Northern Leaf Blight | 同 CNN | M1、M2 錯誤類別熱圖集中在淺色狹長斑紋及附近，M3 較偏向右側；MLP 在影像上下邊界有明顯反應。 |
| `case-02` / `RS_GLSp_4684.JPG` | Corn Gray leaf spot | Corn Northern Leaf Blight | 同 CNN | M1、M2 對長條狀病斑附近有反應，M3 另涵蓋葉片右側；MLP 主要反應包含影像下緣。 |
| `case-03` / `RS_GLSp_3809.JPG` | Corn Gray leaf spot | Corn Northern Leaf Blight | 同 CNN | 葉片較細長，M1 反應涵蓋葉緣及相鄰背景，M2、M3 主要反應落在葉片下部，MLP 在上緣有反應。 |
| `case-04` / `FAM_B.Msls_1876.JPG` | Grape Esca | Grape Black rot | **Grape Esca（正確）** | 三個 CNN 的錯誤熱圖均涵蓋葉片上方孤立斑點，其中 VGG-16 最集中；VGG-16 的真實類別熱圖轉向左下方成群斑點。MLP 預測正確，其熱圖也涵蓋部分背景。 |
| `case-05` / `RS_Erly.B_7415.JPG` | Tomato Early blight | Tomato Late blight | Orange Citrus greening | 三個 CNN 的錯誤類別熱圖集中於左側深色受損區及附近組織，真實類別也有重疊反應。MLP 自身預測另有一張對應熱圖 `case-05_mlp_prediction.png`。 |
| `case-06` / `RS_Erly.B_8221.JPG` | Tomato Early blight | Tomato Late blight | 同 CNN | 葉片大面積褐化。M1、M2 錯誤熱圖涵蓋部分枯褐葉緣，M3 的反應擴及中央與下方，MLP 有明顯邊角與背景反應。 |
| `case-07` / `YLCV_NREC_2518.JPG` | Tomato Yellow Leaf Curl Virus | Tomato Spider mites | 同 CNN | CNN 錯誤熱圖涵蓋葉片上方紋理與皺褶，VGG-16 相對集中；MLP 還對外側灰色背景有反應。 |
| `case-08` / `RS_GLSp_4612.JPG` | Corn Gray leaf spot | **正確** | **正確** | CNN 的正確類別熱圖涵蓋多處葉斑或葉脈附近，MLP 仍在部分背景及下緣有較明顯反應。 |

上述觀察顯示，多個 CNN 在部分共同誤判案例中都利用了病斑附近的視覺特徵，外觀相似可能是共同混淆的因素。MLP 在多個案例的遮蔽圖包含影像邊界或背景，和三個 CNN 的反應分布不同。各架構的特徵圖解析度以及兩種解釋方法本身也會影響熱圖形貌。分析僅涵蓋八張視覺化案例，缺乏病斑像素標註，無法由這些熱圖確立模型依賴背景的程度或誤判的因果機制。

## 5. 重現與輸出

從專案根目錄執行，需有原始資料、正式 heldout 逐張預測，以及該次選定的四個最佳 checkpoint。

```powershell
python -m experiments.e1.error_analysis --device cuda
```

腳本驗證四份預測表的影像路徑、標籤、group ID 完全一致，並確認載入的 checkpoint SHA-256 與正式 heldout 評估一致。八張案例 × 四個模型共 32 次預測的 top-1 皆與正式結果吻合，機率向量最大絕對差為 0.000420 以下。所有熱圖數值皆為有限值。

輸出目錄為 `runs/e1-heldout-20261219T114229303093Z/error_analysis/`。

| 檔案 | 內容 |
| --- | --- |
| `per_class_errors.csv` | 各模型全部 38 類的樣本數、誤判張數及比例 |
| `confusion_pairs.csv` | 所有非零混淆方向及次數 |
| `pairwise_overlap.csv` | 兩兩模型的共同誤判統計 |
| `shared_errors.csv` | 69 張至少兩個模型判錯的完整清單 |
| `case_index.csv` | 8 張視覺化案例的路徑與模型預測資訊 |
| `case-01.png` 至 `case-08.png` | 四模型在相同影像的並排比較 |
| `case-05_mlp_prediction.png` | 對 MLP 自身不同預測類別的額外解釋 |
| `case-*_maps.npz` | 各模型、各目標的原始歸因熱圖 |
| `prediction_recheck.csv` | 重現的預測一致性檢查 |
| `summary.json` | 整體統計 |
