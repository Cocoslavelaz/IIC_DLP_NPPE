# Kaggle IIC_DLP_NPPE2 提交結果

截至 2026 年 12 月 22 日，依提供的三張 Kaggle Submissions 截圖整理。截圖的左側分數欄為 Private Score，右側為 Public Score，全部顯示 Complete (after deadline)。

| 模型 | 架構 / 初始化 | 提交檔名 | Public Score | Private Score |
| --- | --- | --- | ---: | ---: |
| M1 | Custom CNN / Random | `submission_M1.csv` | 0.9961 | 0.9961 |
| M2 | VGG-16 / Random | `submission_M2.csv` | 0.9904 | 0.9924 |
| M3 | ResNet-34 / Random | `submission_M3.csv` | 0.9957 | 0.9963 |
| **M4** | **ResNet-34 / ImageNet** | `submission_M4.csv` | **0.9970** | **0.9972** |
| M5 | VGG-16 / ImageNet | `submission_M5_trial07.csv` | 0.9933 | 0.9946 |
| M6 | ConvNeXt-Tiny / ImageNet | `submission_M6.csv` | 0.9965 | 0.9970 |
| E1 Soft Voting | M1 + M2 + M3 | — | — | — |

六個模型中，M4 的 Public 與 Private Score 都最高，M6 次高。M1、M2、M3 的 E1 正式訓練使用 `split_v1`；本機 M4、M6 使用 `split_v2`。M5 的分數來自提供的 trial-07 截圖，該提交的訓練設定與資料清單待確認；本機先前的 M5 搜尋暫停於 trial-01。

M1、M2、M3、M4 與 M6 的高分支持先前大小寫敏感類別編號修正的推論。Kaggle 分數使用競賽的無標籤 test，內部 validation / heldout 使用各自的資料切分，報告時分別呈現。由於這些提交均在截止後完成，保留分數作為外部基準結果。

## 截圖來源

- [M1、M2、M4、M6 提交分數](../runs/kaggle-score-evidence-20261222/m1-m2-m4-m6.png)
- [M5 Trial 07 提交分數及欄位標題](../runs/kaggle-score-evidence-20261222/m5-trial07.png)
- [M3 提交分數](../runs/kaggle-score-evidence-20261222/m3.png)
