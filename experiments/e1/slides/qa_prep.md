# E1 簡報問答準備

每題附上建議的英文回答（可直接講）和背後的依據。數字都來自 `random_search_results.md`、`heldout_results.md` 與正式 run 的輸出。

> **原則**：被問到弱點時，先承認限制，再說明這個限制不影響哪些結論。不要為沒做的實驗辯護。

---

## 一、超參數搜尋（最容易被追問）

### Q1. Why is AdamW the best optimizer?

**建議回答**
> Strictly speaking, we can't claim that. M1 and M3's best trial, T08, uses weight decay 0, and with zero weight decay AdamW is mathematically identical to Adam. Only M2's best trial, with weight decay 1e-3, really uses AdamW's decoupled weight decay. So the safe conclusion is that an Adam-type optimizer worked best in our search.

**依據**：PyTorch 的 Adam 是把 weight decay 當 L2 加進梯度，AdamW 是直接衰減權重；`weight_decay=0` 時兩者完全一樣。T01 和 T08 都是 wd = 0。

### Q2. Does this show that cyclical LR is better than the other schedulers?

**建議回答**
> No. With our setting, the cyclical LR oscillates between LR/3 and 10/3 LR, so T08's learning rate peaks at 1e-3, the highest learning rate in the whole search. We can't separate the effect of the cyclical schedule from the effect of a higher learning rate. A fair test would fix the peak learning rate and only change the schedule.

**依據**：`training.py` 中 `base_lr = lr/3`、`max_lr = lr*10/3`。

### Q3. Why only 10 trials? Why not grid search?

**建議回答**
> The full grid has 324 combinations. Ten trials for three models already took 30 runs, 600 epochs and about 24 hours on one RTX 3080; VGG-16 alone needs one to one and a half hours per trial. Random search is known to be more efficient than grid search when only a few hyperparameters matter. The limitation is that 10 samples cannot isolate the effect of each hyperparameter, which we state on the slides.

**補充**：可以引用 Bergstra & Bengio (2012), *Random Search for Hyper-Parameter Optimization*。

### Q4. Why did all three models use the same 10 trials?

**建議回答**
> To keep the comparison fair: each architecture gets exactly the same tuning opportunities and budget. The trade-off is that a model whose optimum lies outside these 10 points is disadvantaged; VGG-16, for example, might prefer settings we did not sample.

### Q5. Why does SGD perform so badly?

**建議回答**
> We only have one SGD trial, T10, with learning rate 1e-2, exponential decay and weight decay 1e-2, so we can't conclude that SGD is bad in general. SGD usually needs its own learning-rate tuning and more epochs than Adam, and VGG-16 without batch normalization is especially hard to train from scratch with SGD.

### Q6. M1 and M3 picked the same trial but M2 didn't. Why?

**建議回答**
> M1 and M3 both have batch normalization, which makes them tolerate a higher learning rate. Standard VGG-16 has no batch normalization and 134 million parameters, and it did best with a small batch and a lower, decaying learning rate. On T08 it only reached 96.33%. This is consistent with VGG being harder to optimize, but it's an observation from one search, not a controlled test.

### Q7. Is the ranking among the top trials meaningful?

**建議回答**
> Not really. For M1 and M3, the top four trials are within 0.32 percentage points, about 21 validation images, and we ran one seed. A different seed could change the order. What is robust is the gap between good and bad trials, for example M2 ranging from 84% to 99%.

---

## 二、模型比較

### Q8. Which model is best, M1 or M3?

**建議回答**
> They are statistically indistinguishable on heldout. They differ by 2 images out of 6,508. An exact McNemar test on the paired predictions gives p = 0.87: M1 alone is wrong on 17 images and M3 alone on 19. What does differ is cost: M1 has 1/21 of the parameters and needs about 63% of the training time. So if both are equally accurate, M1 is the practical choice.

**依據**：同一份 heldout 上的配對預測。

| 比較 | 只有前者錯 | 只有後者錯 | Exact McNemar p |
| --- | ---: | ---: | ---: |
| M1 vs M3 | 17 | 19 | 0.868 |
| M1 vs M2 | 17 | 41 | 0.002 |
| M3 vs M2 | 23 | 45 | 0.010 |

**注意**：McNemar 只反映「同一批 heldout 影像」造成的不確定性，不包含換 seed 重新訓練造成的變異。被追問時要補這一句。

### Q9. M3 has the best validation accuracy but M1 has the best heldout accuracy. Isn't that contradictory?

**建議回答**
> No. Both differences are a handful of images, well within noise. Validation picks a good model; it doesn't guarantee the order on another sample.

### Q10. Is the MLP comparison fair? It was not tuned the same way.

**建議回答**
> Correct, the MLP used its own fixed setting and only a width search, not the 10-trial search. But even the worst of all 30 CNN trials, 83.65% validation accuracy, is about 6 points above the MLP's 77.55%, and the tuned CNNs are 21 points above it. So more tuning is unlikely to close the gap. The MLP is a reference point for the value of convolution, not a competitor.

### Q11. Why is VGG-16 so slow and sensitive?

**建議回答**
> It has 134 million parameters, mostly in the fully connected head, and no batch normalization, so it is both expensive and harder to optimize from scratch. Its best trial also used batch size 8, which adds to the training time.

---

## 三、訓練與評估流程

### Q12. Why is the training loss higher than the validation loss?

**建議回答**
> The training loss includes label smoothing of 0.1, so even a perfect prediction can't reach zero loss. The validation loss is plain cross-entropy with hard labels. The two curves are not directly comparable.

### Q13. Why no early stopping?

**建議回答**
> We wanted every trial to get the same 20-epoch budget. We still keep the checkpoint with the best validation accuracy, which works like early stopping without cutting the run short. M1 and M2 peaked at epochs 16 and 17.

### Q14. Why do M1 and M3 peak at epochs 16 and 20?

**建議回答**
> Both use the cyclical schedule with a 4-epoch cycle, so the learning rate is at its lowest at epochs 4, 8, 12, 16 and 20. The best checkpoints fall exactly at those low points, and the dips in M3's curve fall near the high points. The backup slide shows this.

### Q15. Why select by accuracy and not macro-F1, given the class imbalance?

**建議回答**
> We fixed one selection metric in advance to avoid choosing whichever looks better. In practice they agree here: at the selected epochs macro-F1 is 0.989 or higher for all CNNs, and we report both.

### Q16. Did the heldout set influence any choice?

**建議回答**
> No. All hyperparameters and checkpoints were chosen on validation. Heldout was evaluated once, after all 30 runs finished. The only analysis added later is the soft-voting ensemble, which uses equal weights, nothing tuned, and we mark it as post-hoc.

### Q17. Why ImageNet normalization if nothing is pretrained?

**建議回答**
> Normalization only rescales the inputs to a consistent range; it doesn't involve pretrained weights. We used the same statistics so that E1 matches the preprocessing of the pretrained models in E2 and E3.

### Q18. Is vertical flipping a valid augmentation for leaves?

**建議回答**
> Yes. The leaf images have no fixed up-down orientation, and flipping doesn't change the disease. We only used flips and small rotations because they keep the label, and no color augmentation, since color is a disease cue.

---

## 四、資料與泛化

### Q19. 99.5% seems too high. Is the task too easy, or is there leakage?

**建議回答**
> We checked for leakage: exact duplicates by file hash and by decoded pixels, and grouped related images so no group crosses train, validation and heldout. But the images come from one source with fairly uniform backgrounds, and near-duplicates we couldn't detect may remain. So 99.5% shows performance on this dataset, not in the field. Testing on field images is a limitation we list.

**依據**：16 對 train 內完全重複、477 個多圖群組；`filename_candidate` 類的同源關聯尚未人工確認。

### Q20. What is the variance of your results?

**建議回答**
> We didn't measure training variance; every run used seed 42. That's our main limitation. The McNemar test covers the uncertainty from the heldout sample, but not from retraining. The next step would be repeating the best settings with three seeds.

---

## 五、可解釋性與其他

### Q21. Does Grad-CAM prove the MLP relies on the background?

**建議回答**
> No, it's a qualitative example from a few images, and Grad-CAM and occlusion are different methods with different resolutions. It suggests the MLP looks at borders in this case, but we have no lesion masks to measure it.

### Q22. Did you submit to Kaggle?（簡報沒放，被問才答）

**建議回答**
> Yes, but the first submission scored about 0.58, very different from our internal 99%. We traced it to a class-index mismatch: our class order sorts names case-insensitively, while torchvision's ImageFolder sorts them case-sensitively, so 17 of 38 labels get different numbers. Only about 58% of predictions keep the same number under the two orders, which matches the score. We've prepared a remapped submission, but haven't confirmed the official score yet.

---

## 如果被問「重來一次會怎麼做」

> I would fix the optimizer to AdamW, sample the learning rate log-uniformly between 1e-4 and 3e-3 and weight decay between 1e-4 and 1e-1, use a fixed warmup plus cosine schedule and a fixed batch size, screen 12 configurations with short runs, train the top three fully, and repeat the best with three seeds. That fits in about 18 GPU hours and would give confidence intervals.
