# Round 24：固定 SURE 答案的外部评分诊断

本轮只读取 Round 23 的封存逐图 logits，不加载权重、不训练、不新增 GPU 推理。SURE 的分类答案保持不变；把另一个冻结模型给 SURE 所选类别的概率作为拒答分数。主候选是受扰 CE 评分，机制对照是 `pair` 评分。

正式结果采用 `outputs/experiments/round24/analysis/fixed-scores-20261202-v9`。已登记的完整预览 v7／v8 保留原路径。v1–v6 移入该轮的 `history/maintenance-20261202/`。八份 checkpoint 来源、v9 manifest 和 78 行指标已核验。 [归档凭证](../shared/history/maintenance-20261202/README.md)

受扰 CE 评分把 12 个补充条件的宏平均 risk@90 从 29.5463% 降到 27.9630%，观测差 −1.5833 pp，95% 配对区间 [−1.7940, −1.4005] pp。以 SURE 自身 MSP ≥0.95 的错例为固定集合，CE 评分新拦住 66 个，新放行 0 个。分类答案逐图沿用 SURE。`pair` 评分的观测差是 −0.3287 pp。两种评分均通过预设拒答门槛。 [封存结果及勘误](results.md)

外部评分的真实 GPU 成本已补测：CE 评分的 batch 1 平均时延相对 SURE 增加 **2.664 ms**，95% 区间 [2.610, 2.716] ms，平均约 **1.837×**；`pair` 评分增加 **2.492 ms**，区间 [2.443, 2.543] ms，平均约 **1.783×**。计时复用固定 200 张原图、13 个视图、两个 seed、5 次轮换重复，类别答案与封存预测逐图一致。计划中的 logits 1e-5 阈值在当前 GPU 重放不可达，实际改用类别完全一致加最大绝对误差 2.5e-5，实测最大值 **1.98e-5**。 [成本报告](cost-results.md)

## 复现

```powershell
python -m scripts.analyze_round24_fixed_scores --output outputs/experiments/round24/analysis/fixed-scores-replay
```

```powershell
python -B -m scripts.benchmark_round24_fixed_scores --output outputs/experiments/round24/cost/fixed-scores-gpu-20261202-v9 --mode all
```

完整登记凭证在 `registration.json`，测试为 `python -m unittest discover -s tests -p "test*.py"`。
