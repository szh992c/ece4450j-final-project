# Round 24：固定 SURE 答案的外部评分诊断

本轮只读取 Round 23 的封存逐图 logits，不加载权重、不训练、不新增 GPU 推理。SURE 的分类答案保持不变；把另一个冻结模型给 SURE 所选类别的概率作为拒答分数。主候选是受扰 CE 评分，机制对照是 `pair` 评分。

正式结果采用 `outputs/experiments/round24/analysis/fixed-scores-20261202-v9`。已登记的完整预览 v7／v8 保留原路径。v1–v6 移入该轮的 `history/maintenance-20261202/`。八份 checkpoint 来源、v9 manifest 和 78 行指标已核验。 [归档凭证](../shared/history/maintenance-20261202/README.md)

受扰 CE 评分把 12 个补充条件的宏平均 risk@90 从 29.5463% 降到 27.9630%，观测差 −1.5833 pp，95% 配对区间 [−1.7940, −1.4005] pp。以 SURE 自身 MSP ≥0.95 的错例为固定集合，CE 评分新拦住 66 个，新放行 0 个。分类答案逐图沿用 SURE。`pair` 评分的观测差是 −0.3287 pp。两种评分均通过预设拒答门槛。 [封存结果及勘误](results.md)

外部评分需要第二次主干前向。Round 23 单模型 batch 1 实测约 3.0–3.2 ms。本轮使用已有 logits，双模型端到端时延待实测。

## 复现

```powershell
python -m scripts.analyze_round24_fixed_scores --output outputs/experiments/round24/analysis/fixed-scores-replay
```

完整登记凭证在 `registration.json`，测试为 `python -m unittest discover -s tests -p "test*.py"`。
