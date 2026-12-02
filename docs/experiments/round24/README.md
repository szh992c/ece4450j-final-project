# Round 24：固定 SURE 答案的外部评分诊断

本轮只读取 Round 23 的封存逐图 logits，不加载权重、不训练、不新增 GPU 推理。SURE 的分类答案保持不变；把另一个冻结模型给 SURE 所选类别的概率作为拒答分数。主候选是受扰 CE 评分，机制对照是 `pair` 评分。

正式运行是 `outputs/experiments/round24/analysis/fixed-scores-20261202-v9`。v1–v6 是实现调试失败，v7／v8 是替换前的完整预览，均保留；v9 是登记结果。八份 checkpoint 来源先重新核验，v9 manifest 和 78 行逐图指标独立复算通过，risk@90 与 AUROC 最大绝对差为 0。

主要结论：`sure_answer + ce_score` 把 12 个新受扰条件的宏平均 risk@90 从 29.5463% 降到 27.9630%，差值 −1.5899 pp，95% 配对区间 [−1.7940, −1.4005] pp。MSP≥0.95 错误从 1,985 降到 1,352，E/H 从 9.2688% 降到 5.8236%；没有 A 拒绝而 C 放行的高置信错误，66 个 A 放行的高置信错误被新拦住。预设拒答门槛通过。分类 accuracy 与 SURE 逐位相同。`pair` 评分也能通过门槛，但只改善 0.3278 pp，明显弱于 CE。

成本限制是外部评分需要第二次主干前向。Round 23 已实测单模型 batch 1 约 3.0–3.2 ms，因此该方案用约两倍推理成本换取风险排序收益，只能作为冻结权重的后处理诊断，不能当作零开销改进。

## 复现

```powershell
D:/Users/ld/anaconda3/envs/ece4450j/python.exe -m scripts.analyze_round24_fixed_scores --output outputs/experiments/round24/analysis/fixed-scores-20261202-v9
```

完整登记凭证在 `registration.json`，测试为 `python -m unittest discover -s tests -p "test*.py"`。
