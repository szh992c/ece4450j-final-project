# Round 24：固定 SURE 答案的外部评分诊断协议

## 固定问题

Round 23 中 `pair` 和受扰 CE 都改变了分类答案，无法区分风险收益来自“答案更强”还是“错误排序更强”。本轮固定两份冻结 SURE 的分类答案，只读取同一张图的另一个冻结模型给 SURE 所选类别的概率作为拒答分数。主比较是 `sure_answer + ce_score`；`sure_answer + pair_score` 是机制对照。

## 冻结输入

- 来源预测：Round 23 首次推理运行 `outputs/experiments/round23/runs/generalization-20261202-v1`。
- 来源统计：Round 23 正式续跑 `outputs/experiments/round23/runs/generalization-20261202-v9-continue`。
- 权重：Round 22 的 SURE 和 `pair`、Round 17 的受扰 CE，seed 142／242；八份 checkpoint 摘要重新核验。
- 评价：clean 加 impulse noise、snow、contrast、pixelate 各 severity 1／3／5，共 13 个视图、2,000 张固定原图。

## 评分与指标

- SURE 分数：`1 − SURE 在自身预测类别上的概率`。
- 外部评分：`1 − scorer 在 SURE 预测类别上的概率`；分类答案、错误标签和 clean accuracy 逐位不变。
- 主指标：12 个新受扰条件等权宏平均 risk@90；每条件接受 1,800 张，同分用原图 ID 的 SHA-256 顺序打破。
- 辅助指标：risk@80／95、error-detection AUROC、15 箱 ECE、MSP≥0.95／0.99 的 H、E、E/H 和 90% 接受集合内错误。

## 统计与门槛

2,000 次真实类别内近重复组配对 bootstrap，seed 20261204；同一次重抽复用于全部条件、方法和 seed。候选保留需同时满足：

1. 两 seed 受扰宏平均 risk@90 均不升，平均下降至少 0.20 pp，宏平均 95% 区间上界低于零；
2. 新受扰 scorer≥0.95 的合计错误数和 E/H 均不升高；
3. SURE 分类答案逐位不变。

本轮是历史封存预测上的配对诊断，不用于声明新的独立数据集验证。外部评分在部署时需要第二次主干前向；Round 23 实测单模型 batch 1 约 3.0–3.2 ms，因此该方案的质量收益要以约两倍推理成本换取。

## 复现

```powershell
D:/Users/ld/anaconda3/envs/ece4450j/python.exe -m scripts.analyze_round24_fixed_scores --output outputs/experiments/round24/analysis/fixed-scores-20261202-v9
```
