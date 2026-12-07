# Round 28：SURE+ 文献对标与零重训正交后处理消融

本轮在不改动数据集划分、不重训任何 5 种子 `sure_apr` 骨干且**保持 Round 27 主结论与主表不变**的前提下，完成：
1. 与最新预印本 **[SURE+ (arXiv:2603.03903, 2026)](https://arxiv.org/abs/2603.03903)** 的架构与 B3 合规边界逐项对标；
2. 零重训 `1×` 正交三信号 + Clean-Val 温度缩放消融（`TempScale + SIRC-Norm + L2 归一化 PCA 正交残差`、`ViM` / `CANARY` / `SIRC(-H)` 思路）。

- [完整实验结果、统计区间与机制解释](results.md)
- [对比图表](posthoc-ablation.png)
- 轻量证据（可随 Git 分发）：[round28-summary.json](evidence/round28-summary.json) · [round28-metrics.csv](evidence/round28-metrics.csv)（750 行） · [round28-audit.json](evidence/round28-audit.json)

## 复现入口

```powershell
# 运行 Round 28 五种子评估（复用 Round 27 冻结权重）
python -u -m scripts.eval_round28
# 运行零信任独立复算审计
python -u -m scripts.audit_round28
# 单元测试
python -m unittest tests/test_round28.py
```
