# Round 27：紧扣干净训练与 1× 推理预算的 SURE 频域与特征范数改进

本轮针对 Round 16 SURE 在 B3 场景下的高频噪声分类短板（`gaussian_noise-3` Acc 低于 MSP/集成）与 Cosine 分类头特征范数丢失问题，在 **100% 干净训练图像、Validation-only 标定、1× 推理前向** 约束下完成三阶段递进验证与独立审计。

- [固定实验协议](plan.md)
- [Phase 0 · 零训练 SIRC 双评分结果（5 种子）](phase0-sirc-results.md)
- [Phase 1 · Clean-APR 与 FriendlyLookSAM 消融（2 种子）](phase1-results.md)
- [Phase 2 · 五种子对齐、同合同 GPU 计时与独立审计](phase2-results.md)

## 轻量证据与图表（可随 Git 分发）

- [phase2-summary.json](evidence/phase2-summary.json)：5 种子汇总指标、高置信错误总数、干净与 12 条件受扰 Paired Bootstrap 区间
- [phase2-metrics.csv](evidence/phase2-metrics.csv)：逐种子 × 域 × 方法完整评价指标
- [phase2-timing-summary.json](evidence/phase2-timing-summary.json)：统一 CPU-to-CPU GPU `batch 1 / batch 128` 计时与汇总区间
- [phase2-audit.json](evidence/phase2-audit.json)：独立全量复算审计凭证（`pass: true`，全部最大差 `0.0`）
- [CIFAR-10-C 各扰动对比图](corruption-comparison.png) · [质量—推理效率帕累托图](latency-vs-risk-pareto.png)

## 复现入口

```powershell
# Phase 2 评测、GPU 计时与独立审计
python -u -m scripts.run_phase2_round27
# 导出轻量证据并渲染对比图
python -m scripts.plot_round27
# 单元测试
python -m unittest tests/test_round27.py
```
