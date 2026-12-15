# Round 27：紧扣干净训练与 1× 推理预算的 SURE 频域与特征范数改进

本轮针对 Round 16 SURE 在 B3 场景下的高频噪声分类短板（`gaussian_noise-3` Acc 低于 MSP/集成）与 Cosine 分类头特征范数丢失问题，在 **100% 干净训练图像、Validation-only 标定、1× 推理前向** 约束下完成三阶段递进验证与独立审计。

- [固定实验协议](plan.md)
- [课程补充：APR 比例与辅助权重六组 40 轮计划](apr-ratio-aux-weight-pilot.md) · [独立执行入口](../../../scripts/rounds/round27/README.md)
- [APR 六格实验执行记录与验证范围](apr-ablation-execution.md)
- [APR 六格 40 轮结果与独立审计](apr-ablation-results.md)（种子 142；B 的固定 Gaussian risk@90 最低，结论仅限短程开发视图）
- [APR 机制诊断：幅度／相位视图](evidence/apr-mechanism-diagnostic.json) · [逐种子指标](evidence/apr-mechanism-diagnostic.csv)（五个配对种子，冻结模型，仅 Clean Validation）
- [APR alpha 分布短程消融计划](apr-alpha-distribution-pilot.md)
- [APR alpha 分布短程消融结果](apr-alpha-distribution-results.md)（种子 142；固定 Gaussian 开发视图中 Uniform 的 Risk@90 最低，替代分布未改善该指标）
- [Phase 0 · 零训练 SIRC 双评分结果（5 种子）](phase0-sirc-results.md)
- [Phase 1 · Clean-APR 与 FriendlyLookSAM 消融（2 种子）](phase1-results.md)
- [Phase 2 · 五种子对齐（历史诊断基准）、同合同 GPU 计时与独立审计](phase2-results.md)
- [主实验关键指标重测与 ECE 分箱复核](main-remeasurement-results.md)（原冻结五种子模型重放；保留浮点与阈值计数差异，不是新盲测）
- [Confirmatory · 零重训 12 未曝光条件单次盲测验证与独立审计](blind-evaluation-results.md)

## 轻量证据与图表（可随 Git 分发）

- [phase2-summary.json](evidence/phase2-summary.json)：5 种子汇总指标、高置信错误总数、干净与 12 历史条件受扰 Paired Bootstrap 区间
- [phase2-metrics.csv](evidence/phase2-metrics.csv)：逐种子 × 域 × 方法完整评价指标
- [phase2-timing-summary.json](evidence/phase2-timing-summary.json)：统一 CPU-to-CPU GPU `batch 1 / batch 128` 计时与汇总区间
- [phase2-audit.json](evidence/phase2-audit.json)：独立全量复算审计凭证（`pass: true`，全部最大差 `0.0`）
- [phase2-blind-summary.json](evidence/phase2-blind-summary.json) · [phase2-blind-metrics.csv](evidence/phase2-blind-metrics.csv) · [phase2-blind-audit.json](evidence/phase2-blind-audit.json)：12 个未曝光盲测条件单次验证汇总、360 行明细与独立复算审计（`pass: true`，全部最大差 `0.0`）
- [CIFAR-10-C 历史诊断对比图](corruption-comparison.png) · [未曝光盲测对比图](blind-corruption-comparison.png) · [质量—推理效率帕累托图](latency-vs-risk-pareto.png)

- [主实验重放汇总](evidence/main-remeasurement-summary.json) · [750 行指标](evidence/main-remeasurement-metrics.csv) · [ECE 分箱](evidence/main-remeasurement-ece-bins.csv) · [独立审计与差异说明](evidence/main-remeasurement-audit.json)：原 Phase 2／验证记录保留，重放证据独立发布。

## 复现入口

```powershell
# Phase 2 评测、GPU 计时与独立审计（历史诊断基准）
python -u -m scripts.run_phase2_round27
# 单次未曝光盲测评估与独立复算审计（一次性验证）
python -u -m scripts.eval_blind_round27
python -u -m scripts.audit_blind_round27
# 冻结模型机制诊断（仅 Clean Validation）与 alpha 分布短程消融
python -B -m scripts.analyze_apr_mechanism_round27
python -u -B -m scripts.rounds.round27.run_alpha_distribution_ablation --output outputs/experiments/round27/runs/apr-alpha-distribution-repro --stage all
# 导出轻量证据并渲染对比图
python -m scripts.plot_round27
python -m scripts.plot_round27 --blind-eval outputs/experiments/round27/runs/phase2-blind-eval-20261207 --blind-audit outputs/experiments/round27/runs/phase2-blind-audit-20261207.json
# 单元测试
python -m unittest tests/test_round27.py
```
