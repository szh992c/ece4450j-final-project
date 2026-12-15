# Round 27 APR alpha 分布短程消融结果

完成时间：2026-12-15T21:18:21+08:00。种子 142，三组各 40 轮；Uniform 复用既有六格实验的 B 组，Truncated Normal 与 Beta(0.5, 0.5) 为本轮新训练。固定 APR 比例 50%、辅助权重 0.5，使用前 40 轮余弦调度且不启用 SWA，不访问官方测试集。

三组分布均值均为 0.5，只改变方差和边界质量。每个元素消耗同一个 Uniform 随机数，再经确定性变换生成对应分布的 image-level alpha；初始化、训练顺序、裁剪翻转、Mixup/APR 伙伴样本与随机流逐轮配对。最佳轮按干净 Validation 正确数首次最大选取，随后在固定 Gaussian Validation 视图（sigma 0.10，seed 20261212，3,901 张，90% 覆盖接受 3,511 张）上评估一次。

| 分布 | 理论方差 | 最佳轮 | Clean Acc (%) | Gaussian Acc (%) | Gaussian 接受错误 / 3,511 | Gaussian Risk@90 (%) | 末十轮均值 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform(0, 1) | 0.0833 | 40 | 89.310 | 48.552 | 1,697 | 48.334 | 88.752 |
| Truncated normal N(0.5, 0.25²) | 0.0484 | 34 | 90.900 | 31.479 | 2,352 | 66.989 | 89.169 |
| Beta(0.5, 0.5) | 0.1250 | 32 | 89.336 | 41.477 | 1,966 | 55.995 | 88.477 |

差值相对复用 Uniform 基线；负的 Risk@90 差值表示改善。

| 比较 | Clean Acc Δ (pp) | Gaussian Acc Δ (pp) | Gaussian Risk@90 Δ (pp) | 选轮敏感 |
| --- | ---: | ---: | ---: | --- |
| Truncated normal − Uniform | +1.589 | -17.073 | +18.656 | 否 |
| Beta(0.5, 0.5) − Uniform | +0.026 | -7.075 | +7.662 | 是 |

**主要结论。** 两种替代分布都没有改善固定 Gaussian Validation 的开发指标。Truncated Normal 的 Clean accuracy 最高，但 Gaussian accuracy 降至 31.479%，Gaussian Risk@90 从 48.334% 升至 66.989%；Beta 的 Gaussian accuracy 为 41.477%，Risk@90 升至 55.995%。因此，本次短程实验中 Uniform 仍是三个分布里 Gaussian Risk@90 最低者；这不能外推为 200 轮训练、跨种子或官方 CIFAR-10-C 上的最优分布。

三组分布同时改变了方差和边界质量。Truncated Normal 的方差最小且质量集中在 0.5 附近，却在本次 Gaussian 指标上最差；Beta 的方差最大、边界质量最高，结果介于两者之间。一个待检验的解释是，集中在中间混合比例的 alpha 会持续产生较强或较不稳定的幅度扰动；但当前设计不能把差异单独归因于方差、边界或该机制，也不能排除单种子与 40 轮调度的影响。Beta 的 Clean accuracy 差值在最佳轮与末十轮均值之间变号（+0.026 对 -0.274 pp），说明其干净排序对选轮敏感。

本次新增两组的训练与逐轮验证累计约 2.027 小时。审计核对三组初始状态、逐轮样本顺序、裁剪翻转、伙伴样本、检查点和保存 logits，独立复算通过，且 `official_test_accessed: false`。

- [逐组指标](evidence/apr-alpha-distribution-metrics.csv)
- [相对 Uniform 的差值](evidence/apr-alpha-distribution-contrasts.csv)
- [独立审计](evidence/apr-alpha-distribution-audit.json)
- [训练入口原始汇总](evidence/apr-alpha-distribution-run-results.md)
- [Validation 曲线](evidence/apr-alpha-distribution-validation-curves.png)
- [固定协议](apr-alpha-distribution-pilot.md)
