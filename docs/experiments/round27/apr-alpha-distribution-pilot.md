# Round 27 课程补充消融计划｜APR alpha 分布

这项短程实验回答：在 APR 比例固定为 50%、辅助权重固定为 0.5 时，混合系数 alpha 的采样分布是否影响训练结果？Uniform 基线复用既有六格实验的 B 组；本轮新增截断正态和 U 形 Beta 两个分布，均保持均值为 0.5，只改变分布形状和方差。

## 固定协议

- 种子 `142`，原 200 轮余弦调度的前 `40` 轮，不启用 SWA。
- 训练集 `38,992`，干净 Validation `3,901`；不访问官方测试集。
- APR 比例 `0.5`（每批 64 个 APR），辅助总权重 `0.5`；主配方其余部分与 Round 27 B 组一致。
- 三个分布使用相同初始化、批次顺序、裁剪翻转、RegMixup/APR 伙伴样本；每个元素消耗一个 Uniform 随机数后经确定性变换得到 alpha，因此随机流保持配对。
- 最佳轮按干净 Validation 正确数首次最大选取；Gaussian Validation 只在选定模型后评估一次。

| 组 | 分布 | 参数 | 均值 | 方差 |
| --- | --- | --- | ---: | ---: |
| U | Uniform | `U(0, 1)` | 0.500 | 0.0833 |
| N | Truncated Normal | `N(0.5, 0.25²)` 截断到 `[0, 1]` | 0.500 | 0.0484 |
| B | Beta U-shaped | `Beta(0.5, 0.5)` | 0.500 | 0.1250 |

Uniform 复用 `outputs/experiments/round27/runs/apr-ablation-v1-20261212-final/pilot/B/seed-142/`，本轮只在独立目录中训练 N 与 B 两组。报告前核对三组初始状态、逐轮样本顺序、裁剪翻转、伙伴样本和随机流摘要完全一致。

## 判断方式

主要开发指标为固定 Gaussian Validation 视图上的 `risk@90`；同时报告干净/Gaussian accuracy、AUROC、ECE、AURC、最佳轮和末十轮 accuracy。两两差值以 `N − U`、`B − U` 报告，负的 risk 差值表示改善。不设置“必须显著”的分支，负结果和选轮敏感均保留。

## 证据与限制

训练入口为 `scripts/rounds/round27/run_alpha_distribution_ablation.py`；实现位于 `src/round27_alpha_ablation.py`。完成后将指标、差值、Validation 曲线和独立审计写入对应运行目录的 `analysis/`，并发布紧凑副本到 `docs/experiments/round27/evidence/`。

这只是种子 142、40 轮和单一 Gaussian 开发视图的描述性比较，不能确立跨种子显著性、200 轮最优分布或官方 CIFAR-10-C 结论。N 与 B 的方差和边界质量同时变化，因此结果只能说明这三个分布在本设置下的差异，不能把差异单独归因于方差或某一个分布参数。
