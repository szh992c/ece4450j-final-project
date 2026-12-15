# Round 27 APR alpha 分布短程消融

完成时间：2026-12-15T21:18:21.640097+08:00。种子 142，三组各 40 轮；Uniform 复用既有 B 组基线，Truncated Normal 与 Beta(0.5, 0.5) 为本轮新训练。

| 分布 | 参数 | Clean Acc (%) | Gaussian Acc (%) | Clean risk@90 (%) | Gaussian risk@90 (%) | 最佳轮 | 末十轮均值 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | {'lower': 0.0, 'upper': 1.0} | 89.310 | 48.552 | 5.810 | 48.334 | 40 | 88.752 |
| truncated_normal | {'mean': 0.5, 'sd': 0.25, 'lower': 0.0, 'upper': 1.0} | 90.900 | 31.479 | 5.127 | 66.989 | 34 | 89.169 |
| beta_u_shaped | {'alpha': 0.5, 'beta': 0.5} | 89.336 | 41.477 | 5.753 | 55.995 | 32 | 88.477 |

| 比较 | Clean Acc Δ (pp) | Gaussian Acc Δ (pp) | Gaussian risk@90 Δ (pp) | 选轮敏感 |
| --- | ---: | ---: | ---: | --- |
| truncated_normal - uniform | +1.589 | -17.073 | +18.656 | 否 |
| beta_u_shaped - uniform | +0.026 | -7.075 | +7.662 | 是 |

三组使用相同初始化、训练顺序、裁剪翻转、Mixup/APR 伙伴样本与逐图 Uniform 随机数消耗；每张图的 Uniform 随机数经确定性变换生成对应分布的一个 alpha，因此随机流保持配对。每组 12,200 个 SGD 步和 48,800 次训练前向，未启用 SWA；最佳轮按干净 Validation 正确数首次最大选取。Gaussian 仅在选定模型后评估一次，未访问官方测试集。

本结果仅为种子 142、原 200 轮调度前 40 轮及固定 Gaussian 开发视图上的描述性比较。单种子不能估计跨训练随机性，也不能据此推断 200 轮排序或官方扰动效果。

训练与逐轮验证累计 2.027 小时。

![三组干净 Validation 曲线](analysis/validation-curves.png)
