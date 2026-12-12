# Round 29 速度优化与两种子续训

2026-12-12 北京时间。用户在官方测试前将种子限定为 142、242，batch 保持 128；每数据集 CE／SURE／SURE-APR 六次训练，总矩阵为 12 次。342 的已有产物保留在旧目录，排除依据是用户的预算修订，不依据测试结果。尚未进行任何本轮官方测试。

## 实现与等价性

保留 Train／Val 原始 uint8 像素缓存到 GPU，消除每步 NumPy 排列、复制和 CPU→GPU 数据搬运；随机顺序仍由原 CPU generator 产生，然后一次传到 GPU。训练损失按原顺序用 float64 累积，正确数用 int64，验证标签／预测及统计在轮末一次取回。模型、batch、样本、增强、损失、SAM rho、SGD、200 轮调度、SWA 起点／BN 数据范围、float32、cudnn／TF32 设置均保持原值。

SAM 只合并独立参数复制、缩放和加法；梯度范数仍用原计算核。曾尝试 `torch._foreach_norm`，真实图对照发现模型／优化器／CRL 和曲线不一致，因此拒绝该版本，未用于续训。异常尝试目录和说明保留在 `speed-transition-20261212/`。有限性检查移到轮末，非有限值不会发布当轮 checkpoint，恢复仍从上一个有效轮次。

三种方法各使用真实 Train 前 1024 图／Val 前 128 图，连续三轮并在第 2–3 轮检查 SURE 的 SWA；旧版和新版的模型、优化器、调度器、SWA、CRL、随机状态、训练统计、验证指标／逐图预测全部精确一致。新版从第 1 轮 checkpoint 恢复后连续到第 3 轮也精确一致。这是可复算的短程数值证据，不能据此推断未来所有训练轮次都有形式化等价保证。

另外从真实 SURE-242 第 66 轮 checkpoint 恢复，对照完整第 67 轮 38,992 Train／3,901 Val，模型、SGD、CRL、随机状态、验证预测及指标精确一致。验证没有官方测试前向。

## 实测速度

| 实际第 67 轮对照 | 旧版 | 优化版 |
|---|---:|---:|
| Train 耗时（秒） | 52.1172 | 46.0116 |
| 训练期间整卡 GPU 利用率均值 | 85.592% | 94.527% |
| GPU 利用率中位数 | 90% | 95% |
| 500 ms 采样点数 | 103 | 91 |

按旧版／新版耗时计算吞吐提升 13.27%；按节省耗时／旧耗时计算，时间减少 11.71%。这是同一 checkpoint 的单轮配对实测，包含计时波动，没有混用早先不同温度／负载下的 80 秒日志。GPU 统计采样的是整卡，包含其他 GPU 进程，不能称训练进程独占利用率，也不保证持续 100%。

最终三轮子集温身后中位训练耗时的旧版／新版比值：CE 1.0983×、SURE 1.0737×、SURE-APR 1.1099×。小子集和单轮对照均不能替代完整训练实际总耗时。原先三种子 17.90 小时外推不再作为当前预算。

## 迁移与恢复

旧进程在源码冻结检查处结束，完整保存 SURE-242 第 66 轮。旧目录 `outputs/experiments/round29/run-v4/` 和执行源码快照全部保留；新目录为 `outputs/experiments/round29/run-v5-speed/`。新数据来源／数组哈希复核与 batch 128 smoke／SWA／恢复均通过，再迁移四个已有组合：CE-142 200 轮、CE-242 200 轮、SURE-142 200 轮、SURE-242 66 轮。只修改源码、显存冻结和执行元数据；实验语义逐字段比较，模型／SGD／SWA／CRL／随机状态原样保存并重新读取逐项验证。

已启动后台续训，启动 PID `223716`；进程记录 `process.json`，stdout／stderr 分别为 `training.stdout.log`／`training.stderr.log`。队列恢复 SURE-242，随后执行 APR-142／APR-242，不包含 342。启动成功不等于训练已完成；新鲜进度以日志、checkpoint、`summary.json` 为准。

```powershell
D:/Users/ld/anaconda3/envs/ece4450j/python.exe -u -m scripts.rounds.round29.run_noise_round29 train --dataset cifar10n --output D:/ece4450j-final-project/outputs/experiments/round29/run-v5-speed --resume
```

两数据集的结果统计改为 n=2、样本标准差 ddof=1、配对 t 区间 df=1，显式标为探索性，12 组全部完成后才能统一测试。Animal 仍缺官方原图，本次没有替代来源或运行 Animal。Round 29 新方法只检验 M1（SURE-APR）；SIRC-Norm 是 M2，不改变分类答案，本轮没有 M3 训练。

## 验证与证据

全套 373 项测试通过。新增缓存索引测试首次因 Windows memmap 未关闭导致临时目录清理失败，显式关闭测试映射后全套重跑通过；该失败未影响训练或模型数值。

[三方法精确对照与恢复](evidence/speed-verification.json) · [实际下一完整轮与 GPU 采样](evidence/formal-next-epoch.json) · [迁移来源记录](evidence/speed-migration.json)。本地保存的完整 checkpoint、旧源码、被拒绝尝试与 smoke 记录位于 `outputs/experiments/round29/speed-transition-20261212/` 及 `run-v5-speed/`；大产物按项目忽略规则保留在本机。
