# Round 23：新增扰动泛化收尾协议

## 固定问题

回答两个问题：`pair` 在训练未用过的官方 CIFAR-10-C 扰动上是否仍优于 SURE；与更简单的受扰 CE 相比，排序机制是否值得保留。同时保留 `pair_asymmetric` 作为单向机制对照。

## 冻结对象

- 方法：SURE、受扰 CE、`pair`、`pair_asymmetric`；seed 142／242，共八份权重。
- 来源：Round 22 的 SURE、`pair`、`pair_asymmetric`，Round 17 的受扰 CE。八份权重的训练划分、初始状态、subset seed 和 60 轮预算逐项一致；选轮分别为 SURE 60/60，CE 59/56，`pair` 60/59，`pair_asymmetric` 59/47。
- 评价原图：第十八轮固定 2,000 张测试原图，每类 200 张，另测对应干净图。
- 新条件：官方 CIFAR-10-C 的 impulse noise、snow、contrast、pixelate，各取 severity 1／3／5，共 12 个条件。
- 精度：FP32，batch 128，CPU uint8 输入到 GPU FP32 推理再到 CPU logits。

## 指标与统计

- 主指标：12 个新受扰条件宏平均 risk@90，每条件接受 1,800 张，同分按固定原图 ID。
- 主要对照：`pair − SURE`；同时报告 `ce − SURE` 与 `pair_asymmetric − SURE`。
- 辅助指标：accuracy、ECE15、错误检测 AUROC、risk@80／90／95、完整风险覆盖率曲线；MSP≥0.95／0.99 的 H、E、E/H、E/N。
- 统计：2,000 次类别内近重复组配对 bootstrap，抽样 seed 20261203，同一次抽样复用于全部条件和方法。
- 案例：以 SURE 的 MSP≥0.95 错误为参照，统计类别纠正、置信度降低、候选高置信拒绝、候选高置信放行和新引入高置信错误。

## 预设保留门槛

候选相对 SURE 需同时满足：

1. 两 seed 的新受扰 risk@90 均不升，平均下降至少 0.20 pp，宏平均 95% 区间上界低于零；
2. 干净 accuracy 平均下降不超过 0.30 pp；
3. 新受扰 MSP≥0.95 的合计错误数不升，E/H 不升，且候选 H>0。

任一项失败即记录负结果。本轮不依据结果调整权重、margin、扰动强度或 checkpoint。

## 成本核验

从评价原图中按类固定 20 张，共 200 张，乘以干净加 12 个新条件得到 2,600 视图。合同为 CPU 已解码图像到 CPU 类别与 MSP。batch 1 和 batch 128 各预热 50 批，交错测 5 遍；报告均值、p95、吞吐、峰值显存和原图分层配对区间。

## 复现

先下载新增条件：

```powershell
python -m scripts.download_cifar10c --source-file data/cifar10-c/source.json --corruptions impulse_noise,snow,contrast,pixelate --output-name cifar10-c-extension
```

首次推理：

```powershell
python -m scripts.run_sure_round23 --output outputs/experiments/round23/runs/<新运行名>
```

从已保存预测恢复统计和计时：

```powershell
python -m scripts.run_sure_round23 --mode continue --source outputs/experiments/round23/runs/<推理运行名> --output outputs/experiments/round23/runs/<新运行名>
```
