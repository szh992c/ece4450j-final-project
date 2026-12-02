# 第 23 轮：新增扰动泛化收尾

[固定协议与复现](plan.md)。本轮冻结 SURE、受扰 CE、`pair` 和 `pair_asymmetric` 八份权重，评价训练未使用的官方 impulse noise、snow、contrast、pixelate，各取 severity 1／3／5。

正式运行目录为 `outputs/experiments/round23/runs/generalization-20261202-v9-continue/`。首次推理运行 `generalization-20261202-v1` 已封存；v2–v8 是统计、案例与计时恢复中的失败尝试，全部保留为调试证据，不作为结果来源。v9 从 v1 的逐图 logits 恢复统计并完成计时。

主要结果：`pair` 相对 SURE 的 12 条件宏平均 risk@90 改善 1.023 pp，95% 区间 [−1.282, −0.759] pp，两 seed 均改善；但干净 accuracy 从 89.525% 降到 88.825%，下降 0.70 pp，未通过 0.30 pp 保留门槛。受扰 CE 的 risk@90 改善更强（7.118 pp，区间 [−7.553, −0.699] pp），干净 accuracy 下降 0.55 pp，也未通过同一门槛。`pair_asymmetric` 两 seed 方向相反，宏平均差 0.056 pp，区间跨零。[结果](results.md)。

推理成本在 2,600 个新条件视图中实测：batch 1 均值约 3.01–3.21 ms，batch 128 吞吐约 7,030–7,178 img/s，四组峰值分配显存均为 0.483 GiB。成本区间只反映本机测量不确定性。

运行登记：v9 产物 manifest 和全部所列文件核验通过，796 行总记录，历史 795 行与 279 条恢复映射保留。[凭证](registration.json)。
