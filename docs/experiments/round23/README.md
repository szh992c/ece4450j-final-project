# 第 23 轮：新增扰动泛化收尾

[固定协议与复现](plan.md)。本轮冻结 SURE、受扰 CE、`pair` 和 `pair_asymmetric` 八份权重，评价训练未使用的官方 impulse noise、snow、contrast、pixelate，各取 severity 1／3／5。

正式运行目录为 `outputs/experiments/round23/runs/generalization-20261202-v9-continue/`。v9 从同级 `generalization-20261202-v1` 的逐图 logits 恢复统计并完成计时。现存的六个失败续跑位于该轮的 `history/maintenance-20261202/`。 [归档凭证](../shared/history/maintenance-20261202/README.md)

双向排序 `pair` 相对 SURE 的 12 条件宏平均 risk@90 降低 1.023 pp，95% 区间 [−1.282, −0.759] pp。受扰 CE 降低 7.118 pp，区间 [−7.553, −6.699] pp。两者的干净准确率分别下降 0.70 和 0.55 pp，均超过 0.30 pp 保留门槛。`pair_asymmetric` 两 seed 方向相反，宏平均差为 −0.056 pp，区间跨零。 [结果](results.md)

推理成本在 2,600 个新条件视图中实测：batch 1 均值约 3.01–3.21 ms，batch 128 吞吐约 7,030–7,178 img/s，四组峰值分配显存均为 0.483 GiB。成本区间只反映本机测量不确定性。

运行登记：v9 产物 manifest 和全部所列文件核验通过，796 行总记录，历史 795 行与 279 条恢复映射保留。[凭证](registration.json)。
