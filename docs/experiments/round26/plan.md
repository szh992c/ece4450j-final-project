# Round 26：可调非对称排序预实验

## 研究问题

Round 22 的单向同图排序只在错误端更新，双向排序在正确端和错误端都更新。本轮把两者统一为

\[
\tilde{s}_+=\alpha s_+ + (1-\alpha)\,\mathrm{sg}(s_+),\quad
\mathcal L=\max(0,m-\tilde{s}_+ + s_-)
\]

并在两条路线中分别检验 α=0.25 是否保留单向机制的部分优势，同时降低错误端被过度压低的风险：

1. **同图 pair 路线**：α 作用于 clean/augmented 同图排序；SURE 原始 CRL 保持不变。
2. **原始 CRL 路线**：α 作用于 SURE 历史正确次数排序；不加入同图 pair。

α 只改变反向传播路径，不改变前向损失值，也不增加推理计算。

## 固定矩阵

公共参照复用 Round 22 冻结的 `sure`、`pair`、`pair_asymmetric` 两 seed 权重。Round 26 新训练 10 次：

| 路线 | 变体 | 关键设置 |
| --- | --- | --- |
| 同图 pair | `pair_alpha025` | α=0.25，λ=0.5 |
| 同图 pair | `pair_bidir_downweight` | α=1，λ=0.3125，检查总排序梯度强度 |
| 原始 CRL | `crl_oneway` | α=0，λ=0.5 |
| 原始 CRL | `crl_alpha025` | α=0.25，λ=0.5 |
| 原始 CRL | `crl_bidir_downweight` | α=1，λ=0.3125，检查总排序梯度强度 |

每组训练 seed 142、242。训练复用 Round 17/22 机制：12,000 Train、3,901 Validation、60 轮、batch 128、SAM、Mixup、SWA 37–60。新增训练不修改数据划分、批次顺序、增强流或初始化。原始 CRL 路线不做 augmented forward；同图 pair 路线保持 Round 22 的 augmented forward 设置。

## 评价

每个方法使用自身 MSP 作为风险分数。先评价 Validation clean/augmented；risk@90 接受 `ceil(0.9N)=3,511` 张。再在 Round 18 固定 2,000 张原图上评价两组 12 个官方 CIFAR-10-C 条件：原始 Gaussian noise、Motion blur、Fog、JPEG compression，以及 Round 23 新增 impulse noise、snow、contrast、pixelate，各 severity 1/3/5。历史条件只作配对诊断，不用于模型选择。

主要比较：

- `pair_alpha025` 相对 `pair_bidir_downweight`；
- `crl_alpha025` 相对 `crl_bidir_downweight`。

同时报告相对 `sure`、Round 22 `pair` 和 `pair_asymmetric` 的完整表。指标包括 accuracy、risk@90、AUROC、ECE15、风险覆盖率、MSP≥0.95/0.99 的 H、E、E/H 和接受集高置信错误。统计采用 2,000 次类别内近重复组配对 bootstrap，种子 `20261203`；同一次抽样复用于全部方法、条件和模型 seed。

## 继续门槛

候选 α=0.25 相对本路线 α=1 降权对照须同时满足：

1. 两 seed 受扰 risk@90 均不升，平均降低至少 0.20 pp，95% 区间上界小于零；
2. 两 seed 平均干净 accuracy 下降不超过 0.30 pp；
3. 两 seed 合计 MSP≥0.95 的错误数 E 和错误率 E/H 均不升。

门槛不通过时如实记录方向或负结果，不扫描新的 α。

## 执行与交付

预检先运行 Round 26 损失梯度测试、真实 CIFAR smoke、两条路线 smoke 和精确断点恢复。正式训练入口：

```powershell
python -m scripts.rounds.round26.run_sure_round26 --run-name pilot-alpha025-v1 --mode all
```

训练与评价分离为独立阶段，避免评价源改动影响训练源封存。评价入口：

```powershell
python -m scripts.rounds.round26.evaluate_sure_round26 --run outputs/experiments/round26/runs/pilot-alpha025-v1 --output outputs/experiments/round26/analysis/<new-name>
```

交付固定协议、10 份新权重、逐图预测、统计区间、梯度诊断、GPU 成本和中文报告，并更新实验导航、登记与 CHANGELOG。
