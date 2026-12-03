# Round 26：可调非对称排序

## 结论

α=0.25 没有通过继续门槛。在受扰开发集上，同图路线 `pair_alpha025` 相对匹配梯度强度的双向降权对照两个 seed 都升高 0.292 pp（95% 区间跨零），高置信错误也劣化；原始 CRL 路线的 `crl_alpha025` 平均只降 0.050 pp，区间跨零，且两 seed 方向相反。两条路线的干净准确率都通过保留检查，但质量条件失败，因此不继续扫描 α。

## 主要结果

| 比较路线 | 受扰开发 risk@90 差 | 95% 区间 | 结论 |
| --- | ---: | ---: | --- |
| `pair_alpha025` − `pair_bidir_downweight` | +0.292 pp | [−0.171, +0.728] pp | 未通过 |
| `crl_alpha025` − `crl_bidir_downweight` | −0.050 pp | [−0.711, +0.256] pp | 未通过 |

在原 12 个历史条件上，`pair_alpha025` 的宏平均差为 +0.782 pp（劣化），`crl_alpha025` 为 +0.111 pp；新增四类 12 条件上的宏平均差分别为 +0.139 和 +0.069 pp。高置信错误方面，`crl_alpha025` 相对降权对照改善，但同图路线劣化。完整表见 [结果](results.md)。

## 成本

新方法不改变模型结构，推理仍是一次主干前向。batch1 实测约 2.77–3.01 ms，batch128 吞吐约 7.0k–7.1k img/s，峰值分配显存 0.354 GiB。训练开销：同图路线约 1,265–1,386 s/次、峰值 2.013–2.015 GiB；原始 CRL 路线约 898–907 s/次、峰值约 1.452 GiB。

## 复现

训练与预检：

```powershell
python -m scripts.rounds.round26.run_sure_round26 --run-name pilot-alpha025-v1 --mode preflight
python -m scripts.rounds.round26.run_sure_round26 --run-name pilot-alpha025-v1 --mode train
```

评价与计时：

```powershell
python -m scripts.rounds.round26.evaluate_sure_round26 --run outputs/experiments/round26/runs/pilot-alpha025-v1 --output outputs/experiments/round26/analysis/<new-name>
```

协议和门槛见 [plan](plan.md)。v1 的历史区间索引审计记录在 [本地历史目录](../../../outputs/experiments/round26/history/maintenance-20261203/alpha025-v1-eval-v1/results.md)；大文件保留在本地，不随 Git 上传。
