# 第十七轮 SURE 配对受扰消融

本轮 SURE 为文献 baseline，受扰监督与正确性定向同图排序为项目的组合改进探索。已有模块及排序先例按来源引用，新增配对方式与完整增量消融属于本项目工作。完整组合未通过门槛，仅排序有小规模正向结果，最终主方法待完整规模验证。[已有按需辅助结果](../round14/README.md) · [模块来源和先例](../../research/sure-extensions-and-prior-art.md)

本轮按用户于 2026-11-29 批准的[固定计划](plan.md)完成 seed 142、242 的八组 60 轮预实验，共 16 次训练、960 epoch。新增组合候选为 SURE 加受扰分类监督和正确性定向同图排序。实测准确率保持与排序增量门槛未通过，完整训练筛选止于预实验。[B3 指标报告](b3/README.md)展示当前 Accuracy、ECE15、error-detection AUROC、完整风险—覆盖率曲线和高置信错误数，已执行筛选与区间见[原协议报告](results.md)。

## B3 指标结果

各列依次为干净／固定配对受扰。Accuracy、ECE15 和 AUROC 为两个种子平均，高置信错误为 MSP ≥ 0.99 的错误事件数，合计两种子，每视图共 7,802 次预测。

| 方法 | Accuracy ↑ | ECE15 ↓ | Error AUROC ↑ | 高置信错误数 |
| --- | ---: | ---: | ---: | ---: |
| SURE | 89.75% / 79.34% | 1.91% / 6.80% | 0.9110 / 0.8747 | 8 / 8 |
| SURE + 受扰 CE | 89.37% / 87.85% | 2.44% / 2.46% | 0.9095 / 0.8980 | 6 / 8 |
| SURE + 同图正确性排序 | 89.73% / 82.77% | 1.21% / 2.12% | 0.9085 / 0.8812 | 3 / 5 |
| SURE + 受扰 CE + 正确性定向同图排序 | 88.18% / 86.85% | 1.76% / 1.61% | 0.9094 / 0.8927 | 1 / 2 |

八组、高置信预测总数和完整曲线见[B3 全表](b3/README.md)，各 seed 的原始指标见[逐 seed 表](b3/metrics-per-seed.csv)。本轮配对受扰采用固定模拟变换，按干扰强度的已有准确率见[第十六轮 CIFAR-10-C 强度 1、3、5](../round16/b3/README.md#按干扰强度的准确率)。

## B3 复算与复现

本次从第十六、十七轮 91 个已完成评价及其独立审计读取保存的 logits。共复算 392 行指标、5,847,592 次预测事件，ECE15 用分箱总和、AUROC 用平均秩公式交叉核验。分类答案、错误标签、三个接受集合及完整风险曲线与保存数组一致。紧凑 CSV 和三幅图在两轮的 `b3/` 目录，本地完整曲线保存于 `outputs/experiments/round17/analysis/b3-metrics-20261129-final/`。[复算凭证](b3/summary.json) · [输入摘要](b3/input-bindings.json) · [发布绑定](b3/binding.json)

```powershell
python -X utf8 -B -m scripts.report_b3_metrics --output outputs/experiments/round17/analysis/b3-metrics-20261129-final --publish
```

同名已完成导出会核验来源和 manifest 后复用。298 项主测试、2 项既有补充测试、依赖检查和 88 行平均指标的独立复算通过。导出完整风险曲线的 5,847,592 个排名点与原数组逐项一致，首页及报告的 312 个显示数值核对通过。[本次交付核验](b3/verification.json)

首次图表导出的图例边缘发生裁切，修正后重新导出，初版 58 份文件按摘要保存在本地 `history/b3-metrics-20261129-layout/`。本次隔离审查工具返回参数解析错误，采用本地代码审查及独立指标核验。

## 已执行的固定筛选和消融

计时校准固定 Train 为 12,000 张，每类 1,200 张，保留完整近重复组，Validation 为 3,901 张。各方法按自身分类答案计算风险，M 为干净与配对受扰 risk@90 的平均值，每视图接受 3,511 张。表中为两个种子的等权平均。

| 方法 | M | 干净 accuracy | 受扰 accuracy |
| --- | ---: | ---: | ---: |
| SURE | 10.5597% | 89.7462% | 79.3386% |
| SURE + 受扰 CE | 6.8143% | 89.3745% | 87.8493% |
| SURE + 同图正确性排序 | 8.9291% | 89.7334% | 82.7736% |
| SURE + 受扰 CE + 正确性定向同图排序 | 7.5619% | 88.1825% | 86.8495% |

| 完整训练的固定筛选条件 | 实测两 seed 平均差 | 通过 |
| --- | ---: | --- |
| 组合−SURE M ≤ −0.20 pp | −2.9977 pp | 是 |
| 组合−SURE 干净 accuracy ≥ −0.30 pp | −1.5637 pp | 否 |
| 组合−受扰 CE M ≤ −0.10 pp | +0.7477 pp | 否 |

组合相对受扰 CE 的 M 差在 seed 142、242 分别为 +1.0823、+0.4130 pp，配对近重复组 bootstrap95 为 [+0.4272, +1.1250] pp。仅同图排序相对 SURE 的平均 M 差为 −1.6306 pp，区间为 [−1.9615, −1.2671] pp，干净准确率平均差为 −0.0128 pp。JSD、固定方向、跨图片排序相对受扰 CE 的 M 平均差依次为 +0.3774、+0.6195、+0.0570 pp。完整八组与各视图结果保存在[全指标表](evidence/metrics.csv)，受控增量区间见[配对区间表](evidence/paired-intervals.csv)。

10,000 次 bootstrap 在类别内重抽整组近重复图片，两个模型 seed 固定，方法与视图共享抽样，逐次重算整数接受预算。区间条件于两个 seed、固定配置及历史 Validation。工程筛选门槛仅用于决定是否扩大训练。

## 完成与核验

真实三轮 CIFAR 冒烟和连续／恢复逐位核验通过。16 次正式曲线累计 4.845 GPU 小时，开训校准估计为 5.048 小时。SURE、受扰 CE、同图排序和组合的单图平均延迟依次为 2.633、2.629、2.623、2.638 ms，batch 128 整批均值依次为 16.749、16.821、16.694、16.833 ms。计时边界为已解码 CPU 图像至 CPU 分类和 MSP 风险分数，延迟不参与筛选。[训练与有效配对](evidence/training.csv) · [成本](evidence/cost.csv)

逐图 logits、最终答案、错误、risk@80/90/95 接受集合、完整风险曲线、AURC 和高置信错误通过独立 NumPy 复算。重载 16 个模型的实际在线／SWA／最佳权重，4,096 次真实输入预测与保存 logits 逐位一致。BN 对照的 61 个可训练张量及 Train-only 重算后的整个 SWA 状态在两个 seed 均与 SURE 逐位一致，122 份历史封存源码摘要通过复核。[权重与随机流](evidence/verification.json) · [BN 对照](evidence/bn-controls.json) · [恢复凭证](evidence/recovery-audit.json) · [bootstrap 复核](evidence/bootstrap-audit.json)

初次报告导出在跨批大小的 MSP 分数检查处失败，最大实测差异为 4.8728841×10⁻⁶。新增逐请求入口按原批大小及图片顺序重放 24,768 次计时请求、49,152 次预测，分类答案与分数逐位一致，计时池的 576 个接受集合与 192 条错误风险曲线一致。原失败命令和未完成报告目录均保留。隔离代码审查工具启动返回参数解析错误，实际采用本地审查和自动核验。[seed 142 计时重放](evidence/pilot-cost-audit-142.json) · [seed 242 计时重放](evidence/pilot-cost-audit-242.json)

本轮结论范围为小规模历史数据比较。完整 200 epoch 的 ce／combined 训练及后续 CINIC、STL、CIFAR-C 统一评价由预实验门槛控制，本轮筛选未进入该阶段。[结果摘要](evidence/summary.json) · [发布字节绑定](report-binding.json)

294 项主测试、2 项既有精度补充测试及依赖检查通过。83 个 manifest 支持的完成阶段已追加到仓库登记，共 751 项，既有 668 项和 279 条恢复映射逐项保留，重复登记新增 0。交付复核再次从保存 logits 重算 16 个模型的 124,832 次预测、接受集合和完整风险曲线，并核对 32 行指标、65 行区间及报告表格的 64 个显示数值。小型证据逐字节核对，完整本地路径及 SHA-256 见[登记表](../runs.json)、[新增登记凭证](evidence/registration.json)和[交付复核凭证](evidence/repository-verification.json)。

本地产物位于 [experiment-20261129](../../../outputs/experiments/round17/runs/experiment-20261129)，阶段状态见 [status.json](../../../outputs/experiments/round17/runs/experiment-20261129/status.json)。日志、训练权重、恢复状态、原始预测和统计抽样保存于本地输出目录。

## 入口和复现

命令从项目根目录运行，使用已安装 torch/CUDA 的实验 Python 环境。

```powershell
python -B -m scripts.run_sure_round17 --output outputs/experiments/round17/runs/experiment-20261129 --stop-after pilot
python -B -m scripts.finish_sure_round17 --run outputs/experiments/round17/runs/experiment-20261129
python -B -m scripts.publish_sure_round17 --run outputs/experiments/round17/runs/experiment-20261129
python -B -m scripts.repository check --experiment round17 --verify-artifacts
```

第一个入口运行真实冒烟、校准与八组矩阵。第二个入口读取独立审计后的门槛，完成获准的完整训练、10,000 次近重复组统计、推理成本与报告。已有完成产物通过 manifest 核验后复用，中断训练使用相同配置的 `--resume`。

| 职责 | 入口 |
| --- | --- |
| 分组子集、SAM 损失、完整恢复 | [train_sure_round17.py](../../../scripts/train_sure_round17.py) |
| 各模型自己的最终答案和配对风险 | [evaluate_sure_round17.py](../../../scripts/evaluate_sure_round17.py) |
| 真标签、曲线、BN、logits 与接受集合独立复算 | [audit_sure_round17.py](../../../scripts/audit_sure_round17.py) |
| 实际权重、BN 状态、RNG 及逐位输入重放 | [verify_sure_round17.py](../../../scripts/verify_sure_round17.py) |
| 固定两种子、类别内整组配对 bootstrap | [analyze_sure_round17.py](../../../scripts/analyze_sure_round17.py) |
| CPU 图片至 CPU 分类与 MSP 分数计时 | [benchmark_sure_round17.py](../../../scripts/benchmark_sure_round17.py) |
| 实际批大小计时重放与计时池风险复算 | [audit_sure_round17_cost.py](../../../scripts/audit_sure_round17_cost.py) |
| 数值复核、证据表和图表导出 | [report_sure_round17.py](../../../scripts/report_sure_round17.py) |
| B3 指标复算、完整曲线与干扰强度展示 | [report_b3_metrics.py](../../../scripts/report_b3_metrics.py) |
| 小型证据复制与报告字节绑定 | [publish_sure_round17.py](../../../scripts/publish_sure_round17.py) |

SURE 与所用模块归属及先例见[调研记录](../../research/sure-extensions-and-prior-art.md)。实验结果采用历史数据比较范围。
