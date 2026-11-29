# 第十六轮 SURE 单模型分类风险

SURE 在项目中定位为文献 baseline，原训练算法贡献归论文作者。本轮记录本项目的配方适配、五种子训练及对照评价。已有项目方案 C25-A 的收益有限，最终主方法待进一步验证，后续组合改进及消融见第十七轮。[SURE 原论文](https://arxiv.org/html/2403.00543) · [按需辅助结果](../round14/README.md) · [组合探索](../round17/README.md)

[固定实验计划](plan.md) · [执行入口](../../../scripts/run_sure_round16.py) · [独立复算](../../../scripts/audit_sure_round16.py)

## B3 指标展示

按用户选定的 B3 指标，[五种子 B3 报告](b3/README.md)展示 Accuracy、分类 MSP 的 ECE15、error-detection AUROC、完整风险—覆盖率曲线及 MSP ≥ 0.99 的高置信错误数。包含 CIFAR-10、CINIC valid、STL 的干净／配对受扰结果及四类 CIFAR-10-C 干扰强度 1、3、5 的准确率。

历史 CIFAR-10 干净图像上，MSP、C25-A、三成员集成和 SURE 的平均 Accuracy 为 94.73%、94.73%、95.55%、95.80%，ECE15 为 3.04%、3.04%、1.05%、0.94%，AUROC 为 0.9274、0.9314、0.9431、0.9494。五种子各评价 10,000 张图，高置信错误合计 476、476、180、17 次，对应高置信预测合计 42,952、42,952、40,913、29,189 次。[逐 seed 指标](b3/metrics-per-seed.csv) · [均值与整数事件数](b3/metrics-mean.csv)

新指标由保存 logits 追加复算，C25-A 使用主模型分类概率和冻结风险分数，官方受扰视图每条件计一次。298 项主测试、2 项既有补充测试、依赖检查及平均指标／完整曲线独立复算通过。[复算及来源绑定](b3/summary.json) · [发布绑定](b3/binding.json) · [交付核验](b3/verification.json)。下文记录原实验的固定 M 筛选与统计结果。

## 原固定筛选与统计

**五个 SURE 单模型各完成 200 轮训练。** 在三个有干净和配对受扰视图的历史数据集上，SURE 的五种子平均 M 均低于普通 MSP、C25-A 和三成员集成。开发筛选中，SURE 相对 MSP 的 M 在 seed 142、242 分别降低 3.7493、3.6323 个百分点，干净准确率分别提高 3.8090、3.2928 个百分点，满足两个扩展条件。

| 历史数据集 | 原图数 | MSP M | C25-A M | 三成员集成 M | SURE M | SURE−MSP（pp） | 配对 bootstrap 95%（pp） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CIFAR-10 | 10,000 | 6.23% | 5.94% | 5.37% | 4.72% | −1.50 | [−1.83, −1.17] |
| CINIC valid | 65,897 | 31.13% | 30.46% | 29.22% | 28.26% | −2.87 | [−3.29, −2.44] |
| STL | 7,172 | 20.02% | 19.39% | 18.61% | 17.80% | −2.22 | [−2.80, −1.64] |

三个域中，每个 seed 的 SURE−MSP M 均低于零。仅看扩展的三个 seed，平均降幅依次为 1.36、2.54、1.99 个百分点。区间使用 10,000 次配对重抽样，同时抽取种子和类别内近重复组，并在每次抽样中重新计算接受集合。[逐 seed 差值、t 区间和配对区间](evidence/paired-intervals.csv)

干净 CINIC valid 上，准确率从 MSP 的 68.48% 升到 SURE 的 71.39%。五种子各预测一次，共 329,485 次预测事件。其中 MSP ≥ 0.99 的预测从 184,664 次降到 84,997 次，对应错误从 23,145 次降到 2,797 次。CIFAR-10-C 中，SURE 相对 MSP 在 12 个条件中的 10 个降低了五种子平均 risk@90。高斯噪声强度 1 和 3 则分别提高 0.23 和 1.35 个百分点。[各视图准确率、risk@80/90/95、AURC、高置信预测与错误数](evidence/metrics.csv)

五次训练曲线内的各轮耗时合计 16.72 小时。推理在同一台 RTX 5070 Ti Laptop GPU 上交错计时，五种子共 30,960 个请求。SURE、MSP、C25-A、三成员集成的平均单图延迟依次为 15.62、14.80、21.21、42.12 ms，batch 128 的整批平均耗时依次为 23.15、23.37、67.01、60.76 ms。[逐 seed 平均延迟、P95 和吞吐量](evidence/cost.csv)

小型证据的复核与导出入口为 `python -m scripts.report_sure_round16 --run outputs/experiments/round16/runs/comparison-20261126`。该命令校验逐图审计与评价摘要的绑定，从保存的 bootstrap 抽样结果复算比较区间，从逐请求计时复算成本。完整运行报告位于本地 `outputs/experiments/round16/runs/comparison-20261126/results.md`。

本轮在第十五轮固定的 CINIC selection 上做开发筛选。每个种子使用同一组 33,710 张原图及其固定配对受扰视图。每个视图按误差分数接受前 `ceil(coverage × N)` 张图，用该方法实际输出的类别与真标签计算风险。两组种子复用同一批图像。

## 开发集参照

两种子等权平均，准确率、风险和 AURC 均为百分数。视图内 `risk@90` 分母为 30,339。高置信错误是本方法的分类 MSP ≥ 0.99 且预测错误的事件数，表中合计两种子。

| 方法 | 视图 | Accuracy ↑ | Risk@80 ↓ | Risk@90 ↓ | Risk@95 ↓ | AURC ↓ | 高置信错误 | M ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 + MSP | 干净 | 68.17 | 23.29 | 27.54 | 29.64 | 13.85 | 5,046 | 31.46 |
| ResNet-18 + MSP | 受扰 | 60.84 | 31.45 | 35.37 | 37.24 | 19.23 | 5,337 | |
| C25-A | 干净 | 68.17 | 22.62 | 26.75 | 29.19 | 13.57 | 5,046 | 30.70 |
| C25-A | 受扰 | 60.84 | 30.51 | 34.64 | 36.89 | 18.91 | 5,337 | |
| 三成员 Deep Ensemble | 干净 | 70.42 | 20.78 | 25.05 | 27.25 | 11.54 | 2,466 | 28.97 |
| 三成员 Deep Ensemble | 受扰 | 63.08 | 28.90 | 32.89 | 34.83 | 16.73 | 2,440 | |

三成员集成先逐成员计算 softmax，再平均概率，以平均概率的最大项作为最终类别。相对同种子单模型，集成的干净准确率平均高 2.25 个百分点，受扰高 2.24 个百分点，M 低 2.49 个百分点。两种子及两视图共复算 1,071,984 次接受事件，含三个方法及三个覆盖率。同一预测可在多个覆盖率的接受集合中出现。逐图复算凭证保存在本地 `outputs/experiments/round16/audits/baseline-recalculation-20261126/selection/`。

## 训练配方与来源

论文用 CIFAR-10、ResNet-18 报告错误预测表现，CIFAR-10 的 RegMixup 与 CRL 损失系数均为 0.5。项目采用作者脚本的 SAM + SWA 组合、余弦头与 Beta(10,10) 的 Mixup。项目普通模型使用一次 CE 前向反向、普通 SGD、200 轮余弦调度和带偏置的线性分类头。SURE 每个批次执行两个 SAM 步骤，各用原图与独立 Mixup 样本前向，完成后按第一步原图预测更新累计正确次数。第 121–200 轮用 SWA 权重在增强 Train 上重算 BatchNorm，再在干净 Validation 上做选择。[论文](https://arxiv.org/html/2403.00543) · [作者 CIFAR-10 配方](https://github.com/Intellindust-AI-Lab/SURE/blob/5ce0193bc93e73b1c7f1f53aeda8854e997011e2/run/CIFAR10/resnet18.sh#L153) · [作者训练实现](https://github.com/Intellindust-AI-Lab/SURE/blob/5ce0193bc93e73b1c7f1f53aeda8854e997011e2/train.py#L82) · [作者调度实现](https://github.com/Intellindust-AI-Lab/SURE/blob/5ce0193bc93e73b1c7f1f53aeda8854e997011e2/main.py#L69)

项目复用近重复组隔离的 38,992 张 Train、3,901 张 Validation、同种子初始化、十类 CIFAR 主干和 `[-1,1]` 输入。保留尾批，按计划训练 200 轮。作者 CIFAR 加载器使用自己的通道均值与标准差并丢弃尾批，其训练循环还包含额外一轮。真实输入冒烟在 1,024 张 Train 及 256 张 Validation 子集运行三轮，其中两轮执行 SWA。连续和断点恢复的 367 个模型张量及 Validation logits 逐项相同。[作者加载器](https://github.com/Intellindust-AI-Lab/SURE/blob/5ce0193bc93e73b1c7f1f53aeda8854e997011e2/data/dataset.py#L40) · [作者训练循环](https://github.com/Intellindust-AI-Lab/SURE/blob/5ce0193bc93e73b1c7f1f53aeda8854e997011e2/main.py#L66)

## 执行与产物

仓库管理通过 `python -m scripts.repository list` 查看实验，`python -m scripts.repository check --experiment round16 --verify-artifacts` 核验本轮登记。213 个完成阶段已追加到[全仓库登记](../runs.json)，总数为 668，既有 455 项及 279 条历史映射逐项保留。实际登记、重复执行和重构后的验证见[登记凭证](evidence/registration.json)、[仓库核验](evidence/repository-verification.json)及[维护指南](../../guides/maintenance.md)。

使用项目的 `ece4450j` CUDA Python。串行入口读取现有训练目录，有完整恢复点时续训，并检查独立审计后才执行门槛。已完成阶段可复用。运行前确认同一训练目录没有正在执行的任务。

```powershell
python -m scripts.run_sure_round16 --output outputs/experiments/round16/runs/comparison-20261126
```

- `runs/training-20261125/seed-*/` 保存配置、训练和验证 ID 及标签、训练曲线、可恢复权重、最佳权重、最终在线及 SWA 权重、验证 logits。
- `runs/comparison-20261126/` 保存阶段状态、各次子进程日志、四种方法的逐图预测与接受集合、独立复算、门槛及成本请求。门槛通过后才生成后三个种子及五组历史评价和近重复组 bootstrap。
- `history/dispatch-20261126/` 保存本次原进程恢复及串行调度的启动凭证。先前 seed 142 已输出 19 轮记录，恢复点位于第 10 轮。恢复时保留了较新的中断前记录。

开发筛选以同种子 MSP 为参照，要求两种子平均 M 至少降低 0.20 个百分点，且干净准确率平均下降至多 0.10 个百分点。筛选结果保存在 `screening/gate.json`，逐种子指标保存在 `screening/development-metrics.csv`。本轮 CINIC 和 STL 均属历史数据比较。推理计时使用同一批 CPU 图像，保留 batch 1 和 128 的分类与风险输出、延迟和请求顺序。
