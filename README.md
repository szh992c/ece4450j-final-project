# ECE4450J Final Project

本项目研究图像分类器在 CIFAR-10 图像受扰时，能否识别自己的错误并拒绝低可靠性的预测。课程 B3 的主实验比较单个 ResNet-18 的最大 softmax 概率（MSP）与由 seed 42、43、44 组成的 Deep Ensemble。固定分类答案的对照进一步测量了集成评分本身的收益。

| B3 方法 | 受扰准确率 | 错误检测 AUROC | ECE15 | risk@90 |
| --- | ---: | ---: | ---: | ---: |
| seed 42，单模型 MSP | 72.3792% | 0.82395 | 18.6442% | 23.8611% |
| 固定 seed 42 答案，三成员评分 | 72.3792% | 0.84774 | 11.9290% | 23.1435% |
| 三成员集成分类与评分 | 73.4475% | 0.83328 | 13.0374% | 22.8222% |

以上为 12 个历史 CIFAR-10-C 条件的等权平均。risk@90 是每个条件保留最低风险的 90% 预测后，接受集合中的错误率。固定答案后，集成评分新拦住 583 个单模型置信度 ≥0.95 的错误事件，新放行 7 个。 [固定答案对照](docs/experiments/b3-ensemble/fixed-answer.md) · [成员数扩展](docs/experiments/b3-ensemble/member-scaling.md)

SURE 是文献基线。项目另行测试同图排序、受扰监督和 early-exit。Round 24 在四类补充扰动上固定 SURE 答案，受扰 CE 辅助评分把 risk@90 从 29.5463% 降到 27.9630%，每张图需要第二次主干前向。 [研究与交付状态](docs/project-status.md) · [全部实验](docs/experiments/README.md)

Round 25 另外探索了小型 Looped CNN：同一模块循环两次的独立头受扰 accuracy 只提高 0.0396 pp，区间跨零，且干净 accuracy 和真实时延劣化，预设扩大训练门槛未通过。 [结构探索结果](docs/experiments/round25/results.md)

## 仓库结构与实验导航

| 目录 | 内容 |
| --- | --- |
| [scripts/rounds/](scripts/rounds/README.md) | Round 01–25 子目录，每轮提供命令入口和相关代码、测试及报告链接 |
| [docs/experiments/](docs/experiments/README.md) | 按实验分组的协议、结果、分析和运行登记；B3 主实验单独列出 |
| [src/](src/README.md) · [scripts/](scripts/README.md) · `tests/` | 原始实现、命令和自动化测试；共享模块也在这里 |
| [docs/course/](docs/course/README.md) | 课程报告、演示、AI 使用声明和复现清单 |
| `data/` · `outputs/` | 本地数据、模型权重及实验产物；大文件不随 Git 仓库分发 |

例如，从仓库根目录查看 Round 25 入口参数：

```powershell
python -m scripts.rounds.round25.run_loop_cnn_round25 --help
```

各轮的新入口调用 `scripts/` 中的原模块；原命令、导入路径及历史产物的源码摘要保持兼容。轮次索引主要按文件名整理，共享模块或名称中没有轮次的文件请参照对应实验文档。完整训练和评估还需要对应的数据、权重及环境。

## 开始使用

先按[环境指南](docs/guides/environment.md)安装依赖。下列命令从仓库根目录运行。

```powershell
python -m scripts.repository list
python -m scripts.repository check --metadata-only
python -m unittest discover -s tests -p "test*.py"
```

拿到本地实验产物后，可以用 `python -m scripts.repository check --experiment round24 --verify-artifacts` 核验该轮登记和文件摘要。完整数据、权重、预测与计时保存在本地，复现依赖见[运行指南](docs/guides/running.md)。

| 需要什么 | 入口 |
| --- | --- |
| 课程材料与演示 | [课程交付](docs/course/README.md) · [演示材料](docs/presentations/current-method-20261120/README.md) |
| 训练、评估与回放命令 | [脚本导航](scripts/README.md) · [源码导航](src/README.md) |
| 实验协议、结果和本地运行 | [实验索引](docs/experiments/README.md) · [运行登记](docs/experiments/runs.json) |
| 目录、归档和发布 | [维护指南](docs/guides/maintenance.md) · [归档记录](docs/experiments/shared/history/maintenance-20261202/README.md) |
| 研究、文献与审计 | [文档索引](docs/README.md) |
