# Round 15 代码导航

从仓库根目录执行；原模块保留以兼容历史源码摘要和导入路径。

[实验协议与结果](../../../docs/experiments/round15/README.md)

## 命令入口

| 新入口 | 原脚本 |
| --- | --- |
| `python -m scripts.rounds.round15.analyze_pipeline_round15` | [analyze_pipeline_round15.py](../../analyze_pipeline_round15.py) |
| `python -m scripts.rounds.round15.audit_cost_round15` | [audit_cost_round15.py](../../audit_cost_round15.py) |
| `python -m scripts.rounds.round15.audit_pipeline_round15` | [audit_pipeline_round15.py](../../audit_pipeline_round15.py) |
| `python -m scripts.rounds.round15.benchmark_pipeline_round15` | [benchmark_pipeline_round15.py](../../benchmark_pipeline_round15.py) |
| `python -m scripts.rounds.round15.evaluate_pipeline_round15` | [evaluate_pipeline_round15.py](../../evaluate_pipeline_round15.py) |
| `python -m scripts.rounds.round15.fit_pipeline_round15` | [fit_pipeline_round15.py](../../fit_pipeline_round15.py) |
| `python -m scripts.rounds.round15.prepare_sources_round15` | [prepare_sources_round15.py](../../prepare_sources_round15.py) |
| `python -m scripts.rounds.round15.report_pipeline_round15` | [report_pipeline_round15.py](../../report_pipeline_round15.py) |
| `python -m scripts.rounds.round15.run_pipeline_round15` | [run_pipeline_round15.py](../../run_pipeline_round15.py) |
| `python -m scripts.rounds.round15.select_pipeline_round15` | [select_pipeline_round15.py](../../select_pipeline_round15.py) |
| `python -m scripts.rounds.round15.smoke_pipeline_round15` | [smoke_pipeline_round15.py](../../smoke_pipeline_round15.py) |
| `python -m scripts.rounds.round15.train_member_round15` | [train_member_round15.py](../../train_member_round15.py) |
| `python -m scripts.rounds.round15.train_pipeline_round15` | [train_pipeline_round15.py](../../train_pipeline_round15.py) |
| `python -m scripts.rounds.round15.verify_round15_delivery` | [verify_round15_delivery.py](../../verify_round15_delivery.py) |

## 源码

- [round15_data.py](../../../src/round15_data.py)
- [round15_delivery.py](../../../src/round15_delivery.py)
- [round15_execution.py](../../../src/round15_execution.py)
- [round15_metrics.py](../../../src/round15_metrics.py)
- [round15_reliability.py](../../../src/round15_reliability.py)
- [round15_runtime.py](../../../src/round15_runtime.py)
- [round15_statistics.py](../../../src/round15_statistics.py)
- [round15_timing.py](../../../src/round15_timing.py)
- [round15_training.py](../../../src/round15_training.py)

## 测试

- [test_round15_pipeline.py](../../../tests/test_round15_pipeline.py)

此索引按文件名识别轮次；共享模块与未带轮次的文件以实验文档为准。
