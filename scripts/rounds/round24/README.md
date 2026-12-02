# Round 24 代码导航

从仓库根目录执行；原模块保留以兼容历史源码摘要和导入路径。

[实验协议与结果](../../../docs/experiments/round24/README.md)

## 命令入口

| 新入口 | 原脚本 |
| --- | --- |
| `python -m scripts.rounds.round24.analyze_round24_fixed_scores` | [analyze_round24_fixed_scores.py](../../analyze_round24_fixed_scores.py) |
| `python -m scripts.rounds.round24.benchmark_round24_fixed_scores` | [benchmark_round24_fixed_scores.py](../../benchmark_round24_fixed_scores.py) |
| `python -m scripts.rounds.round24.update_presentation_round24_cost` | [update_presentation_round24_cost.py](../../update_presentation_round24_cost.py) |

## 源码

- [round24_cost.py](../../../src/round24_cost.py)
- [round24_fixed_scores.py](../../../src/round24_fixed_scores.py)

## 测试

- [test_round24_cost.py](../../../tests/test_round24_cost.py)
- [test_round24_fixed_scores.py](../../../tests/test_round24_fixed_scores.py)

此索引按文件名识别轮次；共享模块与未带轮次的文件以实验文档为准。
