# 第十四轮复核与复现

本报告仅在来源、训练、拟合、评分、统计与成本六份独立审计通过并绑定原摘要后生成。

| 审计 | 绑定证据 |
| --- | --- |
| sources | [sources-audit.json](evidence/sources-audit.json) |
| training | [training-audit.json](evidence/training-audit.json) |
| fit | [fit-audit.json](evidence/fit-audit.json) |
| evaluation | [evaluation-audit.json](evidence/evaluation-audit.json) |
| statistics | [statistics-audit.json](evidence/statistics-audit.json) |
| cost | [cost-audit.json](evidence/cost-audit.json) |

本轮复核采用主线程代码审查、核心回归、原始来源与产物重建、独立公式复算及真实输入重放。未完成隔离子agent代码评审；早期工具调用失败保留在本地history。

技术故障恢复保留完整组／条件；未完成目录使用PowerShell原生命令归history，移动前检查解析绝对路径，移动后逐文件核对数量、大小和SHA-256。不根据成绩换seed、删除退化组、重校准确认域或更改判定门槛。

完整接续入口：

```powershell
python -X utf8 -u -m scripts.continue_pipeline_round14 --sources outputs/experiments/round14/runs/sources-20261121 --training outputs/experiments/round14/runs/pipelines-20261121 --output outputs/experiments/round14/runs/continuation-20261121
```

完整权重／预测和抽样需要本地产物；公开表和摘要可直接核对。[结果](results.md) · [计划](plan.md)
