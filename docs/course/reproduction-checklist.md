# 课程复现与提交清单

更新日期：2026-12-02。本清单区分“仓库可读证据”“完整本地复现”和“课程提交包”。不把原始 CIFAR 数据、权重、逐图预测或 ZIP 上传 Git；不声称课程平台已提交或已排练。

## 1. 环境与仓库健康检查

实验环境使用 Conda `ece4450j`；PDF 构建使用仓库根目录 `.venv`。安装入口见 [environment guide](../guides/environment.md) 和根目录 `requirements.txt`。仓库检查不替代数据训练或人工理解。

```powershell
python -m scripts.repository list
python -m scripts.repository check --metadata-only
D:/Users/ld/anaconda3/envs/ece4450j/python.exe -B -m unittest discover -s tests -p "test*.py"
```

当前交付前基线是 339 项 unittest 全部通过。重跑后必须记录实际时间、通过数量和失败；不要沿用旧输出当作新验证。

## 2. B3 主线与轻量分析复现

B3 主实验协议、完整训练和图片评估入口见 [B3 results](../experiments/b3-ensemble/results.md)。完整评估需要原工作区协议与三份成员权重；这些大文件只在本地复现包或原工作区。仓库内固定答案成员数扩展分析只读取已保存逐图概率，不需要 GPU 训练：

```powershell
python -m scripts.analyze_b3_member_scaling --bootstrap-repeats 2000 --bootstrap-seed 20261201
```

正式产物在 `outputs/experiments/b3-ensemble/analysis/b3-member-scaling-20261201-v1/`，对应报告为 [member-scaling](../experiments/b3-ensemble/member-scaling.md)。新目录拒绝覆盖；重跑使用新运行名。

## 3. 成本复现

B3 ensemble 成本见 [B3 results](../experiments/b3-ensemble/results.md)，来自 540 次同步调用，没有置信区间。Round 24 固定评分器成本复现入口：

```powershell
python -B -m scripts.benchmark_round24_fixed_scores --output outputs/experiments/round24/cost/<new-run> --mode all
```

该命令测量 SURE 与固定受扰交叉熵评分头的 GPU batch 1 成本；不得与 B3 三成员 CPU 输入到 CPU 分数计时混用。结果报告为 [cost-results](../experiments/round24/cost-results.md)。

## 4. Git 内外材料边界

随 Git 交付：源代码、测试、requirements、实验协议与关键报告、课程源稿、成品 PDF/PPTX、小型图表和 metrics 摘要。完整本地保存：原始 CIFAR／CIFAR-10-C、模型权重、逐图预测、bootstrap、原始计时、审计大文件和完整复现 ZIP。报告中的本地路径用于溯源，克隆仓库时这些产物可能不存在。

旧完整复现包位于本地 `outputs/_archive/course-packages/20261118-1632/reproduction-package.zip`，只代表 2026-11-18 打包版本；它不包含固定答案、成员数扩展、Round 24 成本或当前报告。不要把它当作当前最终包。

## 5. 课程成品核验

| 成品 | 检查内容 | 状态 |
| --- | --- | --- |
| `final-report.pdf` | 页数、B3 主线、历史诊断标注、数字与来源 | 已用 Poppler 检查 5 页并渲染审阅 |
| `ai-use-statement.pdf` | AI 用途、核验证据、未确认事项 | 已用 Poppler 检查 2 页并渲染审阅 |
| `presentation-final.pptx` / `presentation.pdf` | 11 页主讲、5 页隐藏问答、Round 24 成本 | 前次 PowerPoint／Poppler 检查通过；本轮未修改 PPT |
| `individual-contributions.pdf` | 不虚构分工，证据菜单和待填项 | 本轮源稿更新后需重建并渲染检查 |
| `rehearsal-log.md` | 只记录真实排练，当前为空 | 无排练记录 |

## 6. 提交前最后核对

1. 确认 Final Report、AI-use Statement、个人贡献表与当前 PPT 关键数字一致。
2. 重跑 repository check、unittest，记录实际输出。
3. 确认 `deliverables/manifest.json` 中每个修改成品的 SHA-256 和大小已更新。
4. 团队填写真实贡献、人工核验和排练记录；不能由 AI 代填。
5. 核对课程平台要求并在实际提交后另行记录证据。Canvas 状态本轮按用户要求不核验。
