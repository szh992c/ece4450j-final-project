# 文献研究与下一步

本目录保存按研究问题组织的文献核查和实验建议。研究笔记记录当时的证据与判断，不等于后续实验已经成功；已执行结果以[实验索引](../experiments/README.md)和各轮结果为准。论文原文目录见[references](../references/README.md)。

| 问题 | 研究入口 | 与当前实验的关系 |
| --- | --- | --- |
| SURE 能如何改进、哪些模块已有先例 | [改进候选与先例核查](sure-extensions-and-prior-art.md) | 第十七轮两种子八组消融完成，组合相对受扰 CE 的 M 增加 0.7477 pp，完整训练筛选未通过 |
| 简历效果如何、优先尝试什么 | [效果评估与下一步方法](resume-effectiveness-and-next-methods.md) | 2026-11-25 的历史建议；其中 SURE 已完成第十六轮五种子比较 |
| 现有 early-exit 是否值得继续 | [第十四轮之后的评估](early-exit-round14-assessment.md) | 总结第七至十轮证据与后续候选；不是新的确认实验 |
| 提前退出及低成本识错的先例 | [early-exit 原文与代码核查](early-exit-and-low-cost-rm.md) | 涉及真实退出、路由与成本的相关工作 |
| 剪枝、出口训练与选择性风险 | [剪枝与选择性质量](pruning-and-selective-quality.md) | 2026-11-17 阶段建议，历史上下文以文中链接为准 |
| 置信度头是否有效 | [置信度头与相关工作](confidence-heads-and-related-work.md) | 研究建议后续在[第五轮](../experiments/round05/results.md)和[第六轮](../experiments/round06/results.md)中测试 |
| 识错模型的计算成本与创新边界 | [成本与先例](rm-cost-and-prior-art.md) | 早期方法成本补测和论文对照；不代表后续 C25 的成本 |
| 原始可靠性基线如何选 | [基线选择](reliability-baselines.md) | 2026-11-14 的早期建议；已完成对照见[基线结果](../experiments/baseline/results.md) |

后续比较应先核对数据是否已用于选模、方法是否改变分类答案，以及预训练数据与评估数据可能的重叠。当前进度从[项目状态](../project-status.md)进入。
