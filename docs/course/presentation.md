# 课程 presentation：B3 集成识错与 SURE 诊断

2026-12-02。对应[中文版 PPTX](deliverables/presentation-final.pptx)第 1–11 页。第 12–16 页隐藏供问答。当前版以 B3 三成员集成为课程主实验，以 SURE 固定答案评分和 Round 21–24 作为诊断边界。历史 CIFAR-10-C 和新增扰动均按固定模型配对诊断解释。

1. **题目与目标。** 用当前实验回答课程问题：同一个分类答案换一套风险评分，能否更少放过错误。主实验是 B3 三成员集成，SURE 作为文献基线和诊断线。

2. **评价框架。** risk@90 表示每个条件接受风险最低的 90% 预测后，接受集合里的错误率。主指标是 12 个历史 CIFAR-10-C 条件的等权平均。

3. **协议。** 三个成员都是 CIFAR-10 ResNet-18，独立初始化 seed 42、43、44，每成员训练 200 轮。固定答案对照保留 seed 42 的类别，另外两名成员只给这个答案评分。

4. **主结果。** 单模型 MSP、固定答案集成评分和完整三成员集成的受扰 risk@90 分别是 23.8611%、23.1435% 和 22.8222%。固定答案不改变分类准确率，却降低接受风险和校准误差。

5. **固定答案分析。** B 相对 A 的受扰 risk@90 观测差为 −0.7225 pp，95% 区间 [−0.8241, −0.6203] pp。B 新拦住 583 个高置信错误，新放行 7 个。

6. **成员数扩展。** 三名主模型平均后，第二名成员使 risk@90 平均下降 0.6605 pp，第三名成员再下降 0.2001 pp。收益变小但方向仍为正向。

7. **机制诊断。** 至少一名成员分歧的错误事件中，三成员拦住 14.12%；三成员一致选错时只拦住 0.37%。这说明集成的增量主要来自已有分歧。

8. **Round 23。** 新增扰动上，受扰 CE 和 pair 都降低 risk@90，但干净 accuracy 下降超过 0.30 pp 的保留门槛。pair_asymmetric 区间跨零。

9. **Round 24。** 固定 SURE 答案并用外部 CE 评分，risk@90 从 29.5463% 降到 27.9630%，观测差 −1.5833 pp。分类答案不变，但每张图需要第二次主干前向。

10. **Round 21／22。** C40 early-exit 质量检查通过，但真实 batch 1 更慢；pair_asymmetric 相对 pair 平均上升 1.5950 pp。两者均未通过预设门槛。

11. **结论。** 集成是课程主结果；SURE 的外部评分和训练改法提供诊断价值，但有成本或干净准确率代价。当前证据不再支持继续 early-exit 和单向排序。

第 12–16 页隐藏供问答：实验设置、B3 完整指标、Round 21／22 细节、Round 23 高置信与成本、Round 24 固定答案评分及其 GPU batch 1 成本区间。

数据来源：[B3 主实验](../experiments/b3-ensemble/results.md)、[固定答案对照](../experiments/b3-ensemble/fixed-answer.md)、[成员数扩展](../experiments/b3-ensemble/member-scaling.md)、[Round 21](../experiments/round21/results.md)、[Round 22](../experiments/round22/results.md)、[Round 23](../experiments/round23/results.md)、[Round 24](../experiments/round24/results.md)。

[16 页 PDF](deliverables/presentation.pdf) · [演示目录](../presentations/current-method-20261120/README.md)
