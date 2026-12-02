# 个人贡献与人工核验记录

团队共两人：Duo Lin（524370910195）和 Ziheng Shao（524370910255），姓名与学号由用户提供。下表保留待填写的实际工作、证据与人工核验记录；Proposal 中的建议角色不代表已完成贡献。填写时不要将 Codex 实现／自动审计直接归于某位成员，也不要把 AI 产物等同于成员的独立理解。

| 真实成员／学号 | 独立完成的技术或分析产物 | 文件／运行／提交证据 | 实际人工核验与结论 | 可解释的全流程内容 |
| --- | --- | --- | --- | --- |
| Duo Lin／524370910195 | 待填写 | 待填写 | 待填写 | 待填写 |
| Ziheng Shao／524370910255 | 待填写 | 待填写 | 待填写 | 待填写 |

## 当前证据菜单

下表只列出可分配的产物和证据，不声明任何成员已完成相应人工核验。成员填写时应写明具体检查对象、时间、结论和发现的问题；只列出运行命令不能证明人工核验。

| 产物／证据 | 可核对文件或命令 | 团队可核验的问题 | 成员确认 |
| --- | --- | --- | --- |
| B3 主实验协议与结果 | `docs/experiments/b3-ensemble/results.md` | 概率平均为何必须重算类别与错误标签；risk@90 与冻结阈值风险为何不同 | 待填写 |
| 固定答案对照 | `docs/experiments/b3-ensemble/fixed-answer.md` | A/B 的类别和错误标签是否逐图相同；583 个新拦截与 7 个新放行如何计数 | 待填写 |
| 成员数扩展 | `docs/experiments/b3-ensemble/member-scaling.md` | 第二、第三成员的平均 risk@90 差值和区间如何解释；一致错误的拦截率为何低 | 待填写 |
| Round 24 GPU 成本 | `docs/experiments/round24/cost-results.md` | CE 相对 SURE 的延迟增量、预测一致性和计时合同是否理解 | 待填写 |
| 仓库与测试 | `python -m scripts.repository check --metadata-only`；`python -B -m unittest discover -s tests -p "test*.py"` | 检查通过时间、实际输出和是否发现失败 | 待填写 |
| 课程材料版式 | `docs/course/deliverables/final-report.pdf`、`ai-use-statement.pdf`、`presentation.pdf` | 页数、图表、关键数字和来源边界是否人工看过 | 待填写 |

## 每位成员应能回答

1. 为何成员随机种子改变时仍要沿用同一 Train／Validation 划分？
2. Ensemble 为何先平均 softmax 概率，并为何必须重算类别和错误标签？
3. 固定答案对照如何把“改答案”和“改风险排序”分开？
4. AUROC、ECE15 与 90% 接受预算分别说明什么？
5. 为什么干净 Validation 阈值不保证受扰域的覆盖率或风险？
6. 历史测试上的事后诊断与新的独立确认有什么区别？

人工排练记录见 [rehearsal-log.md](rehearsal-log.md)。当前没有任何真实排练记录，模板不得预填时间或结论。
