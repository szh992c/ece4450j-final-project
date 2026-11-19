# 第八轮补充指标评审

范围限定为本 prompt 新增的两个指标脚本、十项回归测试与完整指标报告；没有把工作区已有未提交改动算入本次审查。HEAD 为 `975444ff2159b824780c550c5304b93d80d0f577`；新增文件未跟踪，因此采用明确文件范围与 SHA-256 固定读本，未声称审查了不存在的已提交 diff。

依据：[完整指标报告](round8-metric-confirmation.md)、全局 [AGENTS.md](C:/Users/ld/.codex/AGENTS.md)、冻结协议的 AURC／ECE／不可达约定。使用 [code-review 技能](C:/Users/ld/.codex/plugins/cache/openai-curated-remote/matt-skills-curated/1.1.0/skills/code-review/SKILL.md) 规定的独立双轴审查。

## Standards

初审发现完整 AURC 使用原图 ID 决定完全同分组内顺序，偏离冻结协议的均匀随机排序期望。两张同分、一个错误的反例会将 AURC 从正确的 0.5 算为 0.25。已修正风险曲线，独立审计用同分组的期望错误计数复算；risk@90 的实际接受集合继续遵循原图 ID 规则。

同时指出不可达预算和 bootstrap 未定义指标边界；与 Spec 轴交叉确认。修正后的复审未发现剩余明确问题；审查属于静态代码检查，没有代替实测验证。

## Spec

初审发现审计用 `early_count <= ceil(.9*n)`，而点指标用 `early_count <= .9*n`：例如四张图全部早退时，90% 指标为 null，旧审计却错误继续访问该字段。已统一严格预算。

precision／recall／F1 存在零分母或不可达 bootstrap 抽样时，旧代码直接除法并取分位数会传播 NaN、导致 JSON 写入失败。已输出有效／未定义次数；零有效抽样区间为 null，部分有效时明确按有限抽样估计。当前历史区间全部 2,000 抽样有效。新增回归测试覆盖这些边界。

复审要求明确新增区间仅覆盖历史 F-A、RM-Clean、E-A seed42，其他三 seed／内部划分／类别分层主要是点指标；报告已经分列。也补齐风险曲线同分期望与 risk@90 实际接受集合的口径区别。

## 执行证据与数值限制

原第八轮与最终补充目录 manifest 校验通过；109 项测试、pip check、208,800 条原始计时、两套各全部 10,000 次延迟 bootstrap、原 288,000 条质量和四条件各七比较全部 2,000 次风险 bootstrap、36 张校准表重新回放通过。补入 RM-Clean 后 320,000 条质量指标由独立 rank-sum／tie-group AP／分箱／one-hot 公式核验；新增配对区间另保存 2,000 次原始抽样。

额外评分核验首次失败：开发干净条件 E-A 的条件后缀使用部分存活批次，完整诊断保存的是完整批次 logits／pooled；分数差超过 1e-12。全量调查确认 logits 最大差 2.384186e-6，A-LR 分数最大差 1.417862e-7；完整路径和历史集仍在 1e-12 内吻合。条件 pooled 未保存，不能声称开发条件评分逐位复算。最终审计分别检查明确误差界，且实际类别、固定接受和 risk@90 接受集合均一致；数值明细在[独立评分核验](../../../outputs/experiments/round08/audits/early-exit-metric-audit-20261116-final/score-validation.json)。没有用这些误差修改模型或阈值。

首次 Trajectory 参数错误的部分输出及审查前完整产物保留，均未被当成最终采用版本。最终范围：[补充核验](../../../outputs/experiments/round08/runs/early-exit-metric-confirmation-20261116-v2/verification.json)、[独立审计](../../../outputs/experiments/round08/audits/early-exit-metric-audit-20261116-final/summary.json)。没有新增独立数据、训练或 GPU 重推理。

最终双轴聚焦复核未发现剩余具体缺陷。两轴独立核验最终 manifest／源码快照；80 组数值检查全部保持固定及 risk@90 决定一致，36 个新增区间全部 2,000 次有效。审计脚本 SHA-256 为 `EE26D9519F2804481B9FD44E0DB98B06CFD1B493DB403A8E11D0830542534308`，确认脚本为 `8628026ACEFB94E450EE0D8462231BD0467BC5CC562670ADD205FCBFBD0635F3`。最终导航 311 个本地链接及96项登记核验通过，原第八轮 manifest 摘要保持 `60c31a2b679d541333574d2cc136996637163f5676ecc649752026363a1f5762`。
