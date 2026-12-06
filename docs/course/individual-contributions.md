# 成员贡献记录表

更新日期：2026-12-06。本文件不包含虚构分工比例、虚拟口头排练或未执行的审核签字。实际分工百分比与签字栏留作 **“待填写”**，供团队提交前核实填写。

## 1. 团队成员信息

| 成员 | 学号 | 角色与主要负责板块 |
| --- | --- | --- |
| Lin Duo | `524370910195` | 待填写（建议对照实际负责模块确认：架构设计 / 训练执行 / 报告统筹等） |
| Shao Ziheng | `524370910255` | 待填写（建议对照实际负责模块确认：基准复现 / 指标审计 / 演示文稿等） |

## 2. 可溯源工作包与仓内证据清单

| 工作包 | 核心内容 | 可核验证据路径 |
| --- | --- | --- |
| 课题开题与协议隔离 | B3 方案立项、CIFAR-10 38,992/3,901 感知去重防泄露切分 | [proposal.md](proposal.md)、`src/round14_data.py` |
| B3 课程基线对照 | 3 成员深度集成训练、固定答案 vs 分歧错误分解、成员数扩展分析 | [results.md](../experiments/b3-ensemble/results.md)、[member-scaling.md](../experiments/b3-ensemble/member-scaling.md) |
| SURE 文献复现与瓶颈诊断 | 五种子 `r16_sure` 基线确立、Round 18–26 负诊断边界、高斯噪声 3 级退化归因 | [phase0-sirc-results.md](../experiments/round27/phase0-sirc-results.md) |
| Round 27 主改进与消融 | `M1 Clean-APR`、`M2 SIRC-Norm`、负结果 `M3 FriendlyLookSAM+CRL=0` | `src/round27_mechanisms.py`、[phase1-results.md](../experiments/round27/phase1-results.md)、[phase2-results.md](../experiments/round27/phase2-results.md) |
| RTX 5070 Ti GPU 计时与独立审计 | `196,575` 次统一延迟计时、`195` 行评估指标 `0.0` 误差复算审计 | `scripts/audit_round27.py`、[phase2-audit.json](../experiments/round27/evidence/phase2-audit.json) |
| 课程交付件汇总 | 中文 Final Report PDF、英文 PPTX/PDF（11 主讲 + 5 隐藏 QA）、核心文献库 | [final-report.md](final-report.md)、[presentation.md](presentation.md)、[references/README.md](../references/README.md) |

## 3. 提交前待填写确认项

- **实际分工百分比**：`Lin Duo ___%` / `Shao Ziheng ___%`（待填写）
- **个人核对与确认（Final Report / 英文 PPT / AI-use 声明）**：Lin Duo 签字/日期：待填写；Shao Ziheng 签字/日期：待填写
- **口头计时排练记录**：见 [rehearsal-log.md](rehearsal-log.md)（当前保持空白，待真实排练后填写）
