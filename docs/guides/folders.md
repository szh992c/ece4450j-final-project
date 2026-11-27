# 文件夹怎么用

最新结果从[第十六轮 SURE 比较](../experiments/round16/README.md)进入；按需辅助及其五组结果见[第十四轮索引](../experiments/round14/README.md)。[研究索引](../research/README.md)汇总文献和后续建议，[维护指南](maintenance.md)记录统一管理命令、路径与归档规则。

2026-11-25盘点时 `tmp/` 为空；`outputs/` 下 77 个旧目录为兼容 junction，`docs/` 根部多个旧文档入口为 hardlink。它们不是多份需要清理的独立实验，历史协议仍可能通过旧路径访问。整理前导航快照、数量和摘要见[本次记录](../experiments/shared/history/maintenance-20261125-navigation.md)。

2026-11-19实验已按实体分组，入口见[分组索引](../experiments/README.md)及[迁移核验](../experiments/shared/directory-migration.md)。`docs/experiments/<实验ID>/`存README／plan／results／review，`outputs/experiments/<实验ID>/`存runs／audits／analysis／history；时间戳名和运行内部结构保留。课程、ZIP、数据、环境、third_party和.deja保持位置。

2026-11-18整理后，从[项目首页](../../README.md)或[当前课程材料](../course/README.md)进入。英文Proposal及当前成品都放在固定入口；历史实验按原时间戳保存，路径映射由[运行登记表](../experiments/runs.json)维护。

| 位置 | 内容 | 什么时候看 |
| --- | --- | --- |
| `docs/course/` | 当前可编辑Markdown、两人元数据、贡献模板 | 修改Proposal、报告、AI声明或讲稿 |
| `docs/course/deliverables/` | 当前一页英文Proposal、其余PDF和PPTX | 查看成品、准备课程上传 |
| `docs/course/assets/`、`data/` | 少量展示图、结果表及来源清单 | 在GitHub阅读报告与核对数字 |
| `docs/experiments/`、`docs/research/` | 实验计划、结果、失败分析与文献 | 了解实验依据和结论边界 |
| `src/`、`scripts/`、`tests/` | 模型实现、运行及验证工具 | 训练、评估、回放、生成材料 |
| `third_party/` | 引用的作者源码与许可证 | 核对复用范围 |
| 根目录`data/` | 已解压CIFAR、受扰数组、外部数据与固定划分 | 本地训练或图片评估 |
| `outputs/experiments/<实验ID>/runs、audits、analysis、history` | 正式模型、预测、bootstrap、日志和审计，试跑／失败另归history | 复算结果或追溯实验 |
| `outputs/旧时间戳目录/` | 历史junction／hardlink兼容入口 | 原协议按逻辑路径和预期摘要访问 |
| `tmp/` | 运行中的临时核验与缓存，任务收尾时按证据价值归档 | 不作为正式结果入口 |
| `outputs/course-delivery-20261117/` | 当前本地成品、构建、35张验证预览与测试日志 | 检查生成和交付证据 |
| `outputs/results-explained-20261118/` | 历史解释材料生成器和核验文件，课程清单直接引用其路径 | 复现已绑定的解释材料时使用 |
| `outputs/_archive/` | 被替代构建、旧包、失败轨迹、旧工具与整理记录 | 查询历史版本或恢复旧路径 |
| `.venv/` | PDF工具环境 | 生成PDF，保留本地 |

根目录的`data/`是完整本地数据；`docs/course/data/`只保存小型结果表和检查摘要。它们用途不同。团队是两人，Deep Ensemble中的“三成员”指三个训练模型。

## 归档位置

第十四轮试跑、原成本审计失败、被替代版本、早期支持与临时核验材料集中在`outputs/experiments/round14/history/`。正式、支持和维护三份恢复映射分别保留原摘要；最新说明见[执行与恢复](../experiments/round14/execution.md)。旧泄露审计的临时JSON、图片、日志与辅助程序归`outputs/experiments/shared/history/`，原正式来源和公开副本继续保留。

2026-11-18旧课程构建、预览及历史核验记录进入`outputs/_archive/course-builds/20261118-evening/`。中文／未署名的两个旧ZIP保留于`outputs/_archive/course-packages/20261118-1632/`；旧材料工具进入`outputs/_archive/tools/course-tools-20261118/`，依赖锁文件和二进制仍在。当前课程成品及ZIP版本以[课程入口](../course/README.md)为准。

正式实验实体已经迁移，旧目录junction／旧文件hardlink供原入口访问。冻结键仍用原逻辑路径和预期摘要，历史源码／原文快照与当前修订分开保存。失败和负结果在所属实验history或独立失败记录中；现位置优先看登记的current_path，不能用新摘要覆盖旧协议。

## 历史整理范围

本次后续整理将当前源码和本地工具环境中的可再生Python字节码单独清理；每个文件核对对应`.py`源码、未被Git跟踪、绝对路径与摘要，历史实验中的缓存继续按原manifest保留。旧导航快照在`outputs/experiments/shared/history/maintenance-20261122-followup/`，逐文件凭证和小型公开核验见[本次记录](../experiments/shared/history/maintenance-20261122-followup/README.md)。

2026-11-18整理只删除与保留文件大小、SHA-256相同的重复预览／课件／旧PDF、Python字节码缓存，以及已逐文件核对8个解压成员的CIFAR下载压缩包。此次2026-11-22仓库收尾采用归档保留，实际删除数量见整理凭证。已解压数据、固定划分、模型和冻结预测继续保留。

GitHub上传范围见[说明](github.md)。代码、当前文档和少量成品随仓库保存，完整数据、权重、ZIP和归档留在本地。
