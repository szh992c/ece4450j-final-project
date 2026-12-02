# 2026-12-02 仓库整理

- 项目首页收拢为 B3 主结果、方法对照和复现入口。文档索引负责查找资料，项目状态负责汇总当前证据和交付版本。 [原首页](https://github.com/szh992c/ece4450j-final-project/blob/49fe5d37109c0d2d836fa20147aa5cd54e9eb7ee/README.md) · [原文档索引](https://github.com/szh992c/ece4450j-final-project/blob/49fe5d37109c0d2d836fa20147aa5cd54e9eb7ee/docs/README.md) · [原状态](https://github.com/szh992c/ece4450j-final-project/blob/49fe5d37109c0d2d836fa20147aa5cd54e9eb7ee/docs/project-status.md)
- Round 23 的六个未完成续跑和 Round 24 的六个未完成分析移至各自的 `history/maintenance-20261202/`。共 36 个文件、15,137,401 字节。归档前后逐文件核对相对路径、大小与 SHA-256。 [移动凭证](movement-receipt.json)
- Round 23 v1 保留在原处供 v9 和 Round 24 读取预测。Round 24 v7／v8 已有登记收据，仍按原路径查询。正式运行、数据、权重、课程交付件和兼容路径继续按原清单维护。

恢复时查移动凭证中的 `source` 和 `destination`。在本地确认原位置空闲、目录内文件摘要与凭证一致，再用 PowerShell `Move-Item -LiteralPath` 把实际目录移回 `source`。凭证和导航随 Git 发布，归档文件本体保存在原实验机器。

`python -m scripts.repository check --metadata-only` 检查 Git 中的运行登记路径及已关联报告。读取本地预测或散列产物时使用原检查模式。 [维护指南](../../../../guides/maintenance.md)

核验覆盖 799 条登记、45 份关联报告、Round 21／23／24 的 5 份 manifest 和 332 项测试。Round 24 回放的逐条件指标与原件逐字节一致。整理同时修正了早退率分母、固定答案风险差的统计口径和 B3 成员数图表链接。历史发布目录的 46 处原始报告链接仍按封存原样保留。 [Round 21 勘误](../../../round21/results.md) · [Round 24 勘误](../../../round24/results.md)
