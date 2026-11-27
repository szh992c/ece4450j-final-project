# 2026-11-25 目录导航整理

本次盘点项目根目录、文档、实验输出及临时目录；`tmp/` 为空，旧实验输出中存在 77 个兼容 junction，`docs/` 根目录的旧入口包含 hardlink。正式实验、课程生成器、数据和历史链接继续按原路径保存。

将整理前的 `README.md`、`docs/README.md`、`docs/guides/folders.md` 和 `outputs/README.md` 复制归档到本地 `outputs/experiments/shared/history/navigation-20261125/`，原文件仍留原位并调整导航。归档目录的 `receipt.json` 保存四份文件的原路径、快照路径、字节数和 SHA-256；复制后、修改前逐份核对一致。该本地快照按项目忽略规则不随 Git 发布。

新增[研究索引](../../../research/README.md)，把各阶段研究建议与实际实验结果关联；项目首页和文档索引增加发现入口。更新[目录说明](../../../guides/folders.md)与[输出说明](../../../../outputs/README.md)，集中说明当前目录用途、兼容路径与历史材料。本次没有移动或删除原始数据、实验产物、源码及兼容链接，也没有进行模型实验。

使用既有 `scripts.verify_round14_repository` 完成归档和导航核验：122份正式源码、144份支持归档文件、455条登记及2,074条本地链接通过；其中不可变历史快照的相对链接按脚本规则从原文位置解析。检查凭证保存在本地 `outputs/experiments/round14/audits/repository-navigation-20261125/`。另检查本次改动涉及的132条本地链接、四份导航快照的字节长度和 SHA-256；未运行模型测试或新实验。

[项目首页](../../../../README.md) · [文档索引](../../../README.md) · [维护规则](../../../guides/maintenance.md)
