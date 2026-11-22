# 2026-11-22后续仓库管理与early-exit复核

本次精简项目／文档／实验入口，纠正过时的“最新完成”和发布状态描述，集中说明第十四轮结果、历史实验与课程版本。原导航先用PowerShell原生`Copy-Item`归档到本地history，9份文件共89,139字节，逐份数量、大小和SHA-256一致；[归档凭证](navigation-archive-receipt.json)保存恢复路径，原历史实验及报告没有移动或重写。

清理当前源码和本地材料工具环境的397个`__pycache__`目录、3,902个`.pyc`文件，按逻辑文件大小合计77,609,174字节（74.01 MiB）。每份字节码均有保留的`.py`源码、未被Git跟踪；删除前检查工作区绝对路径与reparse point，原生`Remove-Item -LiteralPath`执行。删除后重新核对3,902份源码摘要，删除目标剩余0。[摘要](cleanup-summary.json)绑定本地完整逐文件凭证；[边界核验](cleanup-guard-checks.json)确认不合格输出路径及已存在凭证被拒绝且不改文件。

新增[清理入口](../../../../../scripts/clean_reproducible_caches.ps1)默认只盘点，指定`-Apply`才删除。它仅处理`src／scripts／tests／.venv／outputs/presentations/tooling`中的规范CPython字节码；`data／outputs/experiments／outputs/_archive／outputs/presentations/history／.git`排除。已封存history中的缓存是原移动凭证的一部分，继续保留；本地工具环境本身、所有依赖源码和二进制保留。

后续按需清理，须用新history目录：

```powershell
.\scripts\clean_reproducible_caches.ps1 `
  -WorkspacePath (Get-Location).Path `
  -ReceiptDirectory (Join-Path (Get-Location).Path 'outputs\experiments\shared\history\NEW_CACHE_RECEIPT')
```

执行删除前需要确认没有Python写入进程，再在同一命令中加`-Apply`并换新凭证目录。脚本会检查实际进程、对应源码及Git跟踪状态；运行正式实验时不清缓存。

[Early-exit评估](../../../../research/early-exit-round14-assessment.md)复核第七至十轮的机制和停止原因，区分主干提前分类、提前拒答与C25条件辅助。本次从第七轮原logits／标签重算80,000份实际返回预测及同90%接受集合，并从原计时CSV重算4条路径的单图均值；第八轮核对完整指标审计，第九轮由整数错误／接受计数复算4个Policy策略，第十轮核对原Fit停止门槛。[原始来源与复算](early-exit-evidence.json)绑定28份来源文件，没有新训练、评分、计时或统计抽样。

原217项运行登记、279条历史恢复映射、第十四轮122份执行源码、15成员权重、5组Scaler／阈值、原预测／抽样／计时及正式报告继续按原摘要保留。本次维护不登记为新实验，不覆盖原发布前整理；其206个归档文件和原核验见[历史凭证](../../../round14/repository/README.md)。

[独立维护清单](maintenance-register.json)登记本次归档、盘点、删除、失败与通过的检查位置，不改写原实验登记。首次导航核验开始时两份新检查文件尚未写入，产生失败；补齐后在新目录重新通过。原失败3份文件共34,188字节以PowerShell原生移动到第十四轮history，逐文件数量、大小及摘要一致，[移动凭证](failure-move-receipt.json)和原内容保留。

本地完整证据位于`outputs/experiments/shared/history/maintenance-20261122-followup/`，清理原凭证分别位于同级`maintenance-20261122-followup-plan／maintenance-20261122-followup-cleanup`。GitHub仅保存本页、小型摘要与来源复算；9份旧导航快照和两份完整字节码清单留本地。实际验证结果另存[checks.md](checks.md)，绑定清单另存[publication-binding.json](publication-binding.json)。

[项目首页](../../../../../README.md) · [当前实验](../../../README.md) · [维护规则](../../../../guides/maintenance.md) · [目录用途](../../../../guides/folders.md)
