# GitHub文件与提交范围

项目仓库：[szh992c/ece4450j-final-project](https://github.com/szh992c/ece4450j-final-project)，当前分支`main`，远端`origin`为`https://github.com/szh992c/ece4450j-final-project.git`。团队：Duo Lin（524370910195）、Ziheng Shao（524370910255）。用户本次授权上传当前项目；代码、文档与小型证据一起提交，实验数据／模型／ZIP留在本地。

2026-12-13 发布范围：Round 27 APR 比例／辅助权重六组各 40 轮的代码、测试与[短程结果](../experiments/round27/apr-ablation-results.md)，以及原主实验 25 份冻结权重的五种子[关键指标重测](../experiments/round27/main-remeasurement-results.md)。同步 A10／A11、22 页英文 PPTX／PDF（11 页主讲、11 页隐藏附录）、讲稿、复现入口及核验凭证；750 行重测指标、11,250 行 ECE 分箱和原记录差值随 Git 保存。Round 27 JSON／CSV 证据按原字节保存，暂存后核对哈希绑定；数据、权重、625 份逐图重测预测及本机渲染归档留在本地。三项阈值计数微差已解释并保留；原验证条件重放不是新的盲测，短程 B 结果也不代表完整预算最优。

本次暂存导出核验发现旧 Round 27 的 7 份及 Round 28 的 3 份公开证据在 Git 中被转换为 LF，而本机已核验原件保留 CRLF，导致克隆后审计摘要不匹配。本次恢复这 10 份文件的原字节，并补齐 Round 28 JSON／CSV 字节保留属性；逐份确认差异仅为 CRLF／LF 转换，指标值和原审计中的哈希不改写。完整课件交付核验同时在暂存文件导出的独立目录中运行。

2026-12-12 课件后续发布：更新为 20 页（11 页主讲、9 页隐藏附录），第 2 页先提出单模型受扰预测可靠性的 RQ，再明确干净 CIFAR-10 用于训练、干净 CIFAR-10 Val 用于选模与标定、CIFAR-10-C 仅用于测试。第 8 页与 A9 保留官方图片、两组各 12 条件及错误案例，A8 保留独立 CIFAR-10N 扩展。本次随 Git 上传 PPTX／PDF、讲稿、13 张小型图片、构建工具与[核验记录](../course/data/rq-cifar-transition-verification.json)；Round 27 正在执行的比例／权重消融代码和记录留在本地。20 页原生渲染、其余 19 页像素及 XML 一致性、提交统计核验通过，未新增模型训练或测试。

2026-12-12 发布范围：Round 29 标签噪声入口、等价速度优化与恢复检查、CIFAR-10N 六模型结果及独立核验、Round 27 APR 比例／权重预实验计划，以及课程英文报告 Appendix A 和 PPT 隐藏 A8。课程成品为 12 页报告、19 页课件（11 页主讲）；APR 平均增益 +2.02 pp，配对区间跨零，Animal 尚未完成。源代码、测试、紧凑结果和 PDF／PPTX 随 Git 上传；逐图预测、权重和数据仍按原路径保留本地。[课程交付](../course/README.md) · [CIFAR 结果](../experiments/round29/cifar10n-results.md)。附录重建可从 Git 历史提取旧课件，不依赖未上传的本机归档。

第十六轮 SURE 五种子历史比较已完成并发布。新增代码、固定计划、三份紧凑证据表和实验登记通过 Git 保存，完整预测、训练曲线、权重与计时请求位于本地 `outputs/experiments/round16/`。[结果与证据](../experiments/round16/README.md)

本次发布范围包括第十七轮两种子八组预实验、完整消融与负结果，以及第十六、十七轮追加的 B3 指标、高置信错误数、风险—覆盖率图和来源绑定。课程成品版本与尚待完成的交付记录见[收尾评估](../project-status.md#收尾评估)。[第十七轮结果](../experiments/round17/README.md) · [五种子 B3 指标](../experiments/round16/b3/README.md)

第十四轮完整实验、六阶段独立审计、原始数值复核和逐文件归档已完成。C25-A 相对 MSP 的五组平均 M 差为 CINIC -0.6689 pp、STL 九类 -0.6305 pp；两域 seed t95 与层次 bootstrap95 区间均低于零，五组全部改善。相对完整 R1 的质量保持目标未通过。 STL 原始单图相对完整 R1-A 平均节省 42.61%，相对 MSP 耗时 1.326 倍。CINIC 原始节省 98.10% 含一条与Windows睡眠对应的 22,303.5 秒请求，STL 原值另含原因未知的46.37秒请求。事后共同去除含超过1秒请求的块后，CINIC／STL 节省点数为 34.69%／38.33%，不替代正式区间或判据。 [本轮入口](../experiments/round14/README.md)、[交付凭证](../experiments/round14/delivery/README.md)和[成本精度恢复](../experiments/round14/cost-precision/README.md)保存真实验证范围。

第十五轮全部正式阶段和独立审计已完成：两种新辅助未胜，原辅助参与概率平均的分类纠错及单图成本通过，保留质量未稳定改善，继续采用第十四轮现行方案。按此前授权发布新增代码、中文报告、图表和小型证据；完整数据、权重、预测、抽样和逐请求计时留本地。读者先看[第十五轮指标比较](../experiments/round15/comparison.md)和[全部正式结果](../experiments/round15/results.md)，历史公开证据从[原入口](../experiments/publication/README.md)进入。双语课件仍使用已核验的第十四轮结果。

## 随代码上传

| 文件／目录 | 内容与用途 |
| --- | --- |
| `README.md`、`requirements.txt`、`CHANGELOG.md` | 项目入口、固定直接依赖和逐次变更记录 |
| `.gitignore`、`.gitattributes` | 排除本地数据／缓存，固定文本LF换行，PDF／PPTX／图片按二进制处理 |
| `src/`、`scripts/`、`tests/` | 训练、评估、复现、材料生成及测试，包含第十至十七轮、B3 指标复算、统一仓库管理和迁移兼容入口 |
| `docs/course/*.md`、`course-metadata.json` | 当前英文Proposal、报告、AI用途和两人贡献记录 |
| `docs/course/deliverables/` | 当前7份PDF与PPTX的小型展示副本；Proposal实测一页 |
| `docs/course/assets/` | 当前Markdown使用的图表与少量案例图，保证GitHub可显示 |
| `docs/course/data/` | 用于展示的数据表、汇总与图表来源映射；不包含逐图logits或训练特征缓存 |
| 其他`docs/` | 研究、实验设计、报告和历史结论，实际运行目录按原路径记录 |
| `docs/experiments/publication/` | 第十至十三轮的展示报告、图表、小型指标／区间／审计和原报告字节副本；manifest绑定来源摘要 |
| `docs/experiments/round14/` | 固定计划、五组结果与风险曲线、独立审计、原始数值复核、成本观察及逐文件移动凭证；完整本地产物另存 |
| `docs/experiments/round15/` | 固定计划、开发辅助比较、五组正式全指标／成本、易懂结论与四幅图、小型审计副本及摘要绑定；18.49MB完整 `evidence/final-summary.json` 留本地，用紧凑 `comparison-summary.json` 公开统计证据 |
| `docs/experiments/round16/` | SURE 固定计划、五种子结果、逐种子指标、配对区间与成本表、完成阶段登记凭证 |
| `docs/experiments/round16/b3/`、`docs/experiments/round17/` | 两轮 B3 指标、曲线、干扰强度图与来源绑定，以及第十七轮固定计划、八组消融、门槛、统计、成本和失败记录 |
| `docs/guides/maintenance.md`及仓库维护脚本 | 封存边界、临时材料归档、登记／链接／完成态复现与实际Git对象核验 |
| `docs/experiments/shared/data-leakage-20261121/` | 旧数据与模型训练边界的只读审计证据，保留来源摘要和失败记录 |
| `docs/presentations/current-method-20261120/` | 同步最新结果的中英文PPTX／PDF、讲稿、预览及来源摘要；保留实际渲染验证范围 |
| `third_party/` | 已核对的作者源码片段、固定版本说明和原许可证 |
| `data/.gitkeep`、`outputs/.gitkeep`、`outputs/README.md` | 保留本地数据／输出目录入口及说明 |
| `outputs/experiments/shared/audits/`的明确白名单 | 原迁移清单、登记基线及源码／文档快照，使克隆后的路径解析器可继续核验摘要；约4.8MB的小型证据，无模型或数组 |

`docs/`、`src/`、`scripts/`、`tests/`已有真实文件，旧的四个`.gitkeep`已删除。`data/`和`outputs/`使用忽略目录内容、单独放行入口文件的规则，Git克隆后能保留这两个目录。

## 保留本地

- `data/`中的CIFAR下载、受扰数组和运行时划分文件。
- `outputs/`中的权重、完整预测、bootstrap、计时、运行日志、训练历史、构建稿及复现ZIP；只有上表的路径来源校验材料放行。
- `.venv/`、`.deja/`、`__pycache__/`、`tmp/`、`.chart-data-*/`、日志和`.env`文件。
- `docs/course/_archive/`中的被替代来源稿，以及根目录课程要求PDF`IntroML-FinalProject.pdf`。

仓库不保存`.pt`、`.pth`、`.ckpt`、`.joblib`、`.npy`、`.npz`和`.zip`。如需分享完整冻结实验，单独分发已经核验的复现包；GitHub Releases或其他文件服务的实际上传需要另行执行。

当前 `.gitignore` 保留已有 Git 历史中的文件，课件、三篇论文 PDF 与作者许可证继续收录。第十四轮发布时最大新增证据为 `evaluation-summary.json`，1,868,087 字节（1.78 MiB）。本次提交的文件大小、实际 Git 对象、来源摘要和忽略规则在发布前重新核对，核验凭证保存在本地 `outputs/experiments/round17/audits/`。

`.gitattributes`将通常文本统一为LF，PDF／PPTX／图片按二进制处理；已冻结的清单、源码快照、公开证据副本、第十三轮原报告、第十四／十五轮正式源码／文档及当前演示文件使用`-text`保留原字节和SHA-256。暂存前逐一核对第十四轮122份、第十五轮24份正式源码与执行封存的摘要，两份新后处理工具另有来源绑定。Windows暂存时通常文本的换行提示表示应用该约定，不能因此改写历史快照。原有`.gitkeep`状态按Git实际差异保留。

原始CIFAR／CINIC／STL数据、`best.pt`、ZIP、`.venv/`、`.deja/`、课程源稿归档和根目录课程要求PDF均被忽略；当前英文Proposal PDF与目录入口文件可收录。第十四轮图表、公开表与凭证位于`docs/experiments/round14/`，旧轮图表位于`docs/experiments/publication/assets/`，课程图表与成品仍在`docs/course/`。原历史报告中的完整`outputs/`链接需要本地产物或复现包；第十四轮正式归档页的本地history链接由公开移动凭证补充。正式结果／复核文本按报告绑定保留，成本异常另由独立补充页解释。

## 提交前查看与操作

在PowerShell中进入项目根目录，先预览待收录范围：

```powershell
Set-Location -LiteralPath 'D:\ece4450j-final-project'
git status --short
git add --dry-run --all
git diff --check
```

以下命令显式暂存上述目录、根目录配置、两个本地目录入口及小型路径校验材料，同时遵守`.gitignore`：

```powershell
git add -A -- .gitignore .gitattributes README.md CHANGELOG.md requirements.txt src scripts tests docs third_party data/.gitkeep outputs/.gitkeep outputs/README.md
git add -- outputs/experiments/shared/audits/directory-migration-20261119-v2/migration-plan.json outputs/experiments/shared/audits/directory-migration-20261119-v2/registry-before.json outputs/experiments/shared/audits/directory-migration-20261119-v2/snapshots outputs/experiments/shared/audits/entrypoint-sources-20261119
git diff --cached --stat
git diff --cached --name-status
git diff --cached --check
```

检查输出应包含代码、Markdown、少量图表／结果表／PDF／PPTX和明确允许的小型快照；不应包含完整数据、模型、ZIP、`.deja`、缓存或`outputs/_archive/`。然后创建提交并推送：

第十四轮原发布检查对应当时的维护脚本与指南摘要，原入口及凭证保留：

```powershell
python -X utf8 -u -m scripts.verify_round14_publication --output outputs/experiments/round14/audits/prepublication-check-new.json
```

第十五轮发布要求最终交付核验通过，再使用下面的当前检查入口核对实际暂存代码、原／公开副本、完整诊断排除及克隆后链接。它同时检查第十四轮公开文件与正式源码不变；维护指南、仓库核验脚本的更新另要求旧字节保留在Git历史，并核对本轮脚本的完整测试来源及实际兼容核验。旧入口按11月22日维护摘要拒绝新版本的失败记录保留，原凭证不改写。输出使用新文件，保留在最终清单之外的同一自描述凭证目录：

```powershell
python -X utf8 -u -m scripts.verify_auxiliary_publication --suffix 20261124 --output outputs/experiments/round15/analysis/archive-20261124/prepublication-check-new.json
```

已完成的[仓库归档／链接与复现核验](../experiments/round14/repository/README.md)保存逐文件移动凭证，日常收尾见[维护指南](maintenance.md)。核验通过后执行提交／推送：

```powershell
git commit -m "Publish independent confirmation results and grouped experiment archive"
git push origin main
git status --short
```

本次上传包括此前会话累积的已核验代码、目录分组和最新结果文档，具体远端提交以GitHub分支历史及本次交付记录为准。若以后推送提示远端领先，先保留本地提交并核对远端改动，按内容解决冲突后正常推送；不强制推送或覆盖他人历史。

克隆仓库后安装根目录依赖、按[环境指南](environment.md)下载数据并运行训练。已有权重／预测的缓存回放需要另取得完整复现包，单靠代码仓库不能重现保存结果。当前完整B3图片评估仍使用原机checkpoint路径，迁移边界见[课程说明](../course/README.md)。材料PDF工具额外需要ReportLab、pypdf和相应字体，PPTX工具需要Artifact Tool运行环境，这些不属于模型训练依赖。
