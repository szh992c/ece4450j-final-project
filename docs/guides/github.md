# GitHub文件与提交范围

项目仓库：[szh992c/ece4450j-final-project](https://github.com/szh992c/ece4450j-final-project)，当前分支`main`，远端`origin`为`https://github.com/szh992c/ece4450j-final-project.git`。团队：Duo Lin（524370910195）、Ziheng Shao（524370910255）。用户本次授权上传当前项目；代码、文档与小型证据一起提交，实验数据／模型／ZIP留在本地。

第十四轮完整实验、六阶段独立审计、原始数值复核和逐文件归档已完成。C25-A 相对 MSP 的五组平均 M 差为 CINIC -0.6689 pp、STL 九类 -0.6305 pp；两域 seed t95 与层次 bootstrap95 区间均低于零，五组全部改善。相对完整 R1 的质量保持目标未通过。 STL 原始单图相对完整 R1-A 平均节省 42.61%，相对 MSP 耗时 1.326 倍。CINIC 原始节省 98.10% 含一条与Windows睡眠对应的 22,303.5 秒请求，STL 原值另含原因未知的46.37秒请求。事后共同去除含超过1秒请求的块后，CINIC／STL 节省点数为 34.69%／38.33%，不替代正式区间或判据。 [本轮入口](../experiments/round14/README.md)、[交付凭证](../experiments/round14/delivery/README.md)和[成本精度恢复](../experiments/round14/cost-precision/README.md)保存真实验证范围。

本次授权范围涵盖第十四轮代码、中文文档、小型图表／证据和此前已核验的泄露审计；完整数据、权重、预测、抽样和逐请求计时留在本地。第十三轮及双语课件按历史结果保留。GitHub读者先看[最新结论与历史公开证据](../experiments/publication/README.md)。

## 随代码上传

| 文件／目录 | 内容与用途 |
| --- | --- |
| `README.md`、`requirements.txt`、`CHANGELOG.md` | 项目入口、固定直接依赖和逐次变更记录 |
| `.gitignore`、`.gitattributes` | 排除本地数据／缓存，固定文本LF换行，PDF／PPTX／图片按二进制处理 |
| `src/`、`scripts/`、`tests/` | 训练、评估、复现、材料生成及测试；包括第十至十四轮和迁移兼容入口 |
| `docs/course/*.md`、`course-metadata.json` | 当前英文Proposal、报告、AI用途和两人贡献记录 |
| `docs/course/deliverables/` | 当前7份PDF与PPTX的小型展示副本；Proposal实测一页 |
| `docs/course/assets/` | 当前Markdown使用的图表与少量案例图，保证GitHub可显示 |
| `docs/course/data/` | 用于展示的数据表、汇总与图表来源映射；不包含逐图logits或训练特征缓存 |
| 其他`docs/` | 研究、实验设计、报告和历史结论，实际运行目录按原路径记录 |
| `docs/experiments/publication/` | 第十至十三轮的展示报告、图表、小型指标／区间／审计和原报告字节副本；manifest绑定来源摘要 |
| `docs/experiments/round14/` | 固定计划、五组结果与风险曲线、独立审计、原始数值复核、成本观察及逐文件移动凭证；完整本地产物另存 |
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

当前`.gitignore`不会从Git历史删除已经跟踪的文件。本次检查未发现已跟踪的模型权重、原始数据或ZIP；已有课件、三篇论文PDF与作者许可证保留。当前最大Git对象是`docs/presentations/current-method-20261120/deliverables/current-method-zh.pdf`，19,592,341字节（18.68 MiB）；最大新增本轮证据是`evaluation-summary.json`，1,868,087字节（1.78 MiB），其余数据、权重和大型归档未暂存。

`.gitattributes`将通常文本统一为LF，PDF／PPTX／图片按二进制处理；已冻结的清单、源码快照、公开证据副本、第十三轮原报告、第十四轮正式源码／文档及当前演示文件使用`-text`保留原字节和SHA-256。暂存前逐一核对第十四轮122份正式源码与执行封存的摘要。Windows暂存时通常文本的换行提示表示应用该约定，不能因此改写历史快照。原有`.gitkeep`状态按Git实际差异保留。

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

第十四轮收尾另需核对实际暂存对象与正式封存摘要。使用未存在的新输出文件：

```powershell
python -X utf8 -u -m scripts.verify_round14_publication --output outputs/experiments/round14/audits/prepublication-check-new.json
```

已完成的[仓库归档／链接与复现核验](../experiments/round14/repository/README.md)保存逐文件移动凭证，日常收尾见[维护指南](maintenance.md)。核验通过后执行提交／推送：

```powershell
git commit -m "Publish independent confirmation results and grouped experiment archive"
git push origin main
git status --short
```

本次上传包括此前会话累积的已核验代码、目录分组和最新结果文档，具体远端提交以GitHub分支历史及本次交付记录为准。若以后推送提示远端领先，先保留本地提交并核对远端改动，按内容解决冲突后正常推送；不强制推送或覆盖他人历史。

克隆仓库后安装根目录依赖、按[环境指南](environment.md)下载数据并运行训练。已有权重／预测的缓存回放需要另取得完整复现包，单靠代码仓库不能重现保存结果。当前完整B3图片评估仍使用原机checkpoint路径，迁移边界见[课程说明](../course/README.md)。材料PDF工具额外需要ReportLab、pypdf和相应字体，PPTX工具需要Artifact Tool运行环境，这些不属于模型训练依赖。
