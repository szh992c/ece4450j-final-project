# GitHub文件与提交范围

项目仓库：[szh992c/ece4450j-final-project](https://github.com/szh992c/ece4450j-final-project)，当前分支`main`，远端`origin`为`https://github.com/szh992c/ece4450j-final-project.git`。团队：Duo Lin（524370910195）、Ziheng Shao（524370910255）。用户本次授权上传当前项目；代码、文档与小型证据一起提交，实验数据／模型／ZIP留在本地。

最新第十三轮按需辅助调用已封存：同90%接受预算下，C25-43的平均错误率相对MSP下降0.598510个百分点；三池单图平均耗时相对完整R1节省29.65%–38.04%，仍为MSP的1.39–1.58倍。本次上传累积的第十三轮代码、报告和双语课件，并新增可在GitHub直接查看的小型图表／证据副本。GitHub读者先看[最新报告、图表与审计摘要](../experiments/publication/README.md)。

## 随代码上传

| 文件／目录 | 内容与用途 |
| --- | --- |
| `README.md`、`requirements.txt`、`CHANGELOG.md` | 项目入口、固定直接依赖和逐次变更记录 |
| `.gitignore`、`.gitattributes` | 排除本地数据／缓存，固定文本LF换行，PDF／PPTX／图片按二进制处理 |
| `src/`、`scripts/`、`tests/` | 训练、评估、复现、材料生成及测试；包括第十至十三轮和迁移兼容入口 |
| `docs/course/*.md`、`course-metadata.json` | 当前英文Proposal、报告、AI用途和两人贡献记录 |
| `docs/course/deliverables/` | 当前7份PDF与PPTX的小型展示副本；Proposal实测一页 |
| `docs/course/assets/` | 当前Markdown使用的图表与少量案例图，保证GitHub可显示 |
| `docs/course/data/` | 用于展示的数据表、汇总与图表来源映射；不包含逐图logits或训练特征缓存 |
| 其他`docs/` | 研究、实验设计、报告和历史结论，实际运行目录按原路径记录 |
| `docs/experiments/publication/` | 第十至十三轮的展示报告、图表、小型指标／区间／审计和原报告字节副本；manifest绑定来源摘要 |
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

当前`.gitignore`不会从Git历史删除已经跟踪的文件。本次检查未发现已跟踪的模型权重、原始数据或ZIP；已跟踪的三篇论文PDF与作者许可证保留。最大仓库文件是`docs/references/2211.15259v2.pdf`，8,079,086字节（7.71 MiB）；当前报告PDF为2,015,022字节（1.92 MiB），均可直接放入Git，无需Git LFS。

`.gitattributes`将通常文本统一为LF，PDF／PPTX／图片按二进制处理；已冻结的清单、源码快照、公开证据副本、第十三轮原报告及当前演示文件使用`-text`保留原字节和SHA-256。Windows暂存时通常文本的换行提示表示应用该约定，不能因此改写历史快照。原有`.gitkeep`状态按Git实际差异保留。

原始CIFAR数据、`best.pt`、ZIP、`.venv/`、`.deja/`、课程源稿归档和根目录课程要求PDF均被忽略；当前英文Proposal PDF与目录入口文件可收录。GitHub上的最新实验图表使用`docs/experiments/publication/assets/`，课程图表与成品仍在`docs/course/`。原历史报告中的完整`outputs/`链接需要本地产物或复现包；另存展示报告只重绑定能公开阅读的链接，并标注缺失的大型本地证据。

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

```powershell
git commit -m "Publish independent confirmation results and grouped experiment archive"
git push origin main
git status --short
```

本次上传包括此前会话累积的已核验代码、目录分组和最新结果文档，具体远端提交以GitHub分支历史及本次交付记录为准。若以后推送提示远端领先，先保留本地提交并核对远端改动，按内容解决冲突后正常推送；不强制推送或覆盖他人历史。

克隆仓库后安装根目录依赖、按[环境指南](environment.md)下载数据并运行训练。已有权重／预测的缓存回放需要另取得完整复现包，单靠代码仓库不能重现保存结果。当前完整B3图片评估仍使用原机checkpoint路径，迁移边界见[课程说明](../course/README.md)。材料PDF工具额外需要ReportLab、pypdf和相应字体，PPTX工具需要Artifact Tool运行环境，这些不属于模型训练依赖。
