# GitHub文件与提交范围

项目仓库：[szh992c/ece4450j-final-project](https://github.com/szh992c/ece4450j-final-project)，当前分支`main`，远端`origin`为`git@github.com:szh992c/ece4450j-final-project.git`。团队：Duo Lin（524370910195）、Ziheng Shao（524370910255）。本次准备文件、核对忽略规则并给出命令，实际暂存、提交与推送由用户执行。

## 随代码上传

| 文件／目录 | 内容与用途 |
| --- | --- |
| `README.md`、`requirements.txt`、`CHANGELOG.md` | 项目入口、固定直接依赖和逐次变更记录 |
| `.gitignore`、`.gitattributes` | 排除本地数据／缓存，固定文本LF换行，PDF／PPTX／图片按二进制处理 |
| `src/`、`scripts/`、`tests/` | 训练、评估、复现、材料生成及测试；包括本轮新增B3文件 |
| `docs/course/*.md`、`course-metadata.json` | 当前英文Proposal、报告、AI用途和两人贡献记录 |
| `docs/course/deliverables/` | 当前7份PDF与PPTX的小型展示副本；Proposal实测一页 |
| `docs/course/assets/` | 当前Markdown使用的图表与少量案例图，保证GitHub可显示 |
| `docs/course/data/` | 用于展示的数据表、汇总与图表来源映射；不包含逐图logits或训练特征缓存 |
| 其他`docs/` | 研究、实验设计、报告和历史结论，实际运行目录按原路径记录 |
| `third_party/` | 已核对的作者源码片段、固定版本说明和原许可证 |
| `data/.gitkeep`、`outputs/.gitkeep`、`outputs/README.md` | 保留本地数据／输出目录入口及说明 |

`docs/`、`src/`、`scripts/`、`tests/`已有真实文件，旧的四个`.gitkeep`已删除。`data/`和`outputs/`使用忽略目录内容、单独放行入口文件的规则，Git克隆后能保留这两个目录。

## 保留本地

- `data/`中的CIFAR下载、受扰数组和运行时划分文件。
- `outputs/`中的权重、完整预测、bootstrap、计时、审计、训练历史、构建稿及复现ZIP。
- `.venv/`、`__pycache__/`、`tmp/`、`.chart-data-*/`、日志和`.env`文件。
- `docs/course/_archive/`中的被替代来源稿，以及根目录课程要求PDF`IntroML-FinalProject.pdf`。

仓库不保存`.pt`、`.pth`、`.ckpt`、`.joblib`、`.npy`、`.npz`和`.zip`。如需分享完整冻结实验，单独分发已经核验的复现包；GitHub Releases或其他文件服务的实际上传需要另行执行。

当前`.gitignore`不会从Git历史删除已经跟踪的文件。本次检查未发现已跟踪的模型权重、原始数据或ZIP；已跟踪的三篇论文PDF与作者许可证保留。最大仓库文件是`docs/references/2211.15259v2.pdf`，8,079,086字节（7.71 MiB）；当前报告PDF为2,015,022字节（1.92 MiB），均可直接放入Git，无需Git LFS。

`.gitattributes`将文本统一为LF，PDF／PPTX／图片按二进制处理。现有Python源码已经使用LF，本次检查未发现Python文件含CRLF。Windows暂存时若提示“CRLF will be replaced by LF”，表示应用该换行约定。四个旧`.gitkeep`的删除会随本次提交记录，新入口文件为`data/.gitkeep`和`outputs/.gitkeep`。

核对结果：原始CIFAR数据、`best.pt`、ZIP、`.venv/`、课程源稿归档和根目录课程要求PDF均被忽略；当前英文Proposal PDF与三个目录入口文件可收录。GitHub上的当前报告图片与成品使用`docs/course/`路径。实验历史中的本机`outputs/`链接需要本地产物或复现包，单靠克隆仓库不能打开这些完整运行证据。

## 提交前查看与操作

在PowerShell中进入项目根目录，先预览待收录范围：

```powershell
Set-Location -LiteralPath 'D:\ece4450j-final-project'
git status --short
git add --dry-run --all
git diff --check
```

以下命令显式暂存上述目录、根目录配置和两个本地目录入口，记录已删除的四个旧`.gitkeep`，同时遵守`.gitignore`：

```powershell
git add -A -- .gitignore .gitattributes README.md CHANGELOG.md requirements.txt src scripts tests docs third_party data/.gitkeep outputs/.gitkeep outputs/README.md
git diff --cached --stat
git diff --cached --name-status
git diff --cached --check
```

检查输出应包含代码、Markdown、少量图表／结果表／PDF／PPTX，以及四条旧`.gitkeep`删除；不应包含完整数据、模型、ZIP、缓存或`outputs/_archive/`。然后创建提交并推送：

```powershell
git commit -m "Update B3 proposal, team materials and repository packaging"
git push origin main
git status --short
```

这些实际暂存／提交／推送命令本次没有执行。当前工作区还有此前会话累积的B3代码和文档；上述范围会将它们一并提交。若只要保存本地提交，可停在`git commit`。若推送提示远端领先，先保留本地提交再运行`git pull --rebase origin main`；遇到冲突按提示解决后继续，随后重新`git push origin main`。不使用强制推送。

克隆仓库后安装根目录依赖、按[环境指南](environment.md)下载数据并运行训练。已有权重／预测的缓存回放需要另取得完整复现包，单靠代码仓库不能重现保存结果。当前完整B3图片评估仍使用原机checkpoint路径，迁移边界见[课程说明](../course/README.md)。材料PDF工具额外需要ReportLab、pypdf和相应字体，PPTX工具需要Artifact Tool运行环境，这些不属于模型训练依赖。
