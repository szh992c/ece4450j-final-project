# 课程材料与提交说明

更新日期：2026-11-15。实验和课程技术材料已整理；团队姓名／学号、成员分工、课程页数与展示时长、AI 使用要求仍需补充。当前文件保留这些待确认事项，没有代填身份或声称已提交。

## 材料入口

| 材料 | 可编辑来源 | 成品 |
| --- | --- | --- |
| Proposal | [Markdown](proposal.md) | [2 页 PDF](../../outputs/course-materials/deliverables/proposal.pdf) |
| Baseline Checkpoint | [Markdown](baseline-checkpoint.md) | [2 页 PDF](../../outputs/course-materials/deliverables/baseline-checkpoint.pdf) |
| Final Report | [Markdown](final-report.md) | [8 页 PDF](../../outputs/course-materials/deliverables/final-report.pdf) |
| AI-use Statement | [Markdown](ai-use-statement.md) | [1 页 PDF](../../outputs/course-materials/deliverables/ai-use-statement.pdf) |
| Presentation | [逐页讲稿与来源](presentation.md) | [20 页 PPTX](../../outputs/course-materials/deliverables/presentation.pptx) |

课件包含 18 页主讲、2 页备选，6 个原生表格、12 个可编辑图表及嵌入工作簿；四个代表条件的 16 万个 RC 曲线点完整保留。课程尚未提供展示时长，18 页主讲不是课程规定的页数。

报告与课件沿用冻结结果：RM-Clean 干净 AUROC 0.924725；四特征增强的受扰宏平均差值 −0.000361，95% 区间包含 0。没有按最终测试结果更换主模型或主指标。

## 两个压缩包

运行 `python scripts/build_submission.py --archive-stage` 后，成品位于 `outputs/course-materials/`：

- `course-materials.zip`：4 份 PDF、PPTX、课程 Markdown／元数据、三张论文图及六张案例图。解压后从 `docs/course/README.md` 进入；保留项目相对路径，使报告源文件中的图片链接有效。
- `reproduction-package.zip`：上述材料、项目代码／测试／文档、分类器 checkpoint、RM／scaler／阈值、数据划分、训练特征缓存、最终 13 万条预测、完整 RC 表和保存的 bootstrap 结果。另含材料数据与检查记录。

复现包内 `package-manifest.json` 逐文件记录大小与 SHA-256；压缩包的大小和 SHA-256 在包外 `package-summary.json` 中。不包含 CIFAR 原始数据集、虚拟环境或临时构建目录；六张用于说明的案例图片仍包含在内。

## 解压后复现

以下命令从**复现包解压根目录**运行。已验证 Windows、Python 3.11 及项目固定依赖；跨操作系统路径迁移尚未验证。按项目根 README 安装依赖，可使用 CPU 进行缓存回放。

```powershell
conda activate ece4450j
python -m unittest discover -s tests
python -m scripts.replay_submission
```

回放入口先校验实验 manifest，再验证迁移后的模型和源码摘要；只改写输出副本中的路径，保留原协议。它重算全部 13 条件、8 种方法的分数、AUROC、AURC、ECE 和固定阈值结果，要求 `metrics.csv` 与原结果逐字节一致，再生成三张核心图和六类案例表。输出写入新的 `outputs/submission-replay-时间戳/`，不加载原始图片、不训练模型、不重选阈值。配对 bootstrap 结果保留在原实验目录，本命令不重跑 bootstrap。

运行单张图片 Demo 前，为本地目录生成协议副本：

```powershell
python -m scripts.relocate_protocol --output outputs/final-protocol-local.json
python -m src.demo --protocol outputs/final-protocol-local.json --image outputs/final-analysis-20261115-002450-037160/case-2-clean-id779.png --device cpu
python -m src.demo --protocol outputs/final-protocol-local.json --gui --device cpu
```

协议输出若已存在，重新运行时指定新的 `--output` 文件名；程序拒绝覆盖。迁移前后所有资产摘要及阈值一致才可使用。原始 `src.analyze_final` 命令绑定原实验目录和图片数据，解压后的无图片复算使用上述 `scripts.replay_submission`。

CPU 与原 GPU 重新推理的分数不保证逐位一致。本次六张案例、三种方法的 18 次 CPU 检查中，类别及接受决定全部一致，可靠性分数最大绝对差约 0.000442；严格的 `1e-5` 概率一致性检查未通过。该差异不影响上述缓存回放的逐字节一致性，完整记录见 `outputs/course-materials/review/submission-replay-audit.json`。

若需要重新执行完整图片推理，下载官方数据后使用本地协议：

```powershell
python -c "from torchvision.datasets import CIFAR10; CIFAR10('data', train=False, download=True)"
python scripts/download_cifar10c.py
python -m src.evaluate_final --protocol outputs/final-protocol-local.json --device cuda
```

下载与推理会增加磁盘占用和运行时间；CPU 可将最后一个参数改为 `--device cpu`。CIFAR-10-C 原实验使用官方 HTTP Range 切片并保存 SHA-256，未验证发布的整包 MD5。

## 材料生成与检查

PDF 排版工具与实验环境分离，额外依赖为 `reportlab==5.1.0`、`pypdf==7.1.0`；原机位于 `.venv/`。PPTX 构建使用 Codex 的 `@oai/artifact-tool` 及 Presentations 技能，需给 `scripts/build_course_presentation.mjs` 提供 `--runtime-root` 与 `--skill-dir`。这些材料工具不属于训练或 Demo 的依赖。

`scripts/audit_course_materials.py` 在原工作区核对 PDF 数值、原生图表及源文件摘要；保存结果位于 `outputs/course-materials/review/content-audit.json`。上次会话已检查最终页面，本次接续以数据、结构、缓存回放和 ZIP 完整性检查为主，没有重复逐页看图。未声称在 Microsoft PowerPoint 中做过人工检查。

打包脚本首次运行不加参数，创建 `outputs/course-materials/reproduction/`；检查副本后运行 `--archive-stage` 刷新来源并创建 ZIP。已有 ZIP 会被拒绝覆盖。修改报告正文或课程信息后，需要重新生成对应 PDF／PPTX 再重新打包，不能只更新 Markdown。

2026-11-16 目录整理已核对复现 ZIP 的全部 221 个文件与解包副本逐字节摘要一致，随后清理重复的 `reproduction/`。解包检查独有的缓存回放与本地协议保存在 [outputs/_archive/course-package-check/](../../outputs/_archive/course-package-check/)；两个 ZIP 和现有成品保持原字节。需要查看原提交快照时，从 `reproduction-package.zip` 解压到新目录；归档验证记录中的本地协议仍引用原解包路径，重做 Demo 时应重新运行路径迁移命令。

## 提交前补充

在 [课程元数据](course-metadata.json) 和相应成品中补齐团队信息，按课程实际要求核对页数、展示时长、文件命名和 AI-use Statement。技术材料与本地打包已经完成不代表课程平台上传或团队人工确认已经完成。
