# B3 集成识错与 SURE 诊断：课程演示

2026-12-02 更新。当前中文课件为 [current-method-zh-20261202.pptx](deliverables/current-method-zh-20261202.pptx)，同名 [PDF](deliverables/current-method-zh-20261202.pdf) 已同步到课程目录。它把 B3 三成员集成和固定答案对照作为主实验，把 Round 21–24 作为 SURE 诊断和负结果边界；第 9 页和第 16 页已加入固定答案外部评分的 GPU batch 1 成本区间。2026-11-23 的中英文成件保留为上一版，不再代表当前方法定位。

上一版正式方法名称为 **风险引导的按需辅助错误检测 / Risk-Guided Conditional Auxiliary Error Detection**，正文称“按需辅助方法”。课件面向具有 ML／DL 基础的听众，从置信度、接受预算和错误风险开始解释，再介绍辅助模型的作用。

两版均为 **11 页主讲＋5 页隐藏问答**。PDF 保留全部 16 页；七分钟是讲稿时间分配，尚未记录团队人工计时排练。

| 语言 | 可编辑 PPTX | 16 页 PDF | 精简讲稿 | 全页预览 |
| --- | --- | --- | --- | --- |
| 中文 | [current-method-zh.pptx](deliverables/current-method-zh.pptx) | [中文 PDF](deliverables/current-method-zh.pdf) | [中文讲稿](talk-zh.md) | [中文预览](assets/contact-sheet-zh.png) |
| English | [current-method-en.pptx](deliverables/current-method-en.pptx) | [English PDF](deliverables/current-method-en.pdf) | [English script](talk-en.md) | [English preview](assets/contact-sheet-en.png) |

当前版 PDF 由 Microsoft PowerPoint 只读导出，共 16 页，其中 12–16 页隐藏供问答。上一版的两份 PPTX/PDF 及讲稿仅用于历史复核。

[课程 presentation](../../course/presentation.md)和课程目录中的 PPTX／PDF 同步为中文版。两版各有 3 个原生图表、6 个原生表格、3 份嵌入工作簿和 16 页讲者备注，图表数值与正文均可编辑。

| 部分 | 页码 | 听众需要理解的内容 |
| --- | --- | --- |
| Motivation | 1–3 | 高置信答案也可能错误；在相同接受数量下比较错误风险 |
| Method | 4–5 | 主模型先给类别，风险评分决定是否询问辅助，再决定接受或拒答 |
| Result / comparison | 6–7 | 与 MSP、Margin、DOCTOR-α、完整辅助及三成员集成比较；五组收益与区间 |
| Analysis | 8–9 | 本轮完整错误账与真实图片：新拦下、新放回、仍漏掉的错误 |
| Limitation | 10 | 完整辅助的质量保持目标、高置信盲区及成本测量边界 |
| Conclusion | 11 | 平均识错收益、计算取舍与适用范围 |
| 隐藏问答 | 12–16 | 训练隔离、全部对照、其他指标、原始成本和 early-exit 历史 |

主比较为按需辅助 A 相对 MSP。M 是干净与同一原图配对受扰 risk@90 的等权平均；CINIC 每视图接受 59,308／65,897 张，STL 接受 6,455／7,172 张，均取 ceil(0.9N)。同预算排序指标与部署冻结阈值的实际覆盖分别解释。

| 平均 M 差，pp | CINIC 历史确认集 | STL 共同九类 |
| --- | ---: | ---: |
| 五组均值 | −0.668881 | −0.630519 |
| seed 样本标准差 | 0.134433 | 0.189783 |
| 双侧 seed t95，df=4 | [−0.835802, −0.501960] | [−0.866166, −0.394872] |
| 层次配对 bootstrap95 | [−0.790833, −0.558442] | [−0.839793, −0.419481] |

两域均为 5／5 组改善，预定平均收益标准通过。相对始终调用辅助 A 的平均 M 差为 +0.022594／+0.086754 pp；**两域质量保持标准均未通过**。三成员集成的绝对 M 更低，但它重新确定预测类别，需要自己的错误标签，不能把全部收益归于保留主类别的错误排序。

错误分析采用第十四轮两域、五组、两个视图的完整预测，独立复算 8,037,590 个分数及同数量的接受布尔值。平均预测事件如下，计数不是唯一原图数。“拦下”表示拒答原先接受的错误，主分类答案保持相同。

| 接受变化 | CINIC 平均事件数 | STL 平均事件数 |
| --- | ---: | ---: |
| 新拦下错误：MSP 接受 → 本方法拒答 | 2,182.4 | 169.3 |
| 新放回错误：MSP 拒答 → 本方法接受 | 1,785.7 | 128.6 |
| 仍漏掉错误：两法共同接受 | 16,281.1 | 1,122.9 |
| 净少漏错：新拦下 − 新放回 | 396.7 | 40.7 |

第 9 页三例均来自本轮 CINIC 第一组干净视图，图片保留实验使用的 32×32 RGB 像素，并注明原图 ID 与实际辅助调用。另在第 2 页用本轮 STL 高置信错误引出动机。案例用来解释现象，收益由完整预测与预定区间判断。详见[错误分析说明](error-analysis.md)、[逐切片 CSV](deliverables/error-accounting.csv)和[来源证据](deliverables/error-analysis.json)。

成本主图采用事后共同去除异常块后的点均值：相对完整辅助 A 节省 34.69%／38.33%，相对 MSP 耗时 1.40／1.33 倍。该图没有新区间。原始节省 98.10%／42.61% 包含 Windows 睡眠与原因未知慢请求，原值、预定区间和测量范围在第 15 页及[正式成本说明](../../experiments/round14/cost-events/README.md)保留。当前方法完成整个主模型，节省来自少调用辅助；主干 early-exit 的历史结果与尚未执行的蒸馏建议在第 16 页分别说明。

两版已完成 Microsoft PowerPoint 后台只读逐页渲染及 PDF 导出，另用 Poppler 渲染全部 PDF 页。154 个数值表格单元、36 个图值及工作簿数值、24 组 seed 统计、122 份封存执行源码、真实案例像素和来源摘要均通过核验。完整范围见[验证说明](verification.md)、[独立验证](deliverables/verification-narrative.json)和[成品清单](deliverables/manifest.json)。本次没有新训练、模型推理、计时或 bootstrap。

目录名保留最初制作日期，当前版本由 manifest 标记。旧公开文件与内部被替代版本通过 PowerShell 归档并逐文件核对大小／SHA-256，凭证为[prior-version-archive.json](deliverables/prior-version-archive.json)；完整制作工程与失败保留在本地 `outputs/presentations/`。历史比较 JSON 的范围见[交付目录说明](deliverables/README.md)。[策划](solution.md)与[来源说明](briefing.md)已对应本次六部分教学结构；完整科学结论以[第十四轮正式报告](../../experiments/round14/results.md)和[复核](../../experiments/round14/review.md)为准。
