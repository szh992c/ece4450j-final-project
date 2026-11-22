# 当前方法演示：第十四轮中英文两版

更新日期：2026-11-22。课件已同步固定 C25 配方的五组完整训练与 STL-10 共同九类确认，保留原教学版式。两版均为 **8 页主讲＋4 页隐藏问答**；PDF 包含全部 12 页，主讲计划 7 分钟。

| 语言 | 可编辑 PPTX | 12 页 PDF | 精简讲稿 | 全页预览 |
| --- | --- | --- | --- | --- |
| 中文 | [current-method-zh.pptx](deliverables/current-method-zh.pptx) | [中文 PDF](deliverables/current-method-zh.pdf) | [中文讲稿](talk-zh.md) | [中文预览](assets/contact-sheet-zh.png) |
| English | [current-method-en.pptx](deliverables/current-method-en.pptx) | [English PDF](deliverables/current-method-en.pdf) | [English script](talk-en.md) | [English preview](assets/contact-sheet-en.png) |

[课程 presentation 入口](../../course/presentation.md)及其 PPTX／PDF 已同步为上述中文版。其他课程报告、PDF 和历史 ZIP 仍按各自版本解释。

主线为：分类与识错 → C25 按需辅助 → 四个主特征与四个辅助信号 → 五组训练和评分前封存 → 平均风险收益 → 实际成本 → 结论范围。第 9–12 页分别列全部对照、原始成本与统计口径、第十二轮历史案例、early-exit 尝试和后续研究取舍。

| C25-A − MSP | CINIC 历史确认集 | STL 共同九类 |
| --- | ---: | ---: |
| 五组平均 M 差，pp | −0.668881 | −0.630519 |
| seed 层标准差，pp | 0.134433 | 0.189783 |
| 双侧 seed t95，df=4，pp | [−0.835802, −0.501960] | [−0.866166, −0.394872] |
| 层次配对 bootstrap95，pp | [−0.790833, −0.558442] | [−0.839793, −0.419481] |

M 是干净与配对受扰 risk@90 的等权平均；各域分别接受 ceil(0.9N) 张图片。两域各五组全部改善，预定平均收益标准通过。相对完整 R1-A 的平均 M 差为 +0.022594／+0.086754 pp，但**两域的质量保持标准均未通过**；课件列出干净风险和区间边界。Deep Ensemble 的绝对 M 更低，它平均三成员概率并重新确定类别，不能把全部收益归于固定分类答案的识错排序。

成本主图使用事后共同去除异常块后的点均值：相对完整 R1-A 节省 34.69%／38.33%，相对 MSP 耗时 1.40／1.33 倍，该图没有新区间。原始节省 98.10%／42.61% 包含 Windows 睡眠／原因未知慢请求，全部原数据与预定区间保留在第 10 页和[正式成本说明](../../experiments/round14/cost-events/README.md)。C25 完成整个主模型前向，节省来自少调用辅助；主干 early-exit 的第 7–9 轮尝试未通过当时质量／成本联合要求，新蒸馏方案只是建议。

每版有 **2 个原生图表、5 个原生表格、2 份嵌入工作簿和 12 页讲者备注**。第 9–12 页播放时隐藏，问答可手动跳转。中英文使用一致数据；备注保存精确数值、分母、来源和历史边界，精简稿用于排练。420 秒是时间分配，尚无团队人工计时记录。

两份最终 PPTX 已由本机 Microsoft PowerPoint 后台只读打开并逐页渲染，PDF 由同一最终 PPTX 原生导出，包含隐藏页；另经 Poppler 全页渲染检查。178 个数值表格单元、16 个图值、24 页备注、图表缓存与工作簿、历史案例原字节及来源摘要核验通过；五组差值、均值／SD 和 t 区间另从原 CSV 复算。详见[验证说明](verification.md)、[小型验证证据](deliverables/verification-round14.json)和[成品清单](deliverables/manifest.json)。

完整科学结果以[第十四轮报告](../../experiments/round14/results.md)与[独立复核](../../experiments/round14/review.md)为准，课件数据及来源摘要集中在[round14-results.json](deliverables/round14-results.json)。本次没有新训练、评分、计时或 bootstrap。

目录名称记录最初制作日期，当前成品版本由 manifest 标识为 2026-11-22。旧双语成品、课程 presentation、讲稿及入口共 29 份文件已逐字节保存在本地 `outputs/presentations/history/round14-update-20261122/`；制作工程位于 `outputs/presentations/current_method_zh_20261122/` 与英文对应目录。[旧策划](solution.md)、[旧来源准备](briefing.md)以及 deliverables 下第十二／十三轮 JSON 仅作历史记录，不是当前课件的结果依据。
