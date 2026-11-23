# 本次双语课件与 PDF 核验

2026-11-24 完成同步。两版最终[课件](README.md)分别通过 Microsoft PowerPoint 16.0 后台只读逐页渲染及 PDF 原生导出。中文最终渲染保存在制作工程的 `native-render-2/`，英文修正流程框后为 `native-render-3/`。两份 PDF 均保留全部 16 页，包括隐藏问答；Poppler 又渲染全部 PDF 页检查字体、图表与案例。

| 检查 | 本次实际结果 |
| --- | --- |
| 结构与播放范围 | 两版各 16 页；1–11 页主讲，12–16 页隐藏；两份 PDF 均含 16 页 |
| 编辑性 | 每版 3 个原生图表、6 个原生表格、3 份嵌入 XLSX，文字、流程可编辑 |
| 正式名称与叙事 | 封面含正式全称；正文／备注不使用实验简称；分析病例均来自第十四轮 |
| 数值表格 | 154 个数值单元逐一对上保存科学证据与 authoring JSON，PDF 数值一致 |
| 图表与工作簿 | 36 个图值与缓存／XLSX 对上来源，包括教学预算图；双语图数据一致 |
| 图表坐标 | 两版共 6 个对象，10 次坐标工具调用；按最终 SVG 轴尺度和 plot area 核对柱端，聚类柱位置／宽度另按类别槽公式检查 |
| seed 统计 | 从原始 CSV 独立重建 24 组“域×比较×视图”的五组差、均值、样本 SD 和 df=4 双侧 t95；M 对上两视图均值 |
| 层次区间 | 使用此前独立审计的 10,000 次保存区间，本次没有重新抽样 |
| 接受变化 | 20 切片，8,037,590 分数与同数量接受布尔值独立重建，净少漏错对上正式风险差 |
| 真实病例 | 4 张展示图的 PNG 原字节、RGB32 像素、原图 ID、实际调用与正式数组一致；包含组合对象中的图片 |
| 备注 | 双语共 32 页，逐页与源 Markdown 相同；公开完整备注从同一源复制 |
| 视觉 | 最终 PowerPoint 页面与两版全部 PDF 页检查，关键页单独查看；英文流程文字挤框和负柱类别标签位置已修正 |
| 来源 | 122 份封存执行源码和错误分析的 50 份原始来源摘要一致；正式模型、预测和统计未修改 |
| 旧版与失败 | 43 份旧公开文件及内部被替代文件经原生 PowerShell 归档，逐文件数量／大小／SHA-256 核对；历史渲染及失败保留 |
| 课程同步 | presentation-final.pptx／presentation.pdf 与新版中文逐字节一致；其他 6 份课程 PDF 摘要保持原值 |

自动结果见[verification-narrative.json](deliverables/verification-narrative.json)。[chart-verification.json](deliverables/chart-verification.json)绑定最终 SVG，替代本地先前坐标清单；旧清单留作制作历史。[成品 manifest](deliverables/manifest.json)记录成品、来源证据和验证摘要，课程与预览分别有对应清单。

主比较的 CINIC／STL 平均 M 差为 −0.668881／−0.630519 pp，两域各 5／5 改善，t 与层次区间上界均小于零；相对始终调用辅助 A 的质量保持标准两域均未通过。成本主图是共同去除异常块后的事后点估计，无新区间；原始成本和预定区间完整保留，不能用去块点数替代预定成本判据。三成员集成使用自己的预测及错误标签，分类概率与识错概率的校准分别统计。

最初负柱图把 seed 标签放在零轴附近，已在 SVG 源设定类别标签 low，并调整 plot 左边界，再导出渲染。英文流程主模型文本挤框，已在源稿缩短措辞并调整字号，最新原生页和 PDF 重新查看。图片读取初次未递归检查组合对象，已修正核验后通过。失败与被替代版本保留本地，不改历史证据来宣称通过。

最终导出先生成可编辑原生包，另一个新副本只给第 12–16 页设置 show=0，其他 ZIP 部件逐字节不变。渲染源只读且无可见窗口，导出后再次验证源摘要未改变。真实输入只有32×32，放大模糊如实保留；最终 SVG 检查零阻塞，另有7条非阻塞提示（原图片放大及冗余字号）。

在完整本地制作工作区，用已有课件 Python 环境复核：

```powershell
outputs/presentations/tooling/venv/Scripts/python.exe -B -m scripts.verify_presentation_narrative --render-dir native-render-2 --render-dir-en native-render-3 --deliverables --output outputs/presentations/narrative-verification-new.json
```

命令拒绝覆盖旧报告，读取最终 PPTX／PDF、SVG、备注、工作簿、错误账、来源和归档，不运行模型实验。[analyze_presentation_errors.py](../../../scripts/analyze_presentation_errors.py)复算保存预测并提取真实图像；[prepare_presentation_narrative.py](../../../scripts/prepare_presentation_narrative.py)只填命名证据对象及设定问答页隐藏；[render_presentation_native.py](../../../scripts/render_presentation_native.py)后台只读生成新 PNG／PDF。旧课件更新与核验脚本仍对应其历史工程。

本次没有新训练、模型推理、计时或 bootstrap。完整工具环境依赖检查和模型测试未重跑；实际导出、PowerPoint、Poppler 及独立核验成功。420 秒是讲稿预算，人工排练、团队实质贡献和课程平台提交须另有记录。
