# 第十四轮双语课件与 PDF 核验

2026-11-22。最终[双语 PPTX／PDF](README.md)已使用本机 Microsoft PowerPoint 16.0 后台只读渲染和导出，PDF 元数据标识为 Microsoft PowerPoint 2021。当前 PDF 来自最终原生 PPTX，全部 12 页均保留；另用 Poppler 渲染检查中文字体、表格、图表与问答页。

| 检查 | 实际结果 |
| --- | --- |
| 页序与播放范围 | 两版各 12 页；第 1–8 页主讲，第 9–12 页隐藏问答；两份 PDF 包含全部页面 |
| 编辑性 | 每版 2 个原生图表、5 个原生表格、2 份嵌入 XLSX；文字与流程元素可编辑 |
| 数值与表格 | 共 178 个数值单元；原生表格全部文本与 authoring JSON 一致，主结果／完整对照／原成本另核对科学 JSON 与 CSV |
| 图表 | 共 16 个图值；缓存、系列、类别及工作簿对应来源，工作簿序列化容差 1e-12；Δ 图轴 −1..0 pp，成本共同轴 0..8 ms |
| 统计复算 | 从 seed-differences.csv 重建 24 组“域×比较×视图”的五 seed 差值、均值／样本 SD 与 df=4 双侧 t95；M 另核对两视图均值 |
| 层次区间 | 使用已保存且此前独立审计的 10,000 次层次配对区间，本次没有重新抽样 |
| 讲者备注 | 两版 24 页与各自源备注全文对应，包含分母、原始精度、共享抽样、成本异常与历史范围 |
| 原生版面 | 最终 24 页 PowerPoint 全页预览已检查，关键页另全尺寸检查；文字框和每个表格单元无边界超出 |
| PDF | 两版 24 页 Poppler 渲染与全页预览已检查；数值表格与图标签可提取，原生导出摘要绑定最终 PPTX |
| 原设计 | 每版原 master／layout／theme 的 6 个包内部件字节一致，三张第十二轮案例 PNG 保留原字节并明示历史版本 |
| 科学来源 | 重核 136 份来源，其中 122 份第十四轮封存执行源码；科学报告、模型和预测未修改 |
| 旧版归档 | 29 文件、22,484,786 字节；PowerShell Copy-Item 归档，逐文件大小／SHA-256 一致 |
| 课程同步 | presentation-final.pptx／presentation.pdf 为核验后中文版精确副本，其他 6 份课程 PDF 原摘要保留 |

自动结果见[verification-round14.json](deliverables/verification-round14.json)。完整原生渲染收据、源码导出和失败保留本地工程；成品与公开证据摘要见[manifest.json](deliverables/manifest.json)。

## 科学口径

主比较 C25-A − MSP。五组 main/A/B 为 142/143/144 起每组加 100，共 15 次、各 200 epoch。五组共用近重复连通组划分，每组重新拟合 Scaler／LR 和校准阈值。STL 剔除 monkey、car 映射 automobile，RGB 用 Pillow bilinear 缩到 32×32，保留十类输出，frog 预测计错。CINIC 是历史确认集，STL 为本轮新增确认；所测数据在本次评分后均不能再用于新的独立调参确认。

CINIC／STL 平均 M 差 −0.668881／−0.630519 pp，seed t 与层次区间上界均小于零，两域各 5/5 改善。相对完整 R1-A 的质量保持两域均未通过。第 9 页列 MSP、Margin、DOCTOR-α、Deep Ensemble、RM-Clean、R0、R1-A/B、C25-A/B 和补充 Entropy，Ensemble 用自己的预测／错误标签。完整 AUROC、AURC、风险覆盖曲线、accuracy、分类与识错概率校准在正式来源中分别保存。

第 7 页是共同去除 CINIC 块 3／STL 块 6 后的事后点数描述，全部方法、seed 和视图共同操作，无新计时或新区间，不替代预定判据。第 10 页保留原始均值与 pooled P95；正式 P95 判据用“五 seed 内 P95 均值之比”，不可与 pooled 值混算。备注保留 22,303.5 秒睡眠请求、46.37 秒未知慢请求、完整区间、吞吐与共享显存口径。

第 11 页是第十二轮固定 ID 历史案例。第 12 页逐一标明 early-exit 第 7／8／9 轮的各自参照、负结果及停止阶段；旧出口头 seed 共用主干，不能当作五次完整训练证据。新单出口蒸馏研究尚未执行。

## 制作恢复与边界

首次中文原生导出因删除图例后遗留空组失败，已修正；初始 SVG 诊断、失败导出与 `review/native-v1/` 视觉版本保留。原生初检发现门控标签与连接线相交、成本标题与图标重叠、英文成本表头换行，已在 authoring 修订后重新导出与原生渲染。两个图表因数据拓扑变化各保留 1 条重建提示，最终数据与实际 PowerPoint 版面均已核对。

沙箱内 PowerPoint COM 访问曾被拒绝，经已授权权限提升后完成。PDF 使用现有 Poppler 复核；课件工具环境缺少 fitz／pymupdf，未使用这两个库，也未安装无关依赖。完整工具环境 pip check 本轮未运行，实际导出、PowerPoint／Poppler 渲染成功。

原 native export 保留，另一副本仅对第 9–12 页增加 show=0，其余包内部件逐字节一致。最终文件复制后再核对 SHA-256。原实验测试本轮未重跑，本次核验聚焦材料与来源。7 分钟是讲稿预算，人工排练、实质贡献和平台提交没有因自动制作而完成。

## 复核入口

从仓库根使用已有本地课件工具 Python 环境：

```powershell
outputs/presentations/tooling/venv/Scripts/python.exe -B scripts/verify_presentation_results.py --deliverables --output outputs/presentations/verification-new.json
```

命令拒绝覆盖旧报告，需要完整本地 authoring、原生渲染与归档来源。Git 克隆可阅读 PPTX／PDF、公开摘要和清单，完整制作工程仍留本地。`scripts/update_presentation_results.py` 更新新导入工程的数据，`scripts/render_presentation_native.py` 后台只读生成 PNG／PDF；重新制作先用 ppt-master 原生导入、容量检查和 roundtrip 导出流程，并选择新输出路径。
