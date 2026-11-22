# 实验进度总览

更新日期：2026-11-22。本页是当前状态入口；各轮原方案、报告、模型和协议保持历史版本。

第十四轮已完成十五个主干 3,000 epoch、五组拟合封存、75 项评分、两域统计与 20 进程／100 块成本。C25-A 相对 MSP 的五组平均 M 差为 CINIC -0.6689 pp、STL 九类 -0.6305 pp；两域 seed t95 与层次 bootstrap95 区间均低于零，五组全部改善。相对完整 R1 的质量保持目标未通过。 STL 原始单图相对完整 R1-A 平均节省 42.61%，相对 MSP 耗时 1.326 倍。CINIC 原始节省 98.10% 含一条与Windows睡眠对应的 22,303.5 秒请求，STL 原值另含原因未知的46.37秒请求。事后共同去除含超过1秒请求的块后，CINIC／STL 节省点数为 34.69%／38.33%，不替代正式区间或判据。 [正式结果](experiments/round14/results.md) · [原始数值复核](experiments/round14/delivery/README.md) · [精度恢复](experiments/round14/cost-precision/README.md) · [支持归档](experiments/round14/archives-support.md)。

第十三轮历史结果：已按批准[第十三轮计划](experiments/round13/plan.md)完成按需辅助调用。开发固定25%档位，valid65,904原图、主版M30.149712%、MSP30.748221%，质量／44复验及来源bootstrap独立重建通过；三池单图均值节省38.04%／34.63%／29.65%，成本独立公式和250,560保存决定重放一致，运行已封存。[结果](experiments/round13/results.md)和[复核](experiments/round13/review.md)保留失败及工程修订；该轮没有新增训练或LR拟合。

2026-11-21[方法、重复实验与数据泄露审计](experiments/shared/data-leakage-audit-20261121.md)发现旧74,000张原图的跨集合近重复及正式RM对旧Policy／Check的训练重叠，该审计只读且保留历史范围。第十四轮随后重新按完整连通组隔离、统一训练范围、重拟可靠性模型并完成五组训练重复；具体来源数量和判定见本轮索引。

仓库发布前已整理导航和临时材料，正式结果继续按manifest保留，归档移动逐文件核对。[整理凭证](experiments/round14/repository/README.md)与[维护指南](guides/maintenance.md)保存登记保护、来源恢复和Git对象核验入口。

最新完成[第十二轮冻结R1独立确认](experiments/round12/results.md)：来源与排重后69,373原图、68,303近重复组，主R1-43的M相对正式RM下降0.273880pp，95%差值区间［−0.362036，−0.189855］pp，44复验也达门槛。七方法指标、全部2,000配对bootstrap、解释集合及125,280次完整成本调用独立核验。主版单图均值7.3266／7.3966ms、正式RM4.1869／4.2224ms；原预测类别不变，无新增训练或LR拟合，Demo／课程包未升级。高置信漏错与冻结阈值覆盖迁移仍保留为限制。

最新完成[第十一轮独立模型识错](experiments/round11/results.md)：固定seed43主辅助／44复验，20次五折LR＋4次Fit重拟，Fit／Policy／Check点门槛通过，预定主R1-43在旧Check相对正式RM的M下降0.555556pp。官方CINIC包大小／MD5核验通过，原提取器遇110张灰度L中的第一张失败，按计划结束，未做独立排重／评分／bootstrap或计时。独立质量未确认，Demo和课程包未升级。

[历史实体目录迁移](experiments/shared/directory-migration.md)完成177实体／2,384文件的逐字节核验，原132项登记字段和98恢复映射保留；第十二轮结束时为152项。当前217项登记、279条历史恢复映射与第十四轮三份恢复清单分别保存，完整入口见[登记表](experiments/runs.json)。全部正式模型、预测、协议、manifest、trajectory和ZIP按历史摘要保留。

最新完成[第十轮跨层统一评分](experiments/round10/results.md)：冻结主干与两个SDN出口，四组有界对照、固定Fit五折和内层三seed选轮。B1相对四特征B0的M增加0.037037pp、只有1/5折改善；B2仅3折有合格轮、B3为0折，按[计划](experiments/round10/plan.md)停止于Fit。186测试、依赖及独立复算通过；Policy／Check／CINIC／计时未执行，Demo未升级。

此前[目录整理与Proposal检查](experiments/shared/history/cleanup-20261118.md)归档326个文件、清理1,437个重复／缓存文件，按逻辑大小释放1.505 GiB，537个受保护文件摘要一致。该记录保留整理当时的状态；随后已填写两位成员姓名／学号并改写一页英文Proposal，当前成品见[课程入口](course/README.md)，确认的实际贡献仍待补。

课程B3已完成[三模型Ensemble固定历史比较](experiments/b3-ensemble/results.md)：干净准确率95.67%、受扰宏平均73.4475%，相对RM-Clean的risk@90分别下降0.477778／0.972222 pp，配对区间支持本次固定模型改善；单图平均时延7.96ms、原MSP2.75ms。原两个实验、训练EDA／受扰案例、一页英文Proposal和8页七分钟主讲＋2隐藏备选已整合至[当前课程材料](course/README.md)。团队为Duo Lin（524370910195）和Ziheng Shao（524370910255）；实际贡献、人工核验排练和平台提交待补，历史测试扩展不是新增独立确认。

续接交付已核对162项测试、依赖和全部35张渲染证据，当前审计入口已同步。两套候选ZIP在独立目录逐文件核验后完成原实验／B3缓存回放，各130,000条条件记录的CSV逐字节一致；正式包摘要和解包回放记录见[课程入口](course/README.md)。B3当前／历史／失败产物登记已补齐，未新增训练、图片推理或bootstrap抽样。

新增[其他剪枝与拒答质量方法核查](research/pruning-and-selective-quality.md)：建议优先检验 ZTW 式跨出口信息和 SelectiveNet 式选择性风险目标，BYOT／动态跳块／通道剪枝另作允许重训时的路线。仅完成研究，不是新实验结果或已批准计划；第九轮仍停止于 Policy，正式 Demo 继续使用 RM-Clean。

本地目录已整理：归档 32 个被替代／试跑／失败或未完成目录，保留复现包独有验证文件，清理重复解包副本、已合并下载分片和 Python 缓存，释放约 1.04 GiB。正式运行、依赖与冻结计划保持原路径；详见[整理记录](experiments/shared/history/cleanup-20261116.md)。

第九轮已完成[提前识错有界实验](experiments/round09/results.md)：D1 相对 layer3 MSP 的五折 M 改善 0.333333 pp，D2 未通过、D3 不进入；四个 Policy 份额全部评估，非零早拒最多改善 0.148148 pp，低于 0.20 pp 门槛。按计划在 Policy 停止，Check／历史确认／性能优化未执行。来源、11次LR、全部指标与策略独立复算通过。

新增[第八轮完整指标复核与机制说明](experiments/round08/round8-metric-confirmation.md)：全部计时／质量 bootstrap 重新回放，加入正式 RM-Clean、错误检出／校准／长尾对照；固定阈值 E-A 历史覆盖为 74.50%／56.82%，较低漏错伴随较多接管。同 90% 接受预算没有证实可靠性提升，早退错误仍绕过末层拒答。109 项测试与依赖检查通过，无新独立测试或 Demo 升级。

**第十四轮完整实验和归档已完成，主比较的平均收益达标；完整 R1 质量保持未通过。** 成本异常和原审计舍入容差失败完整保留，补充高精度审计通过；隔离子 agent 评审未完成。第十三轮及更早结论按各自历史数据与训练范围解释。

最新结果：[第八轮公平成本与固定路由诊断](experiments/round08/results.md)。两版等价优化、20块正式计时及独立复算完成；E-A相对优化完整A-LR在开发输入平均节省17.87%（95%区间16.65–19.07%），历史输入10.13%（8.72–11.49%），未达到两集均≥15%。E-Margin在历史输入仅快4.76%，P95增加5.70%。按[计划](experiments/round08/plan.md)结束性能扩展，未测另两seed的正式性能；其质量诊断均保留。

固定路由换回原A-LR后，历史M增量从0.177778降至0.027778 pp；主seed干净增量0.10 pp，M区间[-0.066667,+0.122222] pp，旧数据不能支持新的独立非劣结论。统一无增强预处理下，头训练准确率99.9175%，Fit94.1667%；历史早退集合平均MSP99.76%／99.66%，实际准确率94.41%／92.39%，存在泛化差距和置信度偏高。缺少逐epoch留出曲线，不能判定训练后期过拟合。

最新补充：[RM 改进空间诊断](experiments/diagnostics/results.md)已完成。逐变换稳定性 RM 在受扰开发集有小幅收益线索，但交叉验证尚未确认稳定改善；高置信错误与 ConfidNet 互补信息值得进一步检验。诊断模型仅在训练内折／Validation 评估，未升级主模型。

[第七轮结果](experiments/round07/results.md)：六个 SDN 出口头、真实条件推理、门控／末层 RM 比较及 10,000 张新增确认已完成。新增确认早退组合相对原 A-LR 平均快 16.2%；其中换为完整 Margin 已快 13.09%，早退相对完整 Margin 仅再快 3.58%（0.087064 ms），P95 增加 11.88%，尚无延迟置信区间。M 相对原 A-LR 增加 0.178 个百分点，未通过 0.10 个百分点上限。成本归因见第八轮计划，主分类器及正式 Demo 保留。

新增[效果与成本对照](experiments/cost/results.md)：已有四方法完整推理测量完成。本机 C版 P95 约 20.05 ms，MSP 约 4.31 ms；C版批量吞吐约为 MSP 的五分之一，历史每千张漏错收益偏小且依域变化。本次没有重训或新增质量评估。

随后完成[早期 RM 成本与文献重合核查](research/rm-cost-and-prior-art.md)：八方法同轮重测显示原 RM／A版约 3.2–3.4 ms P95，同轮 C版约 13.2 ms。MLP+Invariance（2018）与逐变换错误检测框架高度接近；原型／近邻也有直接先例，已补入计划的贡献边界。

[项目首页](../README.md) · [文档索引](README.md) · [实验与模型位置](experiments/README.md) · [全部运行清单](experiments/inventory.md)

## 1. 目前做到哪里

| 阶段 | 状态 | 已完成内容与主要结论 | 详细记录 |
| --- | --- | --- | --- |
| 第十四轮：五组完整pipeline与STL确认 | 完整实验／六阶段审计／归档完成 | 15成员3000epoch；C25-A主收益两域通过，完整R1质量保持未通过，完整成本含保留异常 | [结果](experiments/round14/results.md)、[成本观察](experiments/round14/cost-events/README.md)、[归档](experiments/round14/archives-support.md) |
| 第十三轮：按需调用辅助模型 | 完成，质量、复验与三池成本通过 | 25%开发档位；valid主版M相对MSP下降0.598510pp，实际调用19.33%／25.30%；三池单图节省29.65%–38.04% | [结果](experiments/round13/results.md)、[复核](experiments/round13/review.md) |
| 第十二轮：冻结R1独立确认 | 完成，质量及复验通过，成本已测 | CINIC同预算M下降0.273880pp，配对区间支持正收益；两次前向单图约为同轮正式RM的1.75倍，高置信漏错仍多 | [结果](experiments/round12/results.md)、[计划](experiments/round12/plan.md)、[复核](experiments/round12/review.md) |
| 第十一轮：独立模型识错 | 完成，独立质量未确认 | R1-43／44通过内部三阶段，CINIC灰度输入失败停止，无独立评分或成本 | [结果](experiments/round11/results.md)、[计划](experiments/round11/plan.md) |
| 分类器与数据划分 | 完成 | CIFAR-10 40,000／6,000／4,000 固定分层划分；ResNet-18 训练 200 轮，采用第 194 轮，Validation 准确率 95.50% | [分类器](experiments/baseline/classifier-training.md) |
| 可靠性基线 | 完成 | MSP、Margin、Entropy、DOCTOR；Validation 中 Margin AUROC 0.930876。完整性修正后的缓存可回放 | [基线](experiments/baseline/results.md) |
| 原 RM 与消融 | 完成 | 干净／增强 LR、去 Norm 消融、瓶颈诊断；干净 RM 训练集 6,000 张，5,704 正确、296 错误 | [MVP](experiments/baseline/rm-clean-mvp.md)、[诊断](experiments/diagnostics/reliability-bottlenecks.md) |
| 正式主实验 | 完成并冻结 | 10,000 张干净测试＋12 个受扰条件，共 13 万预测；RM-Clean 干净 AUROC 0.924725，四特征增强未确认主指标增益 | [正式结果](experiments/main/results.md) |
| B3 Ensemble与课程材料 | 扩展完成，两人署名已填写，实际贡献待补 | 新增seed43／44独立200轮、13条件对照及严格审计；一页英文Proposal、当前报告、EDA、8＋2页PPTX及本地复现包 | [结果](experiments/b3-ensemble/results.md)、[交付](course/README.md) |
| 第一轮：原型／kNN | 完成 | 原型信号改善排序；kNN 一致率饱和，未带来额外收益 | [第一轮](experiments/round01/results.md) |
| 第二轮：距离／稳定性 A–D | 完成 | C 加稳定性后，增强 Validation 在 90% 保留率处接受错误从 A 的 407 降至 374；D 干净排序更高 | [第二轮](experiments/round02/results.md) |
| 第三轮：增强训练／阈值／CIFAR-10.1 | 完成 | C-Augmented 没有稳定额外收益；干净验证的 90% 阈值迁移后不保持 90% 覆盖 | [第三轮](experiments/round03/results.md) |
| 第四轮：树融合／辅助模型／CIFAR-10.2 | 完成 | 嵌套 CV、120 轮独立 ResNet-20 及新数据验证完成；新增模型未稳定减少 risk@90 | [第四轮](experiments/round04/results.md) |
| 第五轮：完整隐藏表示置信度头 | 完成 | 三个家族×三个 seed、嵌套分组选 epoch、九个最终头及六条件比较完成；risk@90 未超过 C-LR | [第五轮](experiments/round05/results.md)、[研究依据](research/confidence-heads-and-related-work.md) |
| 第六轮：ConfidNet 原法核验与适配 | 完成 | 作者源码与发布权重核验；500＋20 轮训练及 11 方法×6 条件比较；微调选回 epoch0，受扰排序局部改善、主要拒答指标未稳定改善 | [第六轮](experiments/round06/results.md) |
| 补充：RM 改进空间诊断 | 完成 | 计算完美排序下限、高置信错误和模型互补；两个固定特征方案的五折分组诊断完成，尚无稳定替代结果 | [数据分析](experiments/diagnostics/results.md) |
| 第七轮：SDN／退出门控／轻量 RM 组合 | 实现和有界实验完成，新增确认未通过 | 相对完整 Margin 平均仅快3.58%；组合相对原 A-LR 快16.2%，M增加0.178pp | [结果](experiments/round07/results.md)、[批准计划](experiments/round07/plan.md) |
| 第八轮：成本优先与固定路由诊断 | 完成，完整成本门槛未通过 | E-A在开发／历史平均快17.87%／10.13%；历史M仅增加0.027778pp，但无新增确认，按计划停止 | [结果](experiments/round08/results.md)、[计划](experiments/round08/plan.md) |
| 第九轮：提前识别最终错误与拒答剪枝 | 完成，Policy 质量门槛未通过 | D1五折M改善0.333333pp，早拒Policy最多改善0.148148pp，未达0.20pp；按计划停止，没有新增确认或性能结果 | [结果](experiments/round09/results.md)、[计划](experiments/round09/plan.md) |
| 第十轮：跨层统一评分与过拟合控制 | 完成，Fit质量门槛未通过 | B1的M增加0.037037pp；两个MLP未取得完整合格五折，未进入Policy／CINIC | [结果](experiments/round10/results.md)、[计划](experiments/round10/plan.md) |
| 补充：已有方法推理成本 | 完成 | 四方法、三轮、batch1／128 共 2,640 次计时；C版主要成本是五次主干前向，历史收益不足以证明整体性价比 | [成本分析](experiments/cost/results.md) |
| 补充：早期 RM 成本与先例 | 完成 | 八方法共 5,280 次计时与统计回放；六篇原文核查，早期轻量方案成本较低，核心思想已有先例 | [成本与文献重合](research/rm-cost-and-prior-art.md) |

## 2. 哪个模型是“现在的方法”

| 名称 | 含义 | 当前用途 | 权重／模型入口 |
| --- | --- | --- | --- |
| 历史主 ResNet-18 | 冻结的十分类器 | 第十三轮及以前与Demo；第十四轮另按新分组重训五组main/A/B | [best.pt](../outputs/experiments/baseline/runs/train-20261114-154340-749171/best.pt) |
| RM-Clean | 最初的四特征 LR（包含 Feature Norm） | 正式主实验与 Demo 默认方法 | [冻结协议](../outputs/experiments/main/runs/final-protocol-v1.json) |
| C／C-Clean／C-LR | 三个输出摘要＋原型差＋两个稳定性信号，共六列 | 历史结果参照，后续取消其多次变换新实验；三个名字指同一方案 | [第二轮模型包中的 C](../outputs/experiments/round02/runs/reliability-round2-20261115-135444-151748/models.joblib) |
| A-LR | 三个输出摘要＋原型差，共四列；一次主干 | 后续低成本完整推理参照；内部开发比较时按当前 Fit 重拟合 | [第二轮模型包中的 A](../outputs/experiments/round02/runs/reliability-round2-20261115-135444-151748/models.joblib) |
| D／D-Clean／D-LR | C 再加两列连续距离，共八列 | 保留对照，存在域间取舍 | [第二轮模型包中的 D](../outputs/experiments/round02/runs/reliability-round2-20261115-135444-151748/models.joblib) |
| C-HGB、Aux-LR、Aux-HGB | 树融合或独立辅助模型的分歧特征 | 第四轮已评估候选，未升级为正式主模型 | [第四轮融合模型包](../outputs/experiments/round04/runs/reliability-round4-finish-20261115-153056-846355/models.joblib) |
| 辅助 ResNet-20 | 272,474 参数、独立初始化、固定 120 轮 | 只为第四轮提供额外信号；不修改主预测类别 | [last.pt](../outputs/experiments/round04/runs/reliability-round4-auxiliary-20261115-152324-474409/last.pt) |
| Linear-BCE／MLP-BCE／MLP-TCP | 完整 512 维表示上的三个头家族，各三个 seed | 第五轮已评估；未替换 C-LR 或正式方法 | [九个头及训练折 scaler](../outputs/experiments/round05/runs/reliability-round5-development-20261115-172552-446143/heads.pt) |
| ConfidNet-Head／ConfidNet-FT20 | 原版 400 宽深头及独立置信度编码器流程的 ResNet-18 适配，seed=42 | 第六轮已评估；最佳头 epoch102，微调选回 epoch0，两个选优版本分数相同 | [权重与训练记录](../outputs/experiments/round06/runs/confidnet-r18-train-20261115-203353-588203) |

“正式 RM-Clean”与“探索 C-Clean／C-LR”不是同一个模型，不能因名字相近混用。风险、覆盖率和 AUROC 也分别回答不同问题。

## 3. 历史对照与补充结果

以下来自第四轮的 **CIFAR-10.2，2,000 个原图及其配对轻中度扰动视图**。每域保留 90%，接受错误越少越好；不能与上一轮 CIFAR-10.1 的数字当成同一测试集上的前后变化。

| 方法 | 干净接受错误 | 受扰接受错误 | 干净 AUROC | 受扰 AUROC |
| --- | ---: | ---: | ---: | ---: |
| MSP | 230 | 449 | 0.838475 | 0.815328 |
| Margin | 232 | 457 | 0.844054 | 0.812972 |
| 原 C-LR | 222 | 440 | 0.851677 | 0.821087 |
| C-HGB | 223 | 443 | 0.848648 | 0.819635 |
| Aux-LR | 222 | 447 | 0.856834 | 0.821883 |
| Aux-HGB | 224 | 454 | 0.851791 | 0.817422 |

Aux-LR 的干净 AUROC 相比 C-LR 增加约 0.0052，配对区间支持小幅收益；主要拒答指标没有确认的额外改善。高置信错误仍大量漏检。完整区间、固定阈值迁移结果及限制见[第四轮报告](experiments/round04/results.md)。

第五轮在相同已使用数据上补充完整表示头。CIFAR-10.2 的干净／受扰接受错误（90% 保留率，三个 seed 指标均值）为：Linear-BCE 267.7／470.0，MLP-BCE 236.3／457.7，MLP-TCP 237.3／460.3，均未优于 C-LR 的 222／440。新头最终都选到预定上限 200 epochs，不能据此否定更大预算或完整 ConfidNet；本轮已按有界方案收尾，不继续扩展搜索。[完整第五轮结果](experiments/round05/results.md)

第六轮已补 ConfidNet 原结构与复制编码器流程。CIFAR-10.2 干净／受扰接受错误为 **240／440**，C-LR 为 **222／440**；CIFAR-10.1 受扰接受错误 363，少于 C-LR 的 372，但配对区间不确认 risk@90 改善。作者发布模型 AUROC／AP 接近论文，risk@90 未复现补充表数值；Tensor／PIL 增强后端有少量像素差异。原方法与项目适配的完整边界见[第六轮报告](experiments/round06/results.md)。

## 4. 数据使用状态

| 数据 | 已有用途 | 后续应如何理解 |
| --- | --- | --- |
| Classifier Train 40,000 | 主分类器、参考库、辅助分类器及六个 SDN 出口头训练 | 训练数据 |
| Reliability Train 6,000 | RM／ConfidNet 开发；第七轮 Fit 3,000／Policy 1,500／Check 1,500，受扰视图跟随原图 | 历史开发数据；正式RM见过全部6,000图，旧Policy／Check对它不是留出，Fit内另有3对近重复跨CV折 |
| Validation 4,000 | 主模型选择、RM 开发、阈值选择及 ConfidNet AP 选模，多轮已查看 | 开发数据 |
| 官方 CIFAR-10 Test 10,000 | 正式主实验、作者 ConfidNet 发布权重核验 | 已用测试；76张有主训练pHash近邻，精确像素不同仍存在近重复；本轮过滤复算仅为事后敏感性分析 |
| CIFAR-10-C 选定 12 条件 | 正式主实验，共享上述测试原图 | 已使用的测试证据；不是 12 万个独立原图 |
| CIFAR-10.1 v6，2,000 | 第三轮首次外部评估 | 已使用；不再是未见选模数据 |
| CIFAR-10.2 test，2,000 | 第四轮首次外部评估，0 个精确重复 | 已用历史数据；与10.2 train有39对pHash近邻，来源ID互斥不足以保证图片独立 |
| CIFAR-10.2 train，10,000 | 第七轮冻结后一次性干净／受扰确认，精确去重后全部纳入 | 已用、确认未通过；近重复与旧10.2 test交叉，不能称全新独立原图 |
| CINIC test ImageNet来源，69,373排重原图 | 第十二轮冻结R1首次评分、配对受扰及分组确认 | 本次固定质量门槛通过；此后成为已用确认数据，不能在调参后复用为新的独立确认 |
| CINIC train ImageNet来源，67,458排重原图 | 第十三轮开发选择调用档位与阈值 | 已用开发数据；本轮完整来源／排重重建通过 |
| CINIC valid ImageNet来源，65,904排重原图 | 第十三轮冻结档位确认、44复验及成本 | 已用确认数据；本轮对全部旧来源的精确像素／pHash≤4排重重建通过，后续改法须另用未参与新调参的数据确认 |

后续可用已有数据继续开发诊断，但不能把反复选模后的同一批结果重新称为独立新验证。

## 5. 尚未做的事情

1. **新增开发需要新的有界计划**：第九轮保留停止状态，第十二轮固定候选独立确认已完成；进一步改变特征、覆盖预算、辅助seed或路线后，需要未使用的确认数据。完整重训作者VGG、ConfidNet多训练种子与其他微调配方未执行；本次未自动升级Demo或课程材料。
2. **团队人工核验与排练**：技术材料已整合两个原实验和ensemble，8页主讲预算420秒；尚无真实团队排练时长记录，需各成员解释完整流程与问答。MC dropout未做，温度缩放仍为可选项，无课程要求继续剪枝。
3. **团队贡献与提交证据**：两位成员的姓名／学号已填写，实质贡献表与人工核验记录待补，平台提交和最新Canvas安排尚未核验。课程PDF的日期、7＋3分钟时长与AI允许范围已记录，报告页数和幻灯片数量没有规定上限。
4. **版本提交**：当前已发布版本为`5ad9147`；本轮新增审计脚本／证据／文档尚未提交或推送，大数据和完整输出按现有规则仅保存在本地。

## 6. 证据与当前限制

最新第十二轮：217项完整测试与pip check通过，来源、585指标字段／2,000配对bootstrap、125,280成本调用／84统计字段独立复算；49,267原图视图案例及历史摘要保护的最终核验见[交付清单](../outputs/experiments/round12/audits/delivery-20261119/delivery-verification.json)。prepare遗漏的间接源码绑定以评分后工程修订保存，不能称起跑时已有完整冻结；高置信错误和固定阈值覆盖迁移完整报告。

最新B3：686个指标字段独立复算、全部保存比较区间／540行计时复算、45组显式bootstrap核对与1,152个预测重推，最大logit差0。来源关联回归测试防止混用评估和审计；当前完整测试、成品／ZIP与解包回放检查见课程交付记录。原始数据不打包，恢复训练状态保留但未断电演练。

最新第八轮：99项测试、pip check通过；独立复算208,800次正式计时、两集各全部10,000次延迟bootstrap、288,000条质量记录及四条件各7组全部2,000次风险bootstrap，36张校准表和划分交叉数核验通过。保留profile CSV保存失败、初版GPU预处理改变决定及审查修正前产物；正式运行没有按结果删长尾或追加第三版优化。成本未通过不是实现或审计失败。

最新第七轮验证：92 项测试、pip check、作者 SDN 头／交叉熵／梯度／Adam 一步、主干与 BN 冻结、真实后缀跳过及输出顺序恢复通过。独立审计复算 28,380 次正式计时、约 140 万条逐图记录，以及 Check／新增确认三种子的完整 2,000 次配对 bootstrap；15 组运行 manifest 与图表核对通过。新增确认失败是实验结果，不是审计失败。

第六轮历史验证：82 项测试、作者原始头／loss／梯度／Adam 一步一致、发布 VGG 完整推理、20 个 BN 冻结、模型重载和六条件全部 bootstrap 回放通过。当时对 16,000 条旧条件输入重新进行 ResNet 推理，类别／正确性与既有缓存完全一致；旧基线分数保持不变。PIL 增强逐像素一致性及原论文 risk@90 数值没有完全复现，已在报告中量化。

后续 RM 诊断完成来源核验、15 个外层模型重载、独立指标／显式抽样核验及图表检查；仅使用既有缓存，没有重跑全套单元测试或新增分类器推理。

成本补测完成在线评分／预测／阈值一致性、模型冻结与来源核验，并独立重算 24 组、2,640 次计时和六条件历史效果；26 份输入／源码及 manifest 检查通过，未重跑全套单元测试。

早期 RM 的后续补测完成 48 组、5,280 次计时统计重算、变体在线评分／历史缓存核对和 23 份来源检查；本次未重训或新增质量评估。

提前退出研究阶段完成八项相关工作的原文核查及 SDN／EERO／RC-EENN 关键代码阅读，复算本项目卷积／线性层共 555,422,720 MACs。CalexNet 文中作者仓库访问返回 404；研究阶段未运行作者训练或硬件加速实验。随后第七轮的实测时延见结果报告，结构成本不能替代实测。

仍保留的边界：CIFAR-10-C 整包 MD5 未验证；课程包的 CPU Demo 类别／决定一致，但严格概率逐位一致性未通过；跨系统协议迁移未全面验证。精确像素排重不保证不存在近重复。原报告中的限制继续适用。

本轮数据审计补充：旧原图近重复与正式RM训练重叠已实际发现，不能停留在泛化提醒。当前CINIC按既定规则排重通过，并不证明所有语义近重复都消失，也不替代完整训练seed重复。[证据、敏感性复算和下一步](experiments/shared/data-leakage-audit-20261121.md)
