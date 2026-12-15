# 脚本导航

## Round 27 主线改进入口（Clean-APR + SIRC-Norm）

| 任务 | 入口 |
| --- | --- |
| Phase 0 · 零训练 SIRC 双评分评估 | [eval_sirc_round27.py](eval_sirc_round27.py) |
| Phase 1 · 2 种子 `sure_apr` / `sure_apr_fast` 流程 | [run_phase1_round27.py](run_phase1_round27.py) |
| Phase 2 · 5 种子补训、评估、GPU 计时与审计串行入口 | [run_phase2_round27.py](run_phase2_round27.py) |
| 单种子训练 / 5 种子评估 / 盲测单次评估 / GPU 计时 / 独立审计 / 出图 | [train_round27.py](train_round27.py) · [eval_round27.py](eval_round27.py) · [eval_blind_round27.py](eval_blind_round27.py) · [benchmark_round27.py](benchmark_round27.py) · [audit_round27.py](audit_round27.py) · [audit_blind_round27.py](audit_blind_round27.py) · [plot_round27.py](plot_round27.py) |
| Round 28 · 零重训正交后处理与温度缩放评估 / 独立审计 | [eval_round28.py](eval_round28.py) · [audit_round28.py](audit_round28.py) |
| Round 27 · 六格 APR 消融／alpha 分布消融／冻结模型机制诊断 | [run_apr_ablation.py](rounds/round27/run_apr_ablation.py) · [run_alpha_distribution_ablation.py](rounds/round27/run_alpha_distribution_ablation.py) · [analyze_apr_mechanism_round27.py](analyze_apr_mechanism_round27.py) |
| 课程交付件配图、英文 PPTX 构建与原生导出核验 | [build_round27_course_assets.py](build_round27_course_assets.py) · [当前英文构建](build_round27_english_presentation.mjs) · [原生保存](save_presentation_native.py) · [render_presentation_native.py](render_presentation_native.py) |

对应结果见 [Round 27 索引](../docs/experiments/round27/README.md)。

课程提交成品摘要和 Round 27 保存指标的标准库核验入口为 `python -B -m scripts.verify_course_submission`。该检查支持独立目录中的轻量材料复核。

英文报告、附件和演示的重建命令见[课程复现清单](../docs/course/reproduction-checklist.md#4-build-the-english-submission-pdfs-and-slides)。演示构建的 `--output` 接受新路径，可先在 `outputs/` 中生成和渲染，再更新课程目录中的成品。

## 历史轮次与兼容性工具（Round 01–26 归档索引）

按轮次查看代码与兼容命令：[Round 01–25 导航](rounds/README.md)。原命令和源码路径继续有效。
命令从项目根目录用 `python -m scripts.<模块>` 执行。按任务选择下表入口，模型和产物的实际配置见对应实验文档。[运行指南](../docs/guides/running.md) · [源码职责](../src/README.md)

## 仓库管理

| 任务 | 入口 |
| --- | --- |
| 查看全部实验及本地产物状态 | `python -m scripts.repository list` |
| 在 GitHub 克隆中核对登记路径和报告 | `python -m scripts.repository check --metadata-only` |
| 核对登记路径 | `python -m scripts.repository check` |
| 逐项核对某轮 manifest 与文件摘要 | `python -m scripts.repository check --experiment round16 --verify-artifacts` |
| 追加完成阶段登记 | [repository.py](repository.py) 的 `register` 子命令，见[维护指南](../docs/guides/maintenance.md) |
| 历史路径、归档及完成态兼容检查 | [verify_round14_repository.py](verify_round14_repository.py)、[verify_experiment_compatibility.py](verify_experiment_compatibility.py) |

## B3 指标展示

近期复现入口集中在各实验目录。 [B3 固定答案和成员数扩展](../docs/experiments/b3-ensemble/README.md) · [Round 21 早退](../docs/experiments/round21/README.md) · [Round 22 排序](../docs/experiments/round22/README.md) · [Round 23 扰动](../docs/experiments/round23/README.md) · [Round 24 外部评分](../docs/experiments/round24/README.md) · [Round 25 Looped CNN](../docs/experiments/round25/README.md)

Round 24 固定答案评分的 GPU 成本入口是 `scripts/benchmark_round24_fixed_scores.py`；它绑定 Round 23 封存预测，执行类别一致核验、双模型计时和 2,000 次原图配对 bootstrap。

[run_loop_cnn_round25.py](run_loop_cnn_round25.py)以 `preflight/train/fit-head/evaluate/benchmark/report` 阶段运行三结构小型 CNN、冻结特征 LR、历史 CIFAR-10-C 诊断、共享 bootstrap 和 CPU 计时；中断后同命令恢复，完成产物不可覆盖。[Round 25 结果](../docs/experiments/round25/results.md)

[run_sure_head_round18.py](run_sure_head_round18.py)在两份冻结 SURE 权重上拟合和比较轻量错误预测头。复用 CIFAR-10 近重复分组，评价同一 2,000 张原图的干净与 12 种受扰条件，拟合全部在 CPU 上完成。[第十八轮结果与复现](../docs/experiments/round18/README.md)

[report_b3_metrics.py](report_b3_metrics.py)从第十六、十七轮已封存 logits 复算 Accuracy、ECE15、error-detection AUROC、完整风险—覆盖率曲线及 MSP ≥ 0.99 的高置信错误数。包含八组消融和五种子历史 CIFAR-10-C 强度 1、3、5 的准确率。[第十七轮 B3 结果](../docs/experiments/round17/b3/README.md) · [第十六轮 B3 结果](../docs/experiments/round16/b3/README.md)

```powershell
python -X utf8 -B -m scripts.report_b3_metrics --output outputs/experiments/round17/analysis/b3-metrics-20261129-final --publish
```

已完成同名导出核验 manifest 及输入摘要后复用，紧凑副本及链接重绑定报告发布于对应 `docs/experiments/<ID>/b3/`。完整曲线数组保存于本地导出目录。

## 第十七轮 SURE 配对受扰

固定八组两种子预实验和按门槛进入完整训练，见[计划与执行说明](../docs/experiments/round17/README.md)。

| 任务 | 入口 |
| --- | --- |
| 冒烟、计时校准和预实验矩阵 | [run_sure_round17.py](run_sure_round17.py) |
| 门槛后的完整训练、统计、成本和报告 | [finish_sure_round17.py](finish_sure_round17.py) |
| 单模型训练与恢复 | [train_sure_round17.py](train_sure_round17.py) |
| 自有答案和配对风险 | [evaluate_sure_round17.py](evaluate_sure_round17.py) |
| 训练、恢复和 logits 独立审计 | [audit_sure_round17.py](audit_sure_round17.py) |
| 重载实际权重并核验 BN、RNG 与输入重放 | [verify_sure_round17.py](verify_sure_round17.py) |
| 固定两种子整组 bootstrap | [analyze_sure_round17.py](analyze_sure_round17.py) |
| 单图和 batch 128 成本 | [benchmark_sure_round17.py](benchmark_sure_round17.py) |
| 按实际批大小逐请求重放与计时池风险核验 | [audit_sure_round17_cost.py](audit_sure_round17_cost.py) |
| 紧凑证据、消融表和图 | [report_sure_round17.py](report_sure_round17.py) |
| 小型结果与绑定凭证复制到实验文档 | [publish_sure_round17.py](publish_sure_round17.py) |

## 第十六轮 SURE

两种子筛选及通过门槛后的五种子历史比较已完成。[实验与执行说明](../docs/experiments/round16/README.md)

| 任务 | 入口 |
| --- | --- |
| 固定筛选与扩展流程 | [run_sure_round16.py](run_sure_round16.py) |
| 单种子训练与同配置恢复 | [train_sure_round16.py](train_sure_round16.py) |
| 按各方法最终答案评价 | [evaluate_sure_round16.py](evaluate_sure_round16.py) |
| 训练、答案与接受集合独立复算 | [audit_sure_round16.py](audit_sure_round16.py) |
| 五种子差值与配对近重复组 bootstrap | [analyze_sure_round16.py](analyze_sure_round16.py) |
| 单图与批量推理成本 | [benchmark_sure_round16.py](benchmark_sure_round16.py) |
| 从完成结果导出并核验紧凑证据表 | [report_sure_round16.py](report_sure_round16.py) |

## 第十五轮辅助差异化与按需纠错

第十五轮训练、五组评价、统计与成本审计已完成，[指标比较](../docs/experiments/round15/comparison.md)建议保留现行方案。[独立阶段入口](run_pipeline_round15.py)保存完整协议流程；同一已完成suffix不重开实验，复查使用[交付核验](verify_round15_delivery.py)及[执行说明](../docs/experiments/round15/execution.md)。

| 第十五轮任务 | 入口 |
| --- | --- |
| 教师／加权／轻量辅助训练与交叉预测 | [串行调度](train_pipeline_round15.py)、[单成员](train_member_round15.py) |
| 真实输入与恢复最小冒烟 | [smoke_pipeline_round15.py](smoke_pipeline_round15.py) |
| 答案专属识错 LR、原型及校准 | [fit_pipeline_round15.py](fit_pipeline_round15.py) |
| 全组合评分、固定筛选和 STL train 来源核验 | [评分](evaluate_pipeline_round15.py)、[筛选](select_pipeline_round15.py)、[来源](prepare_sources_round15.py) |
| 五组统计与真实按需计时 | [统计](analyze_pipeline_round15.py)、[成本](benchmark_pipeline_round15.py) |
| 原始预测独立复算与权重重放 | [质量审计](audit_pipeline_round15.py)、[成本审计](audit_cost_round15.py) |
| 报告、小型证据与追加登记 | [report_pipeline_round15.py](report_pipeline_round15.py) |
| 全部正式进程退出后的指标、来源及完整归档核验 | [verify_round15_delivery.py](verify_round15_delivery.py) |
| 已审计结果的易懂比较、均值表与图 | [describe_auxiliary_comparison.py](describe_auxiliary_comparison.py) |
| 实际暂存源码、公开副本及克隆后链接核验 | [verify_auxiliary_publication.py](verify_auxiliary_publication.py) |

## 历史实验与材料工具

第十四轮完成态只读兼容核验使用[verify_completed_round14.py](verify_completed_round14.py)，按原始源码清单复查封存结果。后续轮新增模块后，原封存接续的动态发现列表与当时清单可能不同；使用此入口保留原摘要。

后续维护新增[clean_reproducible_caches.ps1](clean_reproducible_caches.ps1)：默认只盘点当前源码和本地工具环境的`__pycache__`，`-Apply`才删除；必须核对源码副本、Git跟踪状态、路径及SHA-256，历史实验和归档排除。调用与实际凭证见[本次整理](../docs/experiments/shared/history/maintenance-20261122-followup/README.md)。

<!-- round14-current -->
第十四轮完整实验已完成：[接续入口](continue_pipeline_round14.py)核对已有完成manifest；训练、拟合、评分、统计、成本与六阶段独立审计均保留。[固定计划与结果](../docs/experiments/round14/README.md)。
<!-- /round14-current -->

命令从项目根目录运行。模型、数据与每轮采用的路径见[实验索引](../docs/experiments/README.md)，完整说明见[运行指南](../docs/guides/running.md)。

最新双语课件：[analyze_presentation_errors.py](analyze_presentation_errors.py)从本轮保存 logits／标签独立重建接受变化并提取真实 RGB32 病例，[prepare_presentation_narrative.py](prepare_presentation_narrative.py)只填手工 SVG 中的命名图表／表格及设定隐藏页，[render_presentation_native.py](render_presentation_native.py)后台只读 PowerPoint 渲染与 PDF 导出，[verify_presentation_narrative.py](verify_presentation_narrative.py)核对16页原生对象、工作簿、五 seed 统计、病例像素、PDF、课程副本和旧版归档。需要完整本地实验／制作工程；输出用新路径，不运行模型实验。成品与环境见[双语 presentation](../docs/presentations/current-method-20261120/README.md)及[核验入口](../docs/presentations/current-method-20261120/verification.md)。原[update_presentation_results.py](update_presentation_results.py)与[verify_presentation_results.py](verify_presentation_results.py)仍用于上一版历史工程。

仓库维护：[归档／登记／链接及完成态复现核验](verify_round14_repository.py)、[实际Git对象和公开证据检查](verify_round14_publication.py)、[PowerShell临时材料逐文件归档](archive_repository_materials.ps1)。常用工具已经放入`scripts/`，早期`tmp`诊断字节归history；[维护指南](../docs/guides/maintenance.md)说明恢复和发布步骤。

| 第十四轮任务 | 入口 |
| --- | --- |
| 来源分组、十五成员训练 | [来源准备](prepare_pipeline_round14.py)、[训练调度](train_pipeline_round14.py)、[单成员](train_pipeline_member_round14.py) |
| 拟合封存、统一评分与接续 | [pipeline](run_pipeline_round14.py)、[接续](continue_pipeline_round14.py) |
| 来源／训练／拟合／评分独立审计 | [来源与评分](audit_pipeline_round14.py)、[训练](audit_pipeline_training_round14.py) |
| 统计、成本与完整报告 | [统计](analyze_pipeline_round14.py)、[成本](benchmark_pipeline_round14.py)、[原成本审计](audit_pipeline_cost_round14.py)、[报告](report_pipeline_round14.py)、[交付核验](verify_pipeline_round14.py) |
| 求和精度恢复、异常解释 | [补充高精度审计](audit_round14_cost_precision.py)、[60秒观察](inspect_round14_cost_evidence.py)、[全部慢请求](inspect_round14_slow_requests.py) |
| 小型图表／证据导出 | [风险曲线](plot_round14_evidence.py)、[交付凭证](publish_round14_evidence.py)、[精度凭证](publish_round14_precision_evidence.py) |
| 正式归档及支持材料收尾 | [归档／登记](finalize_pipeline_round14.py)、[支持归档](archive_round14_support.py) |

以上正式输出和公开副本已经生成，不能使用同名完成目录重新测量或覆盖。完整命令与原失败恢复顺序见[执行说明](../docs/experiments/round14/execution.md)。

GitHub发布：[prepare_github_publication.py](prepare_github_publication.py)从已审计产物逐字节复制小型指标／审计和图表，另存只重绑定链接的展示报告；拒绝覆盖已有发布副本，不重训或重评候选。[公开阅读入口](../docs/experiments/publication/README.md)

数据泄露：[audit_data_leakage.py](audit_data_leakage.py)只读核验原始像素／pHash近邻、冻结训练范围、Scaler／LR及当前CINIC清单；`--verify-cinic`额外重读官方CINIC图片与旧排除来源。输出必须是shared/audits下的新目录，不能用精确排重通过声称不存在近重复。[本轮审计与复现](../docs/experiments/shared/data-leakage-audit-20261121.md)

第十三轮：[冻结运行CLI](run_conditional_auxiliary_round13.py)按prepare→develop→confirm→benchmark→finish推进；[独立审计](audit_conditional_auxiliary_round13.py)重新计算来源／路由／质量及成本，不在原评分上调参。[三池计时与不计时决定重放](benchmark_conditional_auxiliary_round13.py)、[图表分析](analyze_conditional_auxiliary_round13.py)、[数据表与报告](report_conditional_auxiliary_round13.py)、[交付核验](verify_conditional_auxiliary_round13.py)保留各阶段独立凭证。新运行必须是round13/runs直接子目录，已封存阶段拒绝覆盖；[固定计划与结果入口](../docs/experiments/round13/README.md)。

第十二轮：[冻结候选运行CLI](run_independent_confirmation_round12.py)按prepare→select→confirm→benchmark→finish推进，来源与质量分别经[独立审计](audit_independent_confirmation_round12.py)后进入下一阶段；计时完成还须成本审计才能finish声称已测成本。[源码工程修订登记](record_confirmation_sources_round12.py)保留原摘要及递归依赖；[案例图表](analyze_independent_confirmation_round12.py)、[结果报告](report_independent_confirmation_round12.py)及[最终交付核验](verify_independent_confirmation_round12.py)另用新目录。没有Fit／Policy／Check重跑或LR拟合。[结果与复现](../docs/experiments/round12/results.md)

第十一轮固定CLI：[run_independent_model_round11.py](run_independent_model_round11.py)按prepare→fit→policy→check→confirm→benchmark推进，完成／失败阶段拒绝覆盖；[独立审计](audit_independent_model_round11.py)、[来源失败核验](audit_cinic_source_failure.py)和[案例图表](analyze_independent_model_round11.py)使用独立新目录。此次CINIC输入失败后没有重开确认。

目录工具：[清单及核验](organize_experiments.py)、[PowerShell实体迁移](migrate_experiments.ps1)、[兼容回放](verify_experiment_compatibility.py)、[当前执行源码登记](record_execution_sources.py)。旧摘要与当前兼容修订分开记录。

| 任务 | 运行入口 | 核查／配套入口 |
| --- | --- | --- |
| CIFAR-10-C 获取 | [download_cifar10c.py](download_cifar10c.py) | 支持指定切片或完整归档 |
| 原基线审计 | [audit_validation_baselines.py](audit_validation_baselines.py) | 使用修正后的完整缓存 |
| 前期瓶颈诊断 | [diagnose_reliability.py](diagnose_reliability.py) | 原 RM／增强 RM 的缓存分析 |
| 第一轮 | [run_geometry_round1.py](run_geometry_round1.py) | [audit_geometry_round1.py](audit_geometry_round1.py) |
| 第二轮 | [run_reliability_round2.py](run_reliability_round2.py) | [audit_reliability_round2.py](audit_reliability_round2.py) |
| 第三轮 | [run_reliability_round3.py](run_reliability_round3.py) | [audit_reliability_round3.py](audit_reliability_round3.py) |
| 第四轮 | [run_reliability_round4.py](run_reliability_round4.py) | [辅助训练](train_auxiliary_round4.py)、[审计](audit_reliability_round4.py)、[图表](analyze_reliability_round4.py) |
| 第五轮 | [run_confidence_heads.py](run_confidence_heads.py) | [审计](audit_confidence_heads.py)、[图表](analyze_confidence_heads.py) |
| 第六轮 ConfidNet | [原实现核验](verify_confidnet_original.py)、[训练](train_confidnet.py)、[比较](evaluate_confidnet.py) | [审计](audit_confidnet.py)、[图表](analyze_confidnet.py) |
| RM 改进空间诊断 | [diagnose_rm_improvements.py](diagnose_rm_improvements.py) | 固定数据描述、两种特征探针、训练内五折 CV 和开发集互补性分析 |
| 可靠性方法推理成本 | [benchmark_reliability_cost.py](benchmark_reliability_cost.py) | [audit_reliability_cost.py](audit_reliability_cost.py)；已有模型完整路径、固定阈值、三轮计时，无重训 |
| 早期 RM 成本补测 | [benchmark_rm_variants_cost.py](benchmark_rm_variants_cost.py) | 同入口 `--audit-run`；八方法同轮计时与统计回放，原始成本脚本保持不变 |
| CIFAR-10.2 下载回退 | [fetch_cifar102.py](fetch_cifar102.py) | 仅在 finish 冻结后获取固定 Git blob |
| 课程材料生成 | [数据](build_course_data.py)、[PDF](build_course_pdfs.py)、[PPTX](build_course_presentation.mjs) | [材料审计](audit_course_materials.py) |
| 课程打包／解压回放 | [build_submission.py](build_submission.py)、[replay_submission.py](replay_submission.py) | [路径迁移](relocate_protocol.py) |
| 当前源码交付包 | [build_source_submission.py](build_source_submission.py) | 根目录 [REPRODUCE.md](../REPRODUCE.md) |

第三轮先 `development` 再 `external`；第四轮先 `nonlinear`，按已保存门控决定是否运行辅助训练，再 `finish`，最后 `external`。第四轮审计只接收完成的 finish／external 目录。

第五轮先 `development` 再 `followup`。followup 使用此前已评估的数据，不是新的独立测试；训练种子和 epoch 在 development 内固定，完整命令见[第五轮报告](../docs/experiments/round05/results.md)。

第七轮：run_early_exit_round7.py 分阶段执行；audit_early_exit_round7.py 独立审计；evaluate_early_exit_round7_history.py 只做冻结后的历史比较；analyze_early_exit_round7.py 生成报告与图表。详见[运行命令](../docs/experiments/round07/round7-method-adaptation.md)。

第八轮：[run_early_exit_round8.py](run_early_exit_round8.py)按`prepare → profile → develop → measure`执行（后续阶段传`--source`）；正式计时自动启用两个新进程各五块并按门槛停止。[diagnose_early_exit_round8.py](diagnose_early_exit_round8.py)保存固定路由质量及校准，[audit_early_exit_round8.py](audit_early_exit_round8.py)独立回放，[analyze_early_exit_round8.py](analyze_early_exit_round8.py)在审计完成后生成报告与图表。各入口均以`python -m scripts.模块名`执行；见[结果与范围](../docs/experiments/round08/results.md)。

第八轮补充：[confirm_early_exit_metrics.py](confirm_early_exit_metrics.py)复评冻结产物及 RM-Clean，`--full-replay` 回放全部原始 bootstrap；[audit_early_exit_metrics.py](audit_early_exit_metrics.py)用独立公式核验并补充配对区间。两者均要求新输出目录；见[完整指标与机制](../docs/experiments/round08/round8-metric-confirmation.md)。

第九轮：[run_early_error_round9.py](run_early_error_round9.py)执行固定Fit五折与Policy有限表，实际在Policy未通过时停止；[audit_early_error_round9.py](audit_early_error_round9.py)独立重算来源、标签、LR与策略；[analyze_early_error_round9.py](analyze_early_error_round9.py)从冻结产物生成完整基线、逐图模拟决定与图表。入口使用`python -m scripts.模块名`，审计／分析必须指定新`--output`目录；见[结果与复现](../docs/experiments/round09/results.md)。

B3课程扩展：[train_ensemble_member.py](train_ensemble_member.py)独立训练seed43／44；[evaluate_b3_ensemble.py](evaluate_b3_ensemble.py)固定历史对照；[audit_b3_ensemble.py](audit_b3_ensemble.py)复算并绑定来源；[report_b3_ensemble.py](report_b3_ensemble.py)生成报告／图；[build_b3_analysis.py](build_b3_analysis.py)生成训练EDA与描述案例；[build_b3_presentation.mjs](build_b3_presentation.mjs)生成8＋2课件；[build_b3_submission.py](build_b3_submission.py)新包与逐文件核验；[replay_b3_ensemble.py](replay_b3_ensemble.py)无数据／GPU缓存回放。完整图片评估／重推审计仍限原工作区路径，缓存回放可在解包根运行。[当前交付](../docs/course/README.md)

第十轮：[run_cross_layer_round10.py](run_cross_layer_round10.py)以`run/prepare/fit/policy/check/confirm`执行固定有限流程；[audit_cross_layer_round10.py](audit_cross_layer_round10.py)独立重算特征、划分、模型和门槛；[analyze_cross_layer_round10.py](analyze_cross_layer_round10.py)生成核验图表；[confirm_cross_layer_round10.py](confirm_cross_layer_round10.py)与[benchmark_cross_layer_round10.py](benchmark_cross_layer_round10.py)只在质量过线后运行。各入口用`python -m scripts.模块`；本次停于Fit，后两阶段没有实测结果。[报告与复现](../docs/experiments/round10/results.md)。
