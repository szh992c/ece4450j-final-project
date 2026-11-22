# 第十四轮执行与恢复

本轮已于2026-11-22 13:39完成十五成员训练、五组拟合封存、75组×条件评分、两域统计、100块成本和六阶段独立审计；接续`status.json`为`complete`。[结果](README.md)、[实际交付凭证](delivery/README.md)及[支持材料归档](archives-support.md)记录最终状态。以下命令保留执行和技术恢复顺序，已完成的输出不会重训、重评或覆盖。

原入口按固定次序执行：十五个主干完成 → 来源／训练独立核验 → 不计入结果的 Fit／开发真实输入冒烟 → 五组拟合和阈值封存／审计 → 十五个条件统一评分／审计 → 五 seed 与图片组统计／审计 → 完整成本／审计 → 中文报告 → 归档登记 → 交付核验。

在项目根目录、`ece4450j` 环境运行：

```powershell
python -X utf8 -u -m scripts.continue_pipeline_round14 --sources outputs/experiments/round14/runs/sources-20261121 --training outputs/experiments/round14/runs/pipelines-20261121 --output outputs/experiments/round14/runs/continuation-20261121
```

接续入口核对原训练命令和输出路径，已有调度器／训练成员运行时等待其完成。同一接续目录的进程锁阻止重复启动。训练查询失败会停止接续，不把查询失败解释成无进程。已有模型或评分结果按原摘要核验，技术故障保留每次命令、PID、退出码、日志与 SHA-256 后停止；排查后只按同 seed、同设置恢复。

`status.json` 的 `training-recovery` 表示接续程序正在等待同设置的恢复训练调度器结束，该状态不会逐 epoch 更新。训练进度应同时查看 `pipelines-20261121/commands/` 中最近修改的成员日志及各成员的 `summary.json`；恢复成员使用新的 `attempt` 日志，旧日志保留。进程查询、最新日志和完成摘要应交叉核对，避免将旧日志或接续状态不变误判为训练停滞。

原正式训练命令：

```powershell
python -X utf8 -u -m scripts.train_pipeline_round14 --sources outputs/experiments/round14/runs/sources-20261121 --output outputs/experiments/round14/runs/pipelines-20261121
```

运行中不要改写训练绑定的 `train_pipeline_member_round14.py`、`train_ensemble_member.py`、`deep_ensemble.py`、`models.py`、`round14_data.py`、`experiment_utils.py` 和 `plan.md`。正式接续启动后，其配置还绑定全部当前实验实现与测试的摘要；源码修订必须先调查受影响阶段并保留原版本。

C25 的 R0／R1 线性分数采用固定逐行求和，使同一特征在整集、batch 128 或单图计算时保持相同数值，严格大于调用阈值的规则可重放。独立审计重新计算特征和线性分数；接受集合与排序使用已核验的实际 float64 分数，避免机器精度差异改动阈值相等或同分的决定。

训练保留原 GPU 增强与 cuDNN TF32 设置。正式拟合、评分、成本和权重重放统一使用 float32 张量、关闭卷积及矩阵乘法 TF32、无 autocast、cuDNN deterministic 开启且 benchmark 关闭。真实输入预检发现卷积 TF32 在不同批次大小下产生约10⁻⁴的logit偏差；关闭后最大差值约6×10⁻⁶。诊断与首次冒烟失败保留，本设置在正式评分前固定，所有方法使用相同计算口径。

| 产物 | 位置 |
| --- | --- |
| 来源／完整连通组／分组 manifest | `outputs/experiments/round14/runs/sources-20261121/` |
| 十五个主干、配置、权重与训练轨迹 | `outputs/experiments/round14/runs/pipelines-20261121/` |
| 接续状态与全部阶段命令 | `outputs/experiments/round14/runs/continuation-20261121/` |
| 五组 Scaler／LR／阈值与评分前封存 | `outputs/experiments/round14/runs/fitting-20261121/` |
| CIFAR／十二个 C 条件／CINIC／STL 评分 | `outputs/experiments/round14/runs/evaluation-20261121/` |
| 原始成本请求／决定／抽样 | `outputs/experiments/round14/runs/cost-20261121/` |
| 10,000 次 seed＋类别内整组统计 | `outputs/experiments/round14/analysis/final-20261121/` |
| 六阶段正式独立审计 | `outputs/experiments/round14/audits/formal-20261121/` |
| 非正式试跑、失败及被替代版本 | `outputs/experiments/round14/history/` |

表中正式目录全部存在并经完成manifest核验。全部五组、A/B复验、baseline及未达标结论保留；正式归档和后续支持归档已在报告复核、写入程序退出后完成。移动前验证工作区内绝对路径，采用PowerShell原生命令，移动后逐文件核对数量、大小和SHA-256。正式[恢复映射](recovery-map.json)与[支持材料映射](recovery-map-support.json)分别保留。

来源和评分审计通过后，可从已保存的五组原始曲线导出风险与覆盖率图及小型摘要表：

```powershell
python -X utf8 -u -m scripts.plot_round14_evidence --evaluation outputs/experiments/round14/runs/evaluation-20261121 --audit outputs/experiments/round14/audits/formal-20261121/evaluation --output docs/experiments/round14/curves
```

导出要求五组评分摘要与独立评分审计一致，逐份核对完整曲线的原始 manifest。图中呈现各接受数量下的五组平均风险，摘要表另存样本标准差；均值与标准差不替代主比较的 t 区间和层次 bootstrap 区间。该入口不运行新推理或 bootstrap，输出目录已存在时停止以保护原字节。

完整接续及交付审计结束后，先完成原始数值复核，再导出实际测试、依赖检查、冻结源码摘要与归档凭证的小型公开副本：

```powershell
python -X utf8 -u -m scripts.finalize_pipeline_round14 --sources outputs/experiments/round14/runs/sources-20261121 --training outputs/experiments/round14/runs/pipelines-20261121 --fitting outputs/experiments/round14/runs/fitting-20261121 --evaluation outputs/experiments/round14/runs/evaluation-20261121 --analysis outputs/experiments/round14/analysis/final-20261121 --benchmark outputs/experiments/round14/runs/cost-20261121 --audits outputs/experiments/round14/audits/formal-20261121 --continuation outputs/experiments/round14/runs/continuation-20261121 --register-only
python -X utf8 -u -m scripts.publish_round14_evidence --continuation outputs/experiments/round14/runs/continuation-20261121
```

公开交付入口要求接续实际完成、交付审计通过且源码摘要未变。它逐字节核对小型副本，并从十份原始曲线独立复算公开曲线表的接受数量、五组均值和样本标准差；原报告、权重、完整预测及抽样保持原字节。新入口的合成验证不能替代正式产物核验。

公开交付副本生成、原接续进程退出后，早期诊断和重定向运行日志已通过以下入口归入 history，然后刷新登记。归档入口检查原进程已退出，调用经过工作区边界检查的 PowerShell 原生移动，复核逐文件摘要，并写入独立的补充恢复映射和小型移动凭证；首次完成的正式归档映射与审计摘要保留。

```powershell
python -X utf8 -u -m scripts.archive_round14_support --continuation outputs/experiments/round14/runs/continuation-20261121 --output outputs/experiments/round14/audits/support-archive-20261121
python -X utf8 -u -m scripts.finalize_pipeline_round14 --sources outputs/experiments/round14/runs/sources-20261121 --training outputs/experiments/round14/runs/pipelines-20261121 --fitting outputs/experiments/round14/runs/fitting-20261121 --evaluation outputs/experiments/round14/runs/evaluation-20261121 --analysis outputs/experiments/round14/analysis/final-20261121 --benchmark outputs/experiments/round14/runs/cost-20261121 --audits outputs/experiments/round14/audits/formal-20261121 --continuation outputs/experiments/round14/runs/continuation-20261121 --register-only
```

成本独立审计与自动接续的最终交付均完成后，再生成原始异常记录和共同整块敏感性说明。此补充页链接公开交付副本，应在自动交付结束后生成，避免把尚未导出的副本链接纳入正式交付检查。

```powershell
python -X utf8 -u -m scripts.inspect_round14_cost_evidence --benchmark outputs/experiments/round14/runs/cost-20261121 --audit outputs/experiments/round14/audits/formal-20261121/cost --output docs/experiments/round14/cost-observations
```

该入口保留所有正式计时与区间；事后只从某域全部五组、方法和两视图共同移除含超过60秒请求的块编号，复算点均值与比例，不重测或重抽区间。本轮首组CINIC完整R1-A一条22,303.5384772秒单图请求，与Windows事件507确认的睡眠22,303.757367秒仅差约0.22秒；旧查询无结果的凭证与后续睡眠事件证据分别保留。公开交付还保存从原始logits／标签独立复算的整数错误数、A/B主比较与质量保持区间，以及同seed恢复、训练长epoch和成本异常的原始摘要。

STL第三组完整R1-A另有46.3686986秒请求，原因未知，低于上述60秒描述界限。成本独立审计与自动交付完成后，用以下补充入口列出所有超过1秒的请求，并按同域五组、所有方法和两视图共同移除对应块编号，仅复算描述性点数。此前60秒说明、原始全量及其正式区间完整保留，不用事后点数改写通过判定。

```powershell
python -X utf8 -u -m scripts.inspect_round14_slow_requests --benchmark outputs/experiments/round14/runs/cost-20261121 --audit outputs/experiments/round14/audits/formal-20261121/cost --output docs/experiments/round14/cost-events
```

首组长请求还使原成本独立审计的两种float64求和超过固定绝对容差；[精度复核](cost-audit-precision.md)记录全部10,000次原始抽样的高精度核验和2项核心回归。完整测量结束、原审计按日志确认因该容差停止且原进程退出后，保留其失败目录，用下列独立入口复核同一正式数据；输出必须为未存在的新目录。

```powershell
python -X utf8 -u -m scripts.audit_round14_cost_precision --sources outputs/experiments/round14/runs/sources-20261121 --training outputs/experiments/round14/runs/pipelines-20261121 --fitting outputs/experiments/round14/runs/fitting-20261121 --benchmark outputs/experiments/round14/runs/cost-20261121 --output outputs/experiments/round14/audits/formal-20261121/cost
```

该审计不重做计时或改变实验门槛。通过后，再运行本页原接续命令；原程序会验证已有完整成本及通过的审计，再完成报告／归档／交付。补充精度入口和独立回归位于正式122份源码封存之外，实际运行字节另行绑定；254项正式完整测试与2项补充回归分别记录。公开精度凭证应在接续和成本观察完成、支持目录归档之前导出：

```powershell
python -X utf8 -u -m scripts.publish_round14_precision_evidence --continuation outputs/experiments/round14/runs/continuation-20261121
```

本轮曲线、交付副本、60秒观察、全部慢请求说明及精度凭证均已生成并绑定，已有目录不要再次导出。支持目录的原位置已归档，旧凭证中的来源路径通过`recovery-map-support.json`解析；不要为了重跑导出而移动回正在保留的归档。

仓库整理后的临时核验材料另由[维护恢复映射](recovery-map-maintenance.json)记录。长期复用的检查入口已移出`tmp`：

```powershell
python -X utf8 -u -m scripts.verify_round14_repository --output outputs/experiments/round14/audits/repository-check-new
# 显式暂存授权文件后，检查实际Git对象；输出使用未存在的新文件。
python -X utf8 -u -m scripts.verify_round14_publication --output outputs/experiments/round14/audits/prepublication-check-new.json
```

第一条核对正式／支持／临时归档的保留字节、完整登记、项目链接和完成态接续复现；第二条检查122份正式源码的Git对象、公开证据与恢复映射绑定、克隆后的入口可见性和排除的大产物。小型结果见[仓库整理凭证](repository/README.md)，日常维护见[维护指南](../../guides/maintenance.md)。
