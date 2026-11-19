# 第十轮结果：跨层统一评分未通过 Fit 门槛

2026-11-19。按[批准计划](plan.md)实现完整前向的跨层统一评分并完成一次固定五折 Fit 验证。**四组对照没有产生合格候选，实验在 Fit 阶段结束，未进入 Policy、Check 或 CINIC 确认阶段，未计时或更换 Demo。** 主干重训预算保留。

[正式运行](../../../outputs/experiments/round10/runs/cross-layer-round10-20261119-003000/summary.json) · [独立审计](../../../outputs/experiments/round10/audits/cross-layer-round10-audit-20261119-delivery/audit.json) · [分析数据与图](../../../outputs/experiments/round10/analysis/cross-layer-round10-analysis-20261119-delivery/analysis.json) · [验证清单与日志](../../../outputs/experiments/round10/audits/cross-layer-round10-verification-20261119/verification.json) · [实现评审](review.md)

## 同一预算的实际结果

Fit为3,000个原图，每图干净和既有轻中度受扰视图；两个视图各权重0.5。外层五折每折留出600原图，每域接受540张。M为两域risk@90等权平均，风险单位为%，差值为百分点。以下两行来自完整五折；MLP缺失折不混入主比较。

| 家族 | 输入 | 干净 risk@90 | 受扰 risk@90 | M | 相对B0的M差值 |
| --- | --- | ---: | ---: | ---: | ---: |
| B0 | 四个原RM信号，训练折重拟LR | 1.333333 | 10.296296 | 5.814815 | 0 |
| B1 | 16维跨层信号，同设置LR | 1.444444 | 10.259259 | 5.851852 | +0.037037 pp |

B1受扰风险下降0.037037pp，但干净上升0.111111pp，总M变差。五折中仅1折严格改善、2折平局、2折退化；未达到M至少下降0.20pp、至少4/5折改善、干净增加≤0.10pp的预定筛查。没有通过改阈值或换正则继续搜索。

正式RM-Clean历史训练内参照的M为5.944444%，MSP和Margin均为5.962963%，Entropy为5.944444%。正式RM在全部6,000个可靠性原图上训练过，不能把其Fit指标当作新留出泛化表现；公平输入对照是B0。

![完整五折质量和泛化差距](../../../outputs/experiments/round10/analysis/cross-layer-round10-analysis-20261119-delivery/quality-and-gaps.png)

## 过拟合控制与实际训练

两种MLP都是16→16→1、dropout0.2、AdamW权重衰减0.01。B2使用BCE；B3同初始化、同输入，加入两域归一化选择性风险及软90%覆盖惩罚。主分类器、BN和两个既有出口全冻结。Scaler、内层选轮和外层重训按原图隔离；三个seed42/142/242全部保留，不选最佳seed或集成。

| 家族 | 折0 | 折1 | 折2 | 折3 | 折4 | 筛查 |
| --- | --- | --- | --- | --- | --- | --- |
| B2 BCE | 无合格轮 | 20轮 | 8轮 | 无合格轮 | 27轮 | 缺少2折，不合格 |
| B3 选择性目标 | 无合格轮 | 无合格轮 | 无合格轮 | 无合格轮 | 无合格轮 | 无完整外层结果，不合格 |

“无合格轮”表示训练内选轮未找到满足干净风险相对内层B0增加≤0.10pp的轮次；不表示没有训练。B2各折按patience10停止在68/30/18/35/29轮，B3为99/11/50/94/53轮。全部轮次、三个seed、训练和内层留出分数保存，没有用外层标签补选。

B2只在3折完成外层重训，9个外层模型的M均值6.481481%、训练M5.907922%，平均差0.573560pp。**这是合格内层轮出现的3折描述，不能视为无偏完整五折估计，也不能据此精确概括整个家族。** B0/B1完整五折平均留出M−训练M分别为0.037037/0.074074pp，但逐折差距在−1.736111～+2.268519pp之间，不能以平均差较小推断没有过拟合。

![全部内层学习曲线](../../../outputs/experiments/round10/analysis/cross-layer-round10-analysis-20261119-delivery/inner-learning-curves.png)

训练风险与留出风险的差距、干净约束失败说明这套固定候选没有可靠转化增量信号；现有曲线不能证明所有失败都由过拟合造成。目标不匹配、错误信号不足和有限训练预算也不能排除。既有SDN没有本轮逐epoch训练，不能由新评分器曲线补造旧出口的过拟合历史。

实际15次LR拟合（五折各外层B0/B1及内层B0）；30条MLP内层训练轨迹（2家族×5折×3seed），仅B2有9个外层重训模型。保存9个被选中的内层checkpoint和9个外层MLP。Fit特征提取复用全6,000原图的既有输入及缓存，完整诊断前向两视图共12,000行，以保持旧128行容器；只保留训练内3,000原图的6,000行，不计算本轮Policy／Check指标或用于选模。末层和layer3 logits与既有缓存最大差均为0。

## 实现、核验和失败记录

新增跨层特征/有限训练、一次前向运行时、分阶段运行、CINIC来源/排重确认、配对计时、独立审计与图表入口。确认与计时代码已接通并有门槛测试；本次没有触发这些阶段，所以不称实际CINIC去重、外部统计或GPU时延验证通过。

最新代码的24项相关测试、186项完整测试及pip check通过。独立审计重新计算145,784个指标字段、五折与内层固定划分、全部保存内层分数的指标与选轮、15次LR训练专用scaler/系数/梯度、18个MLP模型重载和有限门槛；最大指标差9.992007221626409e-16。另外从原始logits/pooled和冻结RM系数重算24,000个基线分数，正式RM再与生产函数精确重载结果比较。没有新bootstrap、审计重训或审计整网图片重推。实际命令、时间、退出码、stdout/stderr和当前源码摘要见验证清单；Fit的96,000个输入值非有限数为0，未填补缺失值。

失败和修正保留：

- 首次独立审计用不同CPU线程设置重载MLP，19/1200个分数存在差异，最大4.76837158e-7；保留[失败记录](../../../outputs/experiments/round10/history/cross-layer-round10-audit-20261119-initial/failure-record.json)及[原工具输出](../../../outputs/experiments/round10/history/cross-layer-round10-audit-20261119-initial/retrieved-tool-output.log)。这两份文件是收尾时从原会话工具记录提取的证据，原失败目录没有完成manifest。恢复训练时单线程后精确重载一致，不改预测、轮数或模型。
- 评审发现CPU初始化使用torch.manual_seed会影响CUDA RNG，后续改为CPU专用generator，新增CUDA RNG保留测试；本次冻结分类器eval路径无dropout，审计预测保持一致。原执行源码保留，不将修正说成本次训练时已存在。
- 修正手动Check/计时入口的前置门槛、非有限字段审计、原始基线分数关联、下游特征/标签/模型与官方来源绑定、Policy全部seed与候选均值关联、持久运行时评分器契约和当前新运行的完整manifest。两个独立评审轴复查闭环；这些后续修正均未用于本次训练，也未重新打开后续数据。
- 本次执行prepare未单独绑定src/models.py及两个计时池；其架构/权重在原冻结依赖中有依据，数值与旧缓存一致，但不声称完整当前源码摘要从开始就全部绑定。后续新运行已补绑定，本次未计时。旧快照和后续源码差异见审计。
- 一个仅prepare的目录保留为准备试跑；旧共享finalize未把嵌套summary.json纳入manifest，当前入口已补齐，正式运行的原manifest不改写。已执行阶段summary另外由独立审计重算核验，最终验证清单补记录顶层及Fit阶段摘要，并核对二者的阶段内容一致。

## 完成边界与复现

本轮完成回答是：**在当前冻结主干、固定低维输入、四组有界对照和已用开发数据上，没有得到达到门槛的跨层统一评分方案。** 完成不要求出现正结果。没有新增独立确认或速度证据，正式RM-Clean/Demo/课程成品继续使用原版本。

新协议运行需新目录；本次已经结束，不以新运行追求过线。独立复算可使用：

```powershell
& 'D:\Users\ld\anaconda3\envs\ece4450j\python.exe' -X utf8 -m scripts.audit_cross_layer_round10 --run outputs/cross-layer-round10-20261119-003000 --output outputs/YOUR_NEW_ROUND10_AUDIT
& 'D:\Users\ld\anaconda3\envs\ece4450j\python.exe' -X utf8 -m scripts.analyze_cross_layer_round10 --run outputs/cross-layer-round10-20261119-003000 --audit outputs/YOUR_NEW_ROUND10_AUDIT --output outputs/YOUR_NEW_ROUND10_ANALYSIS
```

源码和输入历史快照保留；当前源码后续防护修正由审计显式区分。所有数据此前均已使用，本轮分组留出只约束本轮拟合，不能恢复历史独立性。
