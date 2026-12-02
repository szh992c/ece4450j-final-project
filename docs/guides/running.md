# 运行与复现指南

## 最新实验与仓库核验

第十六轮 SURE 五种子历史比较已完成。复查保存产物和登记使用下面的命令。

```powershell
conda activate ece4450j
python -m scripts.repository list
python -m scripts.repository check --experiment round16 --verify-artifacts
```

逐图指标、区间及计时表的独立复算入口使用新输出目录。

```powershell
python -m scripts.report_sure_round16 --run outputs/experiments/round16/runs/comparison-20261126 --output outputs/experiments/round16/audits/evidence-check-new
```

训练恢复、固定筛选、实际配方和逐阶段入口见[第十六轮](../experiments/round16/README.md)及[脚本导航](../../scripts/README.md)。

## 既有实验复现

第十五轮 `20261124` 已完成全部正式阶段并退出，结论见[指标比较](../experiments/round15/comparison.md)。本地复查使用 `python -X utf8 -u -m scripts.verify_round15_delivery --suffix 20261124 --output outputs/experiments/round15/analysis/archive-20261124 --test-evidence outputs/experiments/round15/audits/complete-verification-with-delivery-entry-20261124.json`，核对原始接受整数、源码、登记与两遍全文件SHA-256；不重复启动训练或计时。完整阶段命令、同设置恢复和已完成状态的边界见[执行说明](../experiments/round15/execution.md)与[实现边界](../experiments/round15/implementation.md)。

第十四轮原完成态使用 `python -X utf8 -u -m scripts.verify_completed_round14` 只读复查。当新增实验文件使原动态源码清单变化时，不修改旧封存清单或重开实验。

第十四轮采用显式 seed／group／main、aux-A、aux-B 角色与整组隔离 manifest，十五个成员各 200 epoch，完整实验及六阶段独立审计已完成。[结果](../experiments/round14/results.md)、[执行与恢复](../experiments/round14/execution.md)与[补充成本精度证据](../experiments/round14/cost-precision/README.md)记录正式源码及同数据审计恢复；254 项正式完整测试与 2 项补充核心回归分别保存。

第十二轮冻结候选确认已完成，见[指标／成本与复核](../experiments/round12/results.md)。原运行目录不可覆盖；新审计使用`python -m scripts.audit_independent_confirmation_round12 selection|quality|cost --run outputs/experiments/round12/runs/independent-confirmation-20261119 --output outputs/experiments/round12/audits/YOUR_NEW_AUDIT`，只复算保存产物，不重新训练或计时，已封存运行不追加审计指针。原第十一轮失败目录保持原字节，Demo和课程提交包未自动升级。

第十一轮已结束于CINIC输入模式失败，独立质量未确认，原Demo继续使用RM-Clean；[结果](../experiments/round11/results.md)记录未执行范围。新的分阶段CLI为`python -m scripts.run_independent_model_round11 prepare|fit|policy|check|confirm|benchmark --output NEW_RUN`，默认输出进入`outputs/experiments/round11/runs/`新时间戳目录，完成／失败目录不可继续或覆盖。本轮禁止重开确认追求过线。

目录移动后的旧命令可通过兼容链接使用，当前实体见[分组索引](../experiments/README.md)。原协议保留，另存的本地重绑定协议核验全部逻辑摘要与当前明确源码修订，支持同根另存／跨根再次重绑定。

第五轮完整表示头的 `development → followup`、审计和图表命令见[第五轮报告](../experiments/round05/results.md#7-产物与复现)。其中 followup 是已见数据后续比较。

第六轮 ConfidNet 的 `verify_confidnet_original → train_confidnet → evaluate_confidnet`、独立审计与图表命令见[第六轮报告](../experiments/round06/results.md#5-验证产物与复现)。默认完成 500＋20 轮训练；`--smoke` 仅检查流程，不能作为正式比较输入。

所有命令均从项目根目录运行。

[项目首页](../../README.md) · [当前进度](../project-status.md) · [实验索引](../experiments/README.md)

本页保留原 README 的操作和复现说明。数值对应各轮历史实验；当前状态及下一步见进度总览。

## 分类器训练与试跑

在项目根目录激活环境后，运行小规模试跑：

```powershell
conda activate ece4450j
python -m src.train_classifier --smoke --download --device cuda --batch-size 64
```

`--smoke` 使用固定划分中的 256 张训练图片、128 张验证图片，运行 1 个 epoch；只用于检查流程。`--download` 在本地没有数据时下载 CIFAR-10。CPU 设备将 `--device cuda` 改为 `--device cpu`。

正式训练入口如下，默认训练参数为起始配置，应在最终测试前依据训练和 Validation 结果确定：

```powershell
python -m src.train_classifier --download --device cuda --epochs 200 --batch-size 128
```

划分为 Classifier Train 40,000、Reliability Train 6,000、Validation 4,000，固定种子默认为 `42`。索引清单保存于 `data/splits/cifar10-seed42.json`；程序检查已有清单与当前数据和种子是否一致，拒绝静默覆盖。训练与验证均从官方训练集读取，不评估官方测试集。

每次运行创建一个新的 `outputs/smoke-时间戳/` 或 `outputs/train-时间戳/` 目录，保存：

- `config.json`：种子、训练参数、数据划分路径、依赖版本与设备。
- `history.json`：逐 epoch 的训练和验证 loss、accuracy、耗时。
- `best.pt`：按验证准确率选择的最佳模型权重及对应配置。
- `summary.json`：最佳 epoch、验证指标及 checkpoint 重载验证结果。

程序结束前重建最佳模型，确认重载后的验证指标一致。`--output-dir` 可指定新目录；已有输出目录会被拒绝，避免覆盖实验。

上述历史入口的 checkpoint 用于保存最佳分类器，不提供中断训练续跑功能。第十四轮的 `train_pipeline_member_round14` 另保存模型、优化器、scheduler和完整随机状态，支持同seed、同配置恢复。固定缩放将像素映射到 `[-1, 1]`；训练使用随机裁剪和水平翻转，验证不使用随机增强。Windows 默认 `--workers 0`，可按设备情况调整。

运行基础测试：

```powershell
python -m unittest discover -s tests -v
```

本机首次真实数据试跑记录见 [试跑报告](../experiments/baseline/smoke-test.md)。数据、模型和运行输出保存在本地，已通过 `.gitignore` 排除；代码与文档纳入版本管理。

## Validation 可靠性基线

固定训练好的 checkpoint，在 4,000 张 Validation 图片上评估 MSP、Logit Margin、DOCTOR-α（T=1、无输入扰动）与 Entropy：

```powershell
python -m src.evaluate_baselines --checkpoint outputs/train-20261114-154340-749171/best.pt --device cuda
```

程序只读取原训练集的 Validation 子集，不加载最终测试集。输出包含完整 logits 缓存、逐图片分数、错误检测 AUROC、AURC、Risk-Coverage CSV／PNG／SVG；默认新建时间戳目录并拒绝覆盖。使用 `--cache <predictions.npz>` 可以不重新推理而复算结果；回放会检查完整 4,000 张数据、原图 ID、来源验证指标及数组摘要。无完整性摘要的旧缓存需通过 `--checkpoint` 重新生成，原文件保留。

首次结果与完整规则见 [Validation 基线报告](../experiments/baseline/results.md)：共享分类器准确率 95.50%，Margin 的 AUROC 为 0.930876、AURC 为 0.005704，在本次验证集的四种方法中最好。

## MVP 与瓶颈诊断

复现 MVP：

```powershell
python -m src.train_reliability --train-cache outputs/reliability-train-20261114-204959-216744/features.npz --validation-cache outputs/validation-baselines-20261114-202251-733905/predictions.npz --checkpoint outputs/train-20261114-154340-749171/best.pt --device cuda --bootstrap 10000
```

复现现有数据的瓶颈诊断：

```powershell
python -m scripts.diagnose_reliability --clean-run outputs/rm-clean-mvp-20261114-212830-479925 --augmented-run outputs/rm-augmented-20261114-230651-475966 --train-cache outputs/reliability-train-20261114-204959-216744/features.npz --bootstrap 2000 --subset-repeats 10
```

下载正式受扰条件：`python scripts/download_cifar10c.py`；如需下载完整归档并验证发布 MD5，使用 `--full-archive`。

## 正式评估、图表与 Demo

已有冻结协议保存在 `outputs/final-protocol-v1.json`。复现推理会创建新结果目录，模型／源码／阈值摘要必须与协议一致：

```powershell
python -m src.evaluate_final --protocol outputs/final-protocol-v1.json --device cuda
python -m src.analyze_final --run outputs/final-experiments-20261114-235920-226123
```

打开桌面 Demo，或只输出一张无标签图片的类别、可靠性与接受决定：

```powershell
python -m src.demo --gui --image outputs/final-analysis-20261115-002450-037160/case-2-clean-id779.png --device cuda
python -m src.demo --image outputs/final-analysis-20261115-002450-037160/case-2-clean-id779.png --device cuda
```

目前支持 32×32 图片，默认 RM-Clean，界面也可切换 RM-Augmented 和 MSP；低于各自固定阈值时显示“不确定，需要人工检查”。已验证范围为 CIFAR-10 十类及本项目的受扰条件。协议首次生成、完整结果表、图表与验证入口见 [最终实验报告](../experiments/main/results.md)。

## 课程提交与解压复现

- 课程成品随 Git 保存于 `docs/course/deliverables/`；当前提交边界和复现命令见[课程复现清单](../course/reproduction-checklist.md)。
- 旧完整复现包：本地 `outputs/_archive/course-packages/20261118-1632/reproduction-package.zip`，只代表 2026-11-18 版本；大型ZIP不随Git仓库上传。
- [课程材料索引、运行命令与待补信息](../course/README.md)。

解压完整复现包并安装项目依赖后，从解压根目录运行 `python -m scripts.replay_submission`，无需下载图片即可重算全部 13 条件、8 种方法的指标并生成核心图表。运行 Demo 前用 `python -m scripts.relocate_protocol` 生成本地路径的协议副本，再通过 `--protocol outputs/final-protocol-local.json` 传入；原协议和资产摘要保留不变。

## 原型与 kNN 第一轮探索

已完成[第一轮方案](../experiments/round01/plan.md)和[结果报告](../experiments/round01/results.md)。固定分类器、干净 RM 训练集与 k=20 后，加入原型距离差使干净／模拟增强验证 AUROC 从 0.932260／0.891771 提升至 0.937685／0.893221；配对 95% 区间高于 0。kNN 一致率高度集中在满分，融合几乎没有收益。90% 保留率下的风险差值区间仍包含 0。本轮属于开发集探索，既有冻结主实验和提交包保持原样。

运行 `python -m scripts.run_geometry_round1 --device cuda --bootstrap 2000` 复现实验；运行 `python -m scripts.audit_geometry_round1 --run outputs/geometry-round1-20261115-123353-109561` 回放现有结果。55 项测试、完整 bootstrap 回放及独立指标／邻居抽查通过。

## 连续距离与稳定性四组实验

已完成[第二轮固定方案](../experiments/round02/plan.md)和[结果报告](../experiments/round02/results.md)：仅重新拟合四个 LR，ResNet-18 保持冻结。C 组（原型 RM + 稳定性）在模拟增强验证上的 AUROC 从 A 组的 0.893221 提升至 0.902884；90% 保留率下接受错误从 407 降至 374，风险差值的 95% 区间低于 0。D 组（同时加距离）的干净 AUROC 最高，为 0.943985，但增强表现略低于 C；高置信错误的漏检仍未解决。本轮仍是开发集探索。

运行 `python -m scripts.run_reliability_round2 --device cuda --bootstrap 2000` 复现实验；运行 `python -m scripts.audit_reliability_round2 --run outputs/reliability-round2-20261115-135444-151748 --device cuda` 独立核验。60 项测试、完整 bootstrap 回放和 1,920 次精确重推理通过，原主模型与提交包保持原样。

## 增强训练、阈值迁移与独立验证

已按[第三轮固定方案](../experiments/round03/plan.md)完成[全部三步及结果报告](../experiments/round03/results.md)：C-Augmented 在既有增强验证上少接受 7 个错误，但排序增益区间包含 0，且干净排序变差。冻结模型／阈值后首次评估 CIFAR-10.1 v6 的 2,000 张新原图，增强训练未带来稳定额外收益；外部干净 AUROC 为 C-Clean 0.896651、C-Augmented 0.895921、D-Clean 0.898782。

干净 Validation 的 90% 覆盖阈值迁移后，C-Clean 在外部干净／增强域实际覆盖率降至 79.05%／62.60%，接受风险为 3.1626%／8.6262%。高置信错误仍大量漏检，暂保留 C-Clean／D-Clean 候选。66 项测试、四域各 2,000 次 bootstrap 回放、1,920 次重推理及来源／重复检查通过；正式主模型、Demo 和课程包未替换。复现时先运行 `python -m scripts.run_reliability_round3 --stage development --device cuda`，再用生成目录作为 `--development-run` 执行 `--stage external`，完整命令与审计入口见报告。

## 非线性融合与独立辅助模型

已完成[第四轮方案](../experiments/round04/plan.md)及[结果报告](../experiments/round04/results.md)：先诊断高置信漏检，再做嵌套分组 CV 的六特征 LR／浅层 HGB 比较；未通过主要风险指标的稳定改善门控后，独立训练 120 轮 CIFAR ResNet-20，并比较辅助分歧特征。模型／阈值冻结后首次评估 CIFAR-10.2 的 2,000 张新原图，未发现与已见 62,000 张图片的精确重复。

外部干净／受扰域在 90% 保留率下，C-LR 接受错误为 222／440，C-HGB 为 223／443，Aux-LR 为 222／447；未确认主要指标的额外改善。Aux-LR 干净 AUROC 从 C-LR 的 0.851677 提升至 0.856834，配对区间支持小幅排序收益，但高置信漏检仍然明显。71 项测试、CV 外层重拟合、完整 bootstrap 回放、1,792 次抽查重推理和完整外部纳入审计通过。详细基线、区间、图表及复现命令见报告，正式主模型和 Demo 未替换。
