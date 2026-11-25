# 第十五轮执行与恢复

本轮 `20261124` 全部正式阶段已完成并退出。复查使用本文末尾的最终交付核验命令；已完成的训练、评分和计时目录保持原字节。原完整入口为 `python -X utf8 -u -m scripts.run_pipeline_round15 all --suffix 20261124`，阶段顺序与技术恢复规则保留如下。

顺序为：分组准备 → 两组共六教师、两个加权与两个轻量辅助 → 最新真实输入冒烟 → 答案专属识错LR、Train原型与校准阈值 → 独立拟合审计 → 12组合及配额／随机消融评分、独立复算与小样本权重重放 → 固定筛选。无候选通过就生成停止报告。

入选后先核验STL train官方二进制、全部历史使用和旧291,200候选的完整连通组。每类不足400独立组则生成来源停止报告。历史扫描的旧引用需要逐项查看证据，解释源码引用与实际使用的差别；扫描失败不能视为“未使用”。来源合格才补齐后三组并封存，随后统一评分、统计、计时、独立审计、报告登记。

| 阶段命令 | 功能 |
| --- | --- |
| `prepare` | 复用第十四轮分组划分，生成Train三折及CINIC校准／筛选两份 |
| `cross-predict` | 使用已有完整教师重建未见图的预测和困难权重 |
| `train` | 串行训练初筛两组，已完成成员验证后复用 |
| `fit` | 最新冒烟、两组识错LR／原型／阈值与独立边界审计 |
| `screen` | 开发评分、独立复算、真实权重重放、固定候选筛选 |
| `confirm` | 来源核验、入选辅助补齐后三组、全五组封存及评分／统计 |
| `time` | 两域各五组、两个先后新进程各五块真实条件推理与成本审计 |
| `report` | 根据实际终态从已审计产物生成报告与登记，不启动新增训练 |
| `all` | 按全部固定阶段顺序执行，遇预定筛选／来源失败终止后续实验 |

命令均追加 `--suffix 20261124`；所有相对路径基于项目根。环境为 `ece4450j`，当前验证的解释器是 `D:/Users/ld/anaconda3/envs/ece4450j/python.exe`。无需依赖 `conda run`；可先激活环境或直接用解释器绝对路径。

```powershell
& 'D:/Users/ld/anaconda3/envs/ece4450j/python.exe' -X utf8 -u -m scripts.run_pipeline_round15 all --suffix 20261124
```

训练seed、架构、角色、样本ID、组manifest、OOF教师权重摘要、初始化与训练配置均写入模型包。中断每10epoch保存完整optimizer、scheduler、Python／NumPy／Torch／CUDA／增强generator状态；技术恢复按相同seed与配置重跑最后未封存epoch。教师固定last.pt；辅助按干净Validation准确率取最早best.pt。

运行中不要修改训练绑定的 `src/round15_training.py`、`src/round15_data.py`、`src/round15_execution.py`、单成员入口及其旧训练依赖和本轮plan.md。启动完整接续后，其实现来源清单也固定；涉及有效性的修订先保留受影响阶段原版本、失败和来源，再同设置恢复。

评分只读取正式校准冻结阈值。所有正式域评分必须提供全五组预评分seal；只在开发筛选时允许无seal。协议、源码快照、数据纳入清单、Scaler和权重摘要组成复现边界。正式成本不使用离线强制25%配额，时间边界是已解码CPU输入至CPU最终决定，包含真实条件辅助前向。

成本worker临时保持Windows系统唤醒，记录系统事件。未知慢请求保留；只有明确休眠或CUDA故障允许整块作废同序重测，最多三次技术恢复后保留失败并停止排查。batch128统计以整批请求为单位，P95判据采用各seed内P95的均值比，汇总池P95另报。

正式产物分别位于 `outputs/experiments/round15/runs/`、`audits/`、`analysis/`；不计成绩的烟测和恢复记录位于 `history/`。各已完成目录用config、manifest、summary核对原字节；缺少summary只说明未封存，需要同时看命令退出码、进程和最近训练轨迹。大文件留本地，小型结果摘要和中文报告集中本目录。最终状态、完整本地文件清单与新登记通过报告入口生成。

实际完成10次训练、2,000 epoch、两组12组合筛选、五组统一评价、三域各10,000次层次统计及20个顺序新进程／100个正式计时块。原辅助、风险门控、按需概率平均入选；两种新辅助没有补训后三组。全部正式成本块有效，无休眠／CUDA故障重测。自动报告已生成并绑定receipt；比较报告与图另由[后处理入口](../../../scripts/describe_auxiliary_comparison.py)从审计通过的原始产物生成。该入口拒绝同一输出目录覆盖，当前交付为 `analysis/comparison-20261125/`。

总接续和全部训练／评分／计时写入进程退出后，再运行[最终交付核验](../../../scripts/verify_round15_delivery.py)。核验读取成功的当前源码完整测试凭证，检查公开指标与原始接受整数、证据副本、登记保留及第十四轮原字节，并刷新 `analysis/archive-20261124/inventory.json`；该清单逐文件执行两遍SHA-256核验，不复用大小／修改时间缓存。最终核验日志和清单自身位于同一归档目录，作为清单外的自描述凭证保留，避免循环摘要。

```powershell
& 'D:/Users/ld/anaconda3/envs/ece4450j/python.exe' -X utf8 -u -m scripts.verify_round15_delivery --suffix 20261124 --output outputs/experiments/round15/analysis/archive-20261124 --test-evidence outputs/experiments/round15/audits/complete-verification-with-delivery-entry-20261124.json
```

最终核验凭证为 `outputs/experiments/round15/analysis/archive-20261124/delivery-verification.json`；本地完整清单和公开证据的范围分别保存，GitHub不提供权重／预测数组。发布检查使用[暂存核验入口](../../../scripts/verify_auxiliary_publication.py)，具体命令与授权范围见[GitHub指南](../../guides/github.md)。

[固定计划](plan.md) · [第十四轮原封存入口](../round14/execution.md) · [全部实验](../README.md)
