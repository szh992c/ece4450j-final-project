# Validation 基线代码与结果复核

日期：2026-11-14。按用户指定的 `matt-skills-curated:code-review`，分别执行规范轴和规格轴审查，并独立复算指标与不确定性。

结论：**初审发现的缓存回放 P2 缺陷现已修复。原始 4,000 张 Validation 运行的数值经重新推理和独立计算确认正确，可以作为开发基线。尚不足以得出独立最终测试或干扰泛化结论。** 初审证据保留如下；后续修复与验证见文末。

## 首次审查范围与固定版本

- 已解析并检查提交范围：`f124b11a5fe48444bba4fee20c15b8a2600943a4...a50d4a72eaba3997215dd38149e8916b7bd27dfd`。
- 新增评估代码尚未提交，因此在固定提交差异之外，直接检查 `src/baselines.py`、`src/evaluate_baselines.py`、对应两个测试文件和工作区文档。仅检查提交差异会漏掉这些文件。
- 评估源文件 SHA-256：`baselines.py` 为 `4613f4359f88643bd906e7a4ccffbc29621228c5c48ea894d084c974e7154f00`；`evaluate_baselines.py` 为 `60b0388714323f236a9f4444ccb7a6fdc635b6593c45539ebf7e53347b12f9aa`，与原运行记录一致。
- 规格依据：[项目计划](../main/plan.md)第 3、5、7、9 节、[基线选择说明](../../research/reliability-baselines.md)及用户“固定分类器、先跑 Validation 四种基线”的要求。

## Standards

**[P2，已修复] 回放产物中的验证声明可能不再对应实际缓存。**

位置（修复前）：`src/evaluate_baselines.py:255–263`，重点为 259–263 行。代码只检查 `dataset`、`split` 字符串，随后保留原始 `observed_validation`、`checkpoint_validation_reproduced=true` 等字段，没有核对当前数组与这些声明是否一致。违反“来源与验证证据应对应实际参与计算的数据”的可复现性要求。

复现使用真实缓存的临时副本：将一个预测正确的标签改为另一个合法类别，保留来源信息，再运行 `--cache`。程序正常结束，新 summary 为 3,819 个正确、accuracy 0.95475，但 config 仍声称 observed accuracy 0.955、checkpoint validation reproduced 为 true。

建议：为原始 ID、标签和 logits 保存内容摘要；回放时验证摘要及由数组重算的计数、accuracy/loss。原始推理验证与本次回放验证应分开记录，无法再次验证的条件不能直接沿用为当前验证结果。

影响：后续缓存筛选、拼接或处理后可能生成来源声明错误的报告。**不是当前原始缓存错误的证据。** 未发现其他需要提出的规范轴问题。

## Spec

**[P2，已修复，同一缺陷的规格影响] CLI 回放未保证完整 Validation。**

位置（修复前）：`src/evaluate_baselines.py:255–263`。从真实缓存临时删除最后一条记录后，`--cache` 成功生成 3,999 张结果，来源信息却保留 4,000 张和验证通过标记。未满足本次“完整 4,000 张 Validation、相同样本可复算”的约束。旧 `tests/test_evaluate_baselines.py` 的回放测试使用 4 张、2 类缓存，也没有覆盖正式 CLI 的数据规模与类别协议。

建议：正式回放检查 `(4000, 10)`、合法的十类标签、原图 ID 与固定划分的一致性或保存的 ID 摘要，并增加截断／改动缓存被拒绝的回归用例。通用的小规模指标单元测试可保留在底层函数，不应让 CLI 的正式数据约束失效。

其余检查：四种公式、错误正类、右端点 AURC、同分的均匀随机排列期望、模型冻结与最终测试隔离均符合本次规格。尚未计算 ECE、未冻结部署阈值、未训练 RM 属于此次分阶段任务的边界，不视为缺陷。

## 原始结果的核验

对 `outputs/validation-baselines-20261114-194944-904381/`：

1. 从同一 `best.pt` 重新执行 GPU 推理，4,000 张的 ID、标签和全部 logits 与原缓存逐元素相同；参数和 BatchNorm 缓冲区不变。
2. 4,000 个 ID 顺序匹配 Validation，与两训练划分均不重叠；十类各 400 张，无缺失值或非有限 logits。权重、划分和评估源码哈希均匹配。
3. 独立代码用 SciPy 计算分数，以全部“错误—正确”图片对直接计算 AUROC，以各保留前缀直接计算 AURC；与已有报告一致，比较容差 `1e-12`。
4. 现有 11 项 unittest 全部通过。上述两种异常缓存仍被接受，说明通过现有测试不能排除缺失的完整性检查。
5. bootstrap 内核另经独立核验：前 100 次抽样逐元素复现；抽查 12 次 × 4 方法对照 sklearn AUROC 和同分期望 RC，最大差异 `1.11e-16`。

## AUROC 的含义

AUROC 是 ROC 曲线下面积。这里把“分类错误”定义为正类，把四种分数统一为“越大越像错误”。改变拒绝阈值，可得到检出错误的比例与误拒正确图片比例之间的曲线。

等价理解：随机取一张分类错误图片和一张分类正确图片，分数把错误图片排得更可疑的概率；同分计半次。0.5 对应随机排序，1 对应完全分开。

因此 Margin 的 AUROC 0.930876 表示约 93.09% 的这类图片对排序正确。它不表示分类准确率，也不表示检出了 93.09% 的所有错误；后者取决于拒绝阈值。分类器准确率仍为 95.50%。定义依据：[Hendrycks & Gimpel，§2](https://arxiv.org/html/1610.02136v3#S2)。

## 相对 MSP 的收益

当前四种方法都属于已有基线；RM-Clean／RM-Augmented 尚未训练，不能报告本项目 RM 相对基线的收益。下表只比较已有基线之间的差异。

| 方法 | AUROC 增量 | AUROC 增量的配对 95% 区间 | AURC 相对下降 | 90% coverage 的错误数 |
| --- | ---: | --- | ---: | ---: |
| MSP | 基准 | — | 基准 | 42 |
| Margin | +0.004522 | [+0.000789, +0.008953] | 11.88% | 42 |
| DOCTOR-α | +0.000442 | [+0.000071, +0.000852] | 0.30% | 42 |
| Entropy | +0.000172 | [−0.000837, +0.001229] | −0.92%（略差） | 41 |

Margin 的 AUROC 提高约 **0.452 个百分点**，不是分类准确率提高 0.452 个百分点。AURC 从 0.006473 降至 0.005704，绝对差为 −0.000769，配对 95% 区间为 [−0.001660, −0.000112]。相对 AURC 降幅的重采样区间约为 [2.03%, 21.53%]。

在 90% coverage 处，Margin 和 MSP 都保留 3,600 张，其中 42 张错误：保留集准确率 98.83%。两者风险差为 0，配对 95% 区间约为 [−0.1111, +0.1111] 个百分点。因此在这一运行点，没有观察到 Margin 额外减少错误。

相对全部接受，MSP/Margin 都拒绝 400 张图片，其中 138 张原本分类错误、262 张原本分类正确；以减少 10% 自动回答量为代价，保留集错误率从 4.50% 降到 1.1667%。这属于拒答的收益，不是修正了原分类器的预测。

## 统计可靠性的边界

使用 **10,000 次配对 bootstrap**，种子 `20261114`，在每个真实类别内按原图 ID 有放回抽取 400 张，保持原验证集分层设计；每次四个方法共用相同图片。区间为双侧 95% 百分位区间。

在这个固定分类器和 Validation 数据的探索性分析中，Margin 的 AUROC/AURC 改善得到支持；DOCTOR 的数值收益很小；Entropy 的总体排序改善未得到明确支持。没有通过两条独立置信区间是否重叠来判断差异，而是直接计算每次配对差值的区间。

关键限制：第 194 轮 checkpoint 本来就是在这同一 Validation 上选出的；该集又用于观察和比较四种分数。bootstrap 不会消除这种模型／方法选择影响，也没有做多重比较校正；区间不覆盖重新训练、不同划分或干扰分布变化的不确定性。4,000 张中仅有 180 个错误。因此这些结果可支持下一步开发，不能升级为独立最终测试结论或部署风险保证。

## 复现本次复核

```powershell
python scripts/audit_validation_baselines.py --run-dir outputs/validation-baselines-20261114-202251-733905 --repeats 10000 --seed 20261114
```

复核脚本：[audit_validation_baselines.py](../../../scripts/audit_validation_baselines.py)。当前命令指向修复后重新生成的完整缓存；当前统计产物：[audit.json](../../../outputs/experiments/baseline/audits/baseline-audit-20261114-202433-921169/audit.json)、[差异表](../../../outputs/experiments/baseline/audits/baseline-audit-20261114-202433-921169/comparisons.csv)、`bootstrap-draws.npz`。首次审查的统计产物仍保留于 `outputs/_archive/superseded/baseline-audit-20261114-200444-035629/`；两次统计值和抽样结果一致。

## 修复完成与验证

2026-11-14 按用户授权修复，缓存职责移至 [validation_cache.py](../../../src/validation_cache.py)，由评估入口统一调用。正式回放先检查格式版本、4,000×10 数组、合法且唯一的 ID、十类各 400 张标签、有限 logits，再核对完整载荷摘要、原始 ID／数组摘要和重算的 accuracy/loss。校验失败不会创建结果目录。

完整载荷与原始推理时的数组分别保存摘要，因此即使处理后重新导出并更新了外层摘要，也不能继续复用旧的数组证据。原始 `provenance` 保持不变；当前 `execution` 明确区分 `checkpoint_inference` 与 `cache_replay`，并记录回放未执行模型推理。

无完整性摘要的旧格式不再接受，错误信息要求从 `--checkpoint` 重新生成。本次已自动使用同一权重生成 `outputs/validation-baselines-20261114-202251-733905/`；原缓存保持不变，没有修改模型或指标算法。

验证：17 项测试通过，覆盖删行、改标签、改 logits、ID 重排、来源修改、重新导出、非法形状／类型／取值、旧缓存拒绝及多次回放。真实新缓存的 ID、标签和全部 logits 与首次运行逐元素一致；完整 CLI 回放的 summary、metrics/predictions/risk-coverage CSV 与首次运行逐字节一致。10,000 次 bootstrap 复算产物一致。规范轴和规格轴复核均确认原 P2 缺陷已解决，无新的待修复问题。[真实回放验证记录](../../../outputs/experiments/baseline/runs/validation-baselines-20261114-202251-733905/cache-fix-verification.json)。
