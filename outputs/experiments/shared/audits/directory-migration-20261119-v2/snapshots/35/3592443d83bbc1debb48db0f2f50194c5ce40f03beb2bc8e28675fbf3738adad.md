# 第七轮方法适配与执行说明

本轮按批准计划执行 SDN IC-only 的单出口 ResNet-18 适配。源码位于
`src/early_exit.py`、`src/early_exit_reliability.py`；实验入口为
`scripts/run_early_exit_round7.py`，独立回放入口为 `scripts/audit_early_exit_round7.py`。
主分类器沿用第 194 轮 checkpoint。

## 作者实现与项目适配

作者固定提交为 `a55644624c9dc064d1372f6a486055edd94c9def`，文件与许可证见
[第三方说明](../../third_party/sdn/README.md)。两个出口分别使用 16×16×128 和
8×8×256 特征，最大／平均池化到 4×4，接十分类线性层；混合系数直接学习，
未加 sigmoid 或截断。头参数分别为 20,491／40,971。

头输出、普通交叉熵、梯度和 Adam 一步与作者源码逐项核对。训练采用
40,000 张原分类器训练图的真实类别、零填充随机裁剪与水平翻转，Adam
lr=0.001、weight decay=0.0001；固定 25 轮，第 15 轮完成后 lr 乘 0.1。
三个 seed 为 42、20261122、20261123；不按验证效果选 epoch 或 seed。
同一 seed 的两个头共享冻结前缀特征，各自维护优化器。

项目主干显式保持 eval，所有参数和 BN buffers 每轮与原状态逐张量比较。
作者训练循环仅冻结梯度后调用 train，因此这里的 BN 冻结是项目必要适配。
作者末端选择置信度最高的头；项目在未退出时使用原末层。原规则单独
记录于头诊断，不作为项目部署规则。这些核验不宣称复现原论文多出口结果表。

## 真实路径与评分

诊断接口返回中间 logits、末层 logits 与池化向量；实际接口返回逐图类别、
接受决定与出口位置。实际路径只计算一次前缀，提前接受后跳过后缀；
存活样本使用已有特征继续计算。CPU 索引恢复批次原顺序，空存活集合不调用后缀。
所有正确性统计从实际返回类别重新计算。

SDN-MSP 使用中间最大 softmax；SDN-LR 仅用中间 MSP、entropy、logit margin，
标准化与 L2 LR 沿用 `FIT_SETTINGS`。门控不读末层或跨层分歧。
末层拒答比较 Margin、A-LR，以及 A-LR 加概率 L1 分歧，最后一项属于
SDN confusion 与现有 RM 的组合。存活 Fit 样本不足 20 个错误或缺少任一
正确性类别时跳过该 seed 的末层 LR，明确保留 Margin。

## 数据与选择

Reliability 6,000 张按真实类别和原分类器正确性分层，固定 seed=20261126，
划为 Fit 3,000／Policy 1,500／Check 1,500；受扰视图沿用同一原图 ID 和
既有 seed=20261114。Check 不生成训练或 Policy 诊断特征。门控、scaler、
完整 A-LR 和存活末层 LR 只用 Fit 干净数据。

Policy 使用批准的八个退出阈值。每个位置和门控家族只保留满足干净与 M
风险增量≤0.001、平均退出率最高的候选；退出率同分时保留更保守阈值。
至多四个候选完成真实路径计时。位置／家族／退出阈值由主 seed 决定并共享
到其余 seeds。后续只比较三个固定末层方案；完全同分的优先顺序遵循计划。

部署末层 cutoff 在 Policy 干净实际存活集合上达到整体 90% 目标后冻结。
分数同分全接受，离散样本和同分可能使实际覆盖稍高于目标，应报告实际覆盖。
各域离线 risk@90 对提前接受集合保留全部答案，仅对存活末层分数排序；
提前接受超过 90% 时不可达。固定 cutoff 的覆盖与 risk@90 分开报告。
存活分数完全同分时离线排序使用固定输入顺序，不使用真实类别打破同分；
部署 cutoff 的同分全部接受。

Check 和确认集共享真实类别分层、原图配对的 2,000 次 bootstrap，seed=20261127。
主验收对照原来用 6,000 张拟合的 A-LR，另列 Fit 重拟合 A-LR。
主 seed 和至少另一 seed 必须通过质量、平均时延与 P95 门槛；只有质量差值
配对 95% 区间上界≤0.001 才表述支持非劣。没有通过则保存负结果，不继续调参。

## 性能边界与复现命令

从驻留 CPU 图像到返回 CPU 数组，包含预处理、传输、出口、门控、存活压缩、
末层评分及顺序恢复，同步 GPU；不含文件读取或人工接管。主干 float32，CPU
分数 float64，禁用 TF32，与既有成本协议一致。候选和基线同轮交错、使用相同请求。
正式测量三轮；每轮 batch1 测 200／预热 30，batch128 测 20／预热 5，保存
原始计时、平均、P50、P95、吞吐与显存。短 smoke 只验证流程。

在项目 Conda 环境执行：

```powershell
python -m unittest tests.test_early_exit tests.test_early_exit_protocol -v
python -m scripts.run_early_exit_round7 --phase smoke
python -m scripts.run_early_exit_round7 --phase all
python -m scripts.audit_early_exit_round7 --source outputs/early-exit-round7-check-具体时间戳
```

每个阶段使用新目录，`--phase train/develop/check/confirm --source 前阶段目录`
可分段续接；完成的 Check 和确认不再次执行。只有完整成本可行性通过的位置
进入训练。原 Validation 和已用外域的后续结果标为历史比较；新确认使用固定
作者提交的 CIFAR-10.2 train，先查历史记录，再与 CIFAR-10 全 60,000 张、
CIFAR-10.1、CIFAR-10.2 test 及文件内部精确去重。全部剩余样本一次性确认，
不重新训练或校准。正式 Demo 的升级需另有明确操作，本轮默认入口保留。

[批准计划](round7-low-cost-plan.md) · [相关研究](../research/early-exit-and-low-cost-rm.md)
