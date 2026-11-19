# 第六轮：ConfidNet 原实现核验与 ResNet-18 基线适配

2026-11-15。按用户“核验原方法的实现并适配为 baseline”执行。先固定作者源码、核验数值与训练语义，再训练项目适配基线。原分类器和既有协议不变。

## 原实现依据与可比性

固定作者提交 `57d4a056adab1eb75f4a54c73422e60751ea3709`，保留 Apache-2.0 源码和摘要。核验 `512→400→400→400→400→1` 四次 ReLU、无头部 dropout／StandardScaler／先验 bias，TCP MSE（weighting=1）、Adam 更新及复制网络的冻结边界。原代码按名字冻结 BN，适配改用模块类型，确保覆盖 ResNet 的 downsample BN，BN affine 仍可在置信度分支微调。

原补充材料给出头部训练 500 epochs、Adam lr=1e-4、小批量；编码器微调用很少 epochs、lr=1e-7 或1e-8，没有唯一轮数。公开发布的 clone checkpoint 配置则是500 epochs、lr=1e-5。**本轮适配以论文配方为主**，固定微调20 epochs、lr=1e-7，明确这是轮数适配；不会把发布权重配置和论文配方混成一种精确复现。

作者 v0.1.0 的 CIFAR-10 clone checkpoint（epoch162）同时含预测和置信度分支。先在官方 CIFAR-10 test 上复算该发布模型的 MSP／ConfidNet 指标，并与论文参考值对照；只核验发布模型推理，不重训其 VGG。数据已在项目中使用，该核验不是新的独立测试。报告任何数值差异，不调参追逐论文数字。

## 项目基线适配

主模型仍为既有第194轮 ResNet-18。使用原固定 6,000 张 Reliability Train 训练，4,000 张干净 Validation 按作者的 **AP-Error** 选择 checkpoint；不把分类器40,000张训练数据混入RM。此划分与作者45k／5k不同，名称明确标记为 `ConfidNet-R18` 适配。

- 一个预定训练 seed=42；不根据结果换 seed，结果只覆盖这一训练实例。
- 头阶段：五层400宽头，500 epochs，batch128，Adam1e-4，无weight decay／scheduler，原始池化表示不标准化；每epoch重采样水平翻转（p=.5）及±15°均匀旋转、nearest／黑色填充。使用GPU批量变换并与 torchvision/PIL 核验；教师在这些实际增强像素上重新生成表示和TCP，而不是复用固定干净目标。
- 教师所有参数冻结并保持 eval；ResNet-18 本身无 dropout，这是与作者VGG的结构差异。原网络梯度显式切断，BN运行统计不更新。
- 每epoch以固定无增强 Validation 的 AP-Error 选最佳头，严格增大才替换，平局保留更早epoch。固定验证比原代码复用训练增强的验证更稳定，此偏差明确记录。
- 复制阶段：从原ResNet-18创建独立编码器，初始化最佳头；微调编码器和头，包含BN affine，但BN统计始终固定，关闭任何dropout。Adam1e-7、20epochs、同样的在线训练增强。以同一Validation AP选择，包含epoch0候选；即使最后选回epoch0，也执行并记录完整20轮。
- 保留 `ConfidNet-Head` 和 `ConfidNet-FT20` 两个输出。原预测始终来自冻结教师，独立编码器不改变主分类类别。按作者采用sigmoid置信度，错误分数为负置信度，保留实际float32输出产生的同分；不对TCP输出计算正确性ECE／NLL。

## 比较、指标与验证

完整基线包括 Constant、MSP、Margin、Entropy、DOCTOR、Prototype-only、C-LR、D-LR、C-HGB，与两个ConfidNet适配一起在相同主分类结果上比较。主要报告 risk@90／接受错误，同时报告AUROC、AURC、AP、高置信错误捕获、TCP MSE及固定阈值迁移。模型按原AP选，评估主目标仍沿用项目risk@90，不按结果改标准。

模型选择完成后，分别从干净Validation分数固定90%目标阈值（score≤cutoff，同分全接受），保存模型／阈值／源码／输入摘要。再评估既有模拟增强Validation及已使用的CIFAR-10.1／10.2两域；它们只作后续比较，不宣称独立新验证。使用2,000次按真实类别分层、按原图配对bootstrap，seed=20261119，两域共享计数；主要比较Head−C-LR、FT−Head、FT−C-LR及二者相对MSP／Margin。区间不包含训练随机性和选择不确定性。

核验内容：作者原始头路径与适配头前向／loss／梯度／一步Adam一致；教师无梯度、独立编码器无参数别名、所有BN统计固定且affine可训练；增强像素对照；发布checkpoint安全加载与完整VGG前向；各阶段选优、模型重载、独立指标／抽样、预测类别与来源摘要。保存运行轨迹、结果报告和目录登记，不覆盖原实验及课程ZIP。
