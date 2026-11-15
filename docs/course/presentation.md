# Presentation 讲稿与来源

18 页主讲，2 页备选。展示时长与课程格式待确认。

## 1. 基于冻结分类器的图像分类可靠性估计与拒答

冻结 ResNet-18 上的受控比较与失败分析

ECE4450J  2026-11-15

技术稿，团队署名待确认

讲稿：介绍研究对象和项目背景。

## 2. 高置信度错误与可靠性估计

2

官方标签 frog
预测类别 cat
MSP 0.997，仍然预测错误

RQ1：学习组合特征能否改善错误检测？
RQ2：模拟增强能否改善选定受扰条件？

Clean 原图 ID 59，按预先声明规则选取。整体结论依据完整测试集。

讲稿：RQ1：组合特征能否比 MSP 和 Margin 更有效地识别错误？RQ2：控制原图、权重和正则后，模拟增强是否改善受扰表现？MSP 来源：Hendrycks & Gimpel，https://arxiv.org/abs/1610.02136

## 3. 数据划分与冻结分类器

3

分类器 200 轮，选择第 194 轮。Validation Accuracy 95.50%。
最终干净 Accuracy 94.97%。所有可靠性方法共享类别预测。

讲稿：50,000 张官方训练图按真实类别分层，seed 42，原图索引互斥。CIFAR 适配 ResNet-18 从头训练，SGD lr=0.1、momentum=0.9、weight_decay=0.0005、cosine 200 轮、batch 128。来源：docs/classifier-training.md、docs/project-plan.md。

## 4. 四特征 Logistic Regression

4

StandardScaler 只拟合 6,000 条干净训练记录。
两组共用 scaler，输出 P(correct)。三特征 NoNorm 为附加消融。

讲稿：correct=1 当预测类别等于官方标签。池化向量未经 L2 归一化。StandardScaler 仅拟合干净 Reliability Train。LR：L2、C=1、lbfgs、class_weight=None、max_iter=2000、tol=1e-8。来源：src/reliability_model.py、docs/rm-clean-mvp.md。

## 5. 干净与增强训练的公平对照

5

每原图保留一张干净图和一张增强图，增强后重新标注。
Noise σ 0.02-0.06，Gaussian Blur σ 0.4-0.9，Brightness 0.7-1.3。
训练错误记录：干净 296，增强 971。

Gaussian Blur 与测试 Motion Blur 不同。训练增强参数未使用最终测试选择。

讲稿：两组总样本权重均为 6,000，保持相同 C，使正则与损失的相对权重可比。增强图片重新推理和标注，不能继承正确性标签。每原图均匀选择一种 Noise、Gaussian Blur 或 Brightness，参数在训练图片检查后固定。权重与正则来源：https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression

## 6. 首次测试前冻结的评估协议

6

主指标：Error Detection AUROC
受扰主对照：12 个条件的 AUROC 差值等权平均
支持指标：AURC、Risk-Coverage、概率 ECE

按原图配对 bootstrap。区间只覆盖固定模型的测试图片不确定性。

讲稿：AUROC 中错误为正类；错误分数分别为 1-MSP、-Margin、1-P(correct)。AURC 是 k/n 处右端点风险均值，同分按均匀顺序期望。ECE 使用 15 等宽箱。两千次类别分层配对原图 bootstrap，全部条件和方法共用抽样，95% percentile 区间。来源：outputs/final-protocol-v1.json。

## 7. 干净 RM 优于 MSP，与 Margin 相近

7

RM-Clean - MSP：+0.005290，95% CI [+0.002486, +0.008459]
RM-Clean - Margin：+0.000077，95% CI [-0.000479, +0.000698]

讲稿：干净测试 10,000 张、503 个错误。图的纵轴截取 0.910-0.930 以展示小差异。90% coverage 时，Margin 与两个干净 RM 保留 150 个错误，MSP 151。差值区间不是单个模型 AUROC 区间。

## 8. 四特征增强未改善受扰主指标

8

增强 - 干净：ΔAUROC -0.000361，95% CI [-0.000826, +0.000084]
ΔAURC +0.000470，95% CI [+0.000287, +0.000662]，风险排序退化

讲稿：宏平均对 Gaussian Noise、Motion Blur、Fog、JPEG severity 1/3/5 共 12 条件等权。纵轴截取 0.818-0.830。增强减干净的 AUROC 区间包含 0，不能断言存在正收益或严格等效。AURC 差值为正，方向是退化。

## 9. 增强只在 Noise 三档的点估计改善

9

其余九个条件点估计均下降。宏平均需要同时保留局部退化。

讲稿：每根柱表示同一条件 RM-Augmented 减 RM-Clean 的 AUROC 点估计。正值是改善。完整配对区间见 comparisons.json，柱图不替代区间推断。

## 10. 分类器准确率随受扰强度下降

10

干净 Accuracy 94.97%，12 条件宏平均 72.38%。

讲稿：四类受扰各包含完整 10,000 张测试图，severity 1/3/5。准确率只有共享分类器的一套结果，RM 不更新预测类别。数据来源与官方 CIFAR-10-C 发布：https://zenodo.org/records/2535967

## 11. 校准改善与错误排序改善可以不同

11

Gaussian Noise

Motion Blur

Fog

JPEG

横轴为 Severity。各图蓝色 MSP，绿色 RM-Clean，紫色 RM-Aug。

讲稿：四张原生图显示同一受扰族内三种概率方法的 ECE，15 等宽箱。Margin 不是概率，因此不计算 ECE。增强 RM 宏平均 ECE 下降，但 AUROC 未改善，AURC 退化。不同小图共用 0-0.6 纵轴。

## 12. 拒答的 Risk-Coverage 权衡

12

clean

Noise-3

大量拒答仍不能保证受扰输入可靠。纵轴尺度分别适配各条件。

讲稿：每条 RC 曲线完整保留 k=1..10000 的数值点，无抽稀。横轴 coverage，纵轴接受集错误率，越低越好。同分按均匀顺序期望。代表条件在测试前声明，另外两个条件见附录。

## 13. 去 Norm 消融支持特征迁移瓶颈

13

三特征增强 - 三特征干净：+0.000301
95% CI [+0.000193, +0.000401]。收益很小，主模型未替换。

讲稿：开发期 RM-Clean 与 Margin 排序 Spearman 0.999932；Norm 系数由 0.003097 增至 0.225893。独立测试中四特征增强减三特征增强的干净 AUROC -0.004176，区间 [-0.006028,-0.002502]；受扰宏平均 -0.000658，区间 [-0.001118,-0.000209]。系数和相关性不是因果证明，原主模型保持不变。

## 14. 干净阈值不保证受扰风险

14

强 Noise 下，保留集错误率仍然很高。
固定阈值的覆盖率与风险必须一起报告。

讲稿：表内各条件均使用 Validation 上固定 RM-Clean 阈值，不能按测试曲线重新选择。不同方法 coverage 不同，接受错误数差值不能当作等覆盖率收益。

## 15. RM 能识别部分错误，也会漏检

15

RM 识别的错误

ID 779，dog 预测为 frog
MSP 0.975，RM-Clean 0.834
RM-Clean：人工检查

RM 漏检的错误

ID 61，cat 预测为 dog
MSP 0.997，RM-Clean 0.964
RM-Clean：接受

讲稿：案例按冻结谓词、条件顺序与最小原图 ID 选择，不重复原图。六类在首个条件 Clean 已找到，不能称为受扰代表案例。此页只解释机制，不用个例替代完整指标。

## 16. 拒答会误拒正确预测，增强也有得失

16

正确预测被拒绝

ID 15
ship 预测为 ship
Clean 0.470 拒绝
Aug 0.490 拒绝

增强 RM 识别错误

ID 58
deer 预测为 dog
Clean 0.874 接受
Aug 0.801 拒绝

增强 RM 漏检

ID 1227
cat 预测为 dog
Clean 0.809 拒绝
Aug 0.810 接受

讲稿：展示正确预测被拒绝、增强 RM 识别的错误与增强 RM 漏检的错误。阈值分别冻结，RM-Clean 0.854758，RM-Augmented 0.804385。标签来自官方记录。

## 17. 可运行的可靠性与拒答 Demo

17

输入：原生 32×32 图像
输出：预测类别、P(correct)、接受或人工检查
默认 RM-Clean，支持 MSP 与 RM-Augmented

python -m src.demo --gui --device cuda

已验证 CIFAR-10 十类及本项目受扰条件。
高可靠性分数仍可能错误，未验证未知类别检测。

讲稿：演示命令 python -m src.demo --gui --device cuda。CPU 将 cuda 改成 cpu。无标签原生 32×32 图片只输出类别、估计可靠性及接受/人工检查，不显示 correct。来源：src/demo.py、docs/final-experiments.md。

## 18. 结论与适用范围

18

RM-Clean 改善部分错误检测，强简单基线仍有竞争力。
四特征增强未改善主指标，概率校准改善可同时发生。
去 Norm 避免部分退化，三特征增强收益很小。

结论限定于固定分类器、划分、增强种子和选定条件。
区间不覆盖重训不确定性，也未校正多重比较。
受控负结果与可复现证据构成本项目的主要贡献。

讲稿：RQ1：相对 MSP 的部分收益得到支持，相对 Margin 的收益有限。RQ2：四特征增强没有改善预定受扰宏平均 AUROC，AURC 退化。Norm 消融支持域迁移瓶颈。仅一个分类器、划分和增强种子，bootstrap 不覆盖重训和多重比较。CIFAR-10-C 分段摘要核验，整包 MD5 未验证。

## 19. 附录：另外两个代表条件的 RC（备选）

19

Motion Blur-3

fog-3

图中方法与主结果一致。完整 12 条件 RC 数值保留在实验输出。

讲稿：完整保留 Motion Blur 3 与 Fog 3 的每条 10,000 点曲线。代表条件在最终分析前冻结。所有原始点均进入可编辑图表以及独立工作簿。

## 20. 附录：来源与 AI 用途（备选）

20

Hendrycks & Gimpel，MSP 错误检测基线，2017
Guo et al.，现代神经网络校准，2017
Ovadia et al.，分布偏移下的不确定性，2019
Geifman & El-Yaniv，选择性分类，2017
CIFAR-10-C，官方数据发布，Zenodo 2535967

Codex 协助方案、代码、实验核验和材料整理。
数值来自保存的实验记录，AI 用途详见独立声明。
团队署名与课程 AI 政策仍待确认。

讲稿：参考：Hendrycks & Gimpel https://arxiv.org/abs/1610.02136；Guo et al. https://proceedings.mlr.press/v70/guo17a.html；Ovadia et al. https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html；CIFAR-10-C https://zenodo.org/records/2535967；Geifman & El-Yaniv https://arxiv.org/abs/1705.08500。AI 实际用途与责任详见 docs/course/ai-use-statement.md，课程政策待核对。

所有页的原始数据与论文链接保留在 PPTX 讲者备注中。
