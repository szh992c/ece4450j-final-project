# B3 小型 Deep Ensemble 与课程材料执行方案

2026-11-17。按用户批准的步骤实施：一页Proposal、一个B3直接方法对照、EDA／受扰案例及七分钟展示，并整理目录。该方案在两个新增成员训练与扩展测试前保存。既有CIFAR-10／CIFAR-10-C测试已经使用，本次明确为固定历史测试扩展，不宣称新的独立确认，不据本次测试调参。

## 固定比较

- 三个CIFAR适配ResNet-18：现有seed42、第194轮权重；新成员seed43、44，独立随机初始化。三者共用原seed42的40,000／6,000／4,000原图划分，模型随机种子不改变划分。
- 两个新成员各训练200轮、batch128，SGD学习率0.1、momentum0.9、weight_decay0.0005，CosineAnnealingLR(T_max=200)。单精度、确定性cuDNN，按干净Validation准确率选最佳checkpoint，同分保留最早轮；不访问测试数据训练或选轮。
- 干净来源训练，RandomCrop(32,padding=4,零填充)、RandomHorizontalFlip(p=.5)，像素缩放与mean/std=.5。新增成员采用批量GPU裁剪／翻转以减少逐图CPU处理，分布与原训练配方相同，随机数实现不同；保存实现与随机种子，不要求与原PIL增强逐位相同。
- Ensemble概率为每成员softmax后等权平均，不能先平均logits。用平均概率argmax重新生成预测类别、正确性与错误标签。错误分数为1−最大平均概率，校准针对ensemble自己的预测。
- 干净Validation上选90%覆盖阈值并冻结。十三个历史条件：clean及Gaussian Noise／Motion Blur／Fog／JPEG Compression，severity1／3／5，每条件10,000张，同原图ID配对。
- 主对照：原MSP、原Margin、RM-Clean、RM-Augmented、Ensemble-MSP；另外列三个成员的分类准确率。原RM输出和分类器类别沿用原正式实验，ensemble可以改变类别，报告明确这一差异。
- 指标：Accuracy、error AUROC、AURC、risk@90、ECE15、分类NLL、冻结阈值覆盖／接受内风险。受扰12条件等权宏平均，配对bootstrap2,000次、seed20261117，每次原图抽样在所有方法／条件共用，允许各方法错误标签不同；区间只反映固定模型图片不确定性。
- 无获胜门槛、无测试后追加种子或更改成员权重。质量无改善也完成B3对照。成本列新增训练时间、参数与三次前向，并对batch1／128进行同轮实测，包含三成员前向及聚合，不把FLOPs当时延。

## 交付与证据

1. 一页中文Proposal保留两个原研究问题，新增ensemble比较范围说明，真实成员未知留待填；另建实质贡献记录模板，建议角色不计作已完成贡献。
2. 保存训练配置、初始参数摘要、逐轮历史／trajectory、最佳权重与重载检查。训练可从保存的optimizer／scheduler／随机状态继续，保留中断记录。
3. 评估保存各成员logits、平均概率、各方法自己的错误标签与分数、阈值、逐条件指标／RC、bootstrap和来源摘要；用独立公式审计并抽样重新推理。
4. EDA仅用原训练／Validation特征，明确样本量与错误不平衡；受扰案例用冻结谓词、升序原图ID选取，作为事后描述，不反向改变模型。
5. 七分钟主讲计划8页，主讲时间总计420秒，附录保留必要细节；生成可编辑PPTX及逐页讲稿。实际人工排练与问答由团队完成，不能把计划时长写成已实测演讲时长。
6. 新成品使用独立日期目录，旧成品保留历史快照。归档只移动核对后的旧稿、临时预览或被替代材料，不破坏现用模型／协议路径；记录移动前后SHA-256和导航。

来源：[课程要求对齐](../../course/b3-requirements-and-progress.md)、[现有训练配方](../../../src/train_classifier.py)、[原冻结协议](../../../outputs/experiments/main/runs/final-protocol-v1.json)。
