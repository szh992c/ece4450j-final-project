# 第十七轮固定计划

用户于 2026-11-29 批准执行。先完成两个种子、八组消融的预实验，达到固定门槛后完成受扰 CE 和组合方法的两种子完整训练。本轮执行终点为两种子报告。

## 方法和训练视图

复用第十六轮 SURE 的 CIFAR ResNet-18、十类余弦头、随机初始化、RegMixup、CRL、SAM、SWA。Train 与 Validation 继续使用第十四轮近重复完整组隔离清单。全部新视图来自现有 Train 图片，训练和预测为 float32、batch 128，包含尾批。

每张图片先使用 padding 4、crop 32、flip 0.5 生成弱视图。受扰视图从相同裁剪和翻转生成，每轮每张图片均匀抽选一种变换。在 [0,1] 上变换并裁剪后归一化至 [-1,1]。

| 变换 | 固定范围 |
| --- | --- |
| Gaussian noise | sigma 0.02–0.06 |
| Gaussian blur | kernel 5，sigma 0.4–0.9，reflect padding |
| Brightness | factor 0.7–1.3 |

两个视图使用同一真标签。置信度为模型自己的最大 softmax 概率，正确性由该视图的 argmax 与真标签比较获得。

```text
L = L_SURE + 0.5 * CE(z_a, y) + 0.5 * L_pair
d_i = stop_gradient(c_w_i - c_a_i)
L_pair = sum_i abs(d_i) * relu(0.05 - d_i * (s_w_i - s_a_i))
         / max(1, sum_i abs(d_i))
```

排序按有效对平均，零有效对保留可微零。受扰 CE 从第 1 轮启用，排序和 JSD 在前 10% 训练轮次之后启用。SAM 两步复用弱视图、受扰视图和第一步正确性标记，每步重新计算可微置信度。RegMixup 两步独立抽样。原 CRL 历史在完整 SAM 两步结束后，按第一步弱视图预测更新一次。

弱、Mixup、受扰三次前向在每个 SAM 步骤均更新 BN，扩展组每批共六次，SURE 每批四次。SWA BN 仅在 Train 弱增强上重算，每张图片每次重算访问一次。数据顺序、弱增强、Mixup Beta／排列、受扰、跨图排列和 SWA 使用独立可恢复 RNG。同 seed 所有消融共享初始化、数据顺序及各类抽样。

## 八组固定消融

| Variant | 内容 |
| --- | --- |
| sure | 完整 SURE |
| bn | SURE + 受扰前向，仅更新 BN |
| ce | SURE + 0.5 受扰 CE |
| pair | SURE + 0.5 正确性定向同图排序 |
| jsd | SURE + 0.5 受扰 CE + 12 两视图 JSD |
| fixed | SURE + 0.5 受扰 CE + 0.5 固定方向排序 |
| cross | SURE + 0.5 受扰 CE + 0.5 跨图片正确性排序 |
| combined | SURE + 0.5 受扰 CE + 0.5 正确性定向同图排序 |

fixed 使用正确性不同的同图有效对，统一要求弱视图更高置信。cross 将受扰端点随机非零循环移位，正确性按每个端点自己的真标签计算。各排序 margin 均为 0.05。JSD 对两视图概率与其均值计算，记录为 AugMix 思路的两视图适配。SURE、CRL、RegMixup、SAM、SWA、JSD 和跨视图排序的先例见[文献核查](../../research/sure-extensions-and-prior-art.md)。

## 冒烟、校准和预实验

先运行真实 CIFAR 输入三轮冒烟，核对损失、SAM 两步、BN 计数、Train-only SWA 以及连续／恢复的权重、SGD momentum、scheduler、正确性历史与所有 RNG。保存实际输入预览和失败记录。

Train 子集固定 seed 20261193，每类按随机完整组顺序选择 1,200 张，共 12,000 张。矩阵开始前对 SURE 和完整组合做三轮计时校准，并包含 SWA BN 重算。预计完整矩阵超过 12 GPU 小时则全矩阵统一选择每类 800 张，共 8,000 张，使用相同完整组顺序。配置在矩阵开始前固定。

八组各用 seed 142、242，60 epoch，Cosine T_max=60，SWA 第 37–60 轮、anneal 3，排序和 JSD 第 7 轮起启用。Validation 使用全部 3,901 张，配对受扰 seed 20261196。checkpoint 选择最早最高干净 Validation accuracy，选定后测量配对风险。计时校准和三轮冒烟的权重独立保存。

预实验进入完整训练须同时满足以下工程门槛。

- combined 相对同规模 sure 的平均 M 下降至少 0.20 pp。
- combined 相对 sure 的干净 accuracy 平均下降至多 0.30 pp。
- combined 相对 ce 的平均 M 下降至少 0.10 pp。

M 为干净 risk@90 与配对受扰 risk@90 的平均。未达标时完成全部消融、独立复算、成本与负结果报告，结束本轮训练。配置固定后按本计划执行。

## 完整两种子历史验证

预实验达标后训练 ce 和 combined 各两个种子，共四次 200 epoch。Train 38,992，Validation 3,901，Cosine T_max=200，SWA 第 121–200 轮、anneal 10，排序第 21 轮起启用。复核第十六轮同 seed SURE 的来源、配方和 SHA-256 后复用为参照。

主比较使用历史 CINIC selection 的 33,710 张原图与既有固定受扰视图。combined 相对原 SURE 平均 M 至少下降 0.20 pp，干净 accuracy 平均下降至多 0.10 pp。排序相对 ce 的平均 M 至少下降 0.10 pp 单独判断。

完整训练结束后统一报告两个种子的历史 CIFAR-10、CINIC valid、STL 和 CIFAR-10-C 十二条件。所有方法用自己的最终答案，包括 MSP、C25-A、三成员 Deep Ensemble、原 SURE、ce 和 combined。每条件报告 accuracy、risk@80/90/95、AURC、离散 Excess-AURC、高置信预测及错误、逐 seed 差值、训练与推理成本。

对图片近重复组做 10,000 次类别内配对 bootstrap，固定两个 seed，所有方法和视图共享抽样，重新计算每次的整数接受预算。区间条件于这两个种子、固定配置和历史数据。CIFAR-10-C 每条件只计一个实际受扰视图。已有 CINIC、STL 和扰动诊断影响了设计，所有结果称历史数据比较。

## 产物和独立核验

新产物写入 `outputs/experiments/round17/`，保存配置、源码快照、训练 ID／标签／组、抽样摘要、曲线、输入预览、在线／SWA／最佳权重、完整恢复状态、logits、接受集合、风险曲线、统计抽样、成本和失败。独立 NumPy 入口从 logits 和真标签重算最终答案、错误、同分排序、ceil 接受预算和全部主指标。

SURE 和扩展训练保持第十六轮的 cuDNN TF32 训练设置，正式配对评价及推理成本使用禁用 TF32 的 float32 推理设置，实际设置写入配置。原模型、数据、历史预测和恢复链接保留原始 SHA-256 绑定。
