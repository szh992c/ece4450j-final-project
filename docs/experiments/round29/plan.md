# Round 29：Animal-10N 与 CIFAR-10N 标签噪声协议

本轮检验重新训练后的跨数据集适用性，使用两个数据集 × CE／SURE／SURE-APR × 种子 142、242，共 12 次 200 epochs 训练。2026-12-12 用户在测试前将种子缩减为两组；既有 342 产物保留为历史，不用于选模、表格或统计。主指标为官方测试集 Top-1 Accuracy；不增加 SIRC 训练、受扰测试、集成或其他噪声版本。没有同配方干净标签对照，因此仅比较带噪条件下的方法，不量化噪声导致的损失。SURE-APR 只检验 M1，M2 SIRC-Norm 不改变答案，M3 未纳入本轮。

## 数据与冻结

- Animal-10N 使用官方 50,000 训练／5,000 测试原图，64×64 RGB；类别顺序为 cat、lynx、wolf、coyote、cheetah、jaguar、chimpanzee、orangutan、hamster、guinea pig。约 8% 是官方数据描述，不能作为逐图真值。先对所有训练和测试图片建立精确像素 SHA-256／pHash64 汉明距离 ≤4 的完整连通组，排除训练侧触及测试的整组，再用种子 20261212 按组约 90%／10% 划分 Train／Val。不同标签的同组图片保持同一划分，不按标签拆组或纠错。保存原图与排除清单。
- CIFAR-10N 使用官方 PyTorch 顺序的 `CIFAR-10_human.pt:worse_label`。先逐项核对 `clean_label` 与 torchvision CIFAR10 标签，再复用 Round 14 的 38,992 Train／3,901 Val；重新检查 Train、Val 与官方 10,000 Test 的完整组隔离，发现冲突即停止，不静默修改固定划分。干净训练标签只用于对齐及全量／Train／Val 错标率审计。
- 数据适配返回原始图片、当前训练标签、稳定原始 ID；CRL 使用保留 Train 内部的稳定位置索引。标签版本、原文件 SHA-256、像素数组 SHA-256、类别映射、分组、划分和排除记录均落盘。读取正式训练前重新核验。
- 训练损失、CRL 正确性历史、验证选模都使用带噪标签。最高验证准确率的最早 checkpoint 胜出；前 120 轮 online，121–200 轮经 Train-only BN 重估的 SWA。12 个模型全部完成并冻结后才允许任何测试前向。

## 方法与预算

| 方法 | 分类头 | 损失与优化 |
|---|---|---|
| CE | 普通线性头 | CE、SGD、全程 cosine |
| SURE | Cosine，scale=8 | CE + 1.0 RegMixup + 0.2 CRL、SAM、SWA |
| SURE-APR | 同 SURE | 仅把辅助 batch 的后一半改为 APR；相位源的带噪标签不变 |

所有方法随机初始化；CIFAR 使用现有 CIFAR ResNet-18，Animal 使用作者 `model/vgg.py:vgg19bn`，包含 torchvision 7×7 adaptive pooling、4096 维两层分类器、Dropout 0.2。SURE 用复制普通最后一层权重的 Cosine 头；同种子主干摘要必须一致。

200 epochs，SGD lr=0.1、momentum=0.9、weight decay=5e-4，Mixup Beta(10,10)，SAM rho=0.05。SURE 121 轮开始 SWA，SWA lr=0.05、10 轮 cosine anneal。SAM 两步各有原图／辅助两次前向，四次均更新 BN，第二步重抽方法增强。CE 每步一次前向。不同方法拥有独立的样本顺序、常规增强、方法增强、Beta、SWA-BN 随机流；样本顺序和同种子主干共享，方法随机数不会改变后续样本顺序。VGG Dropout 使用持久化的 PyTorch 全局随机状态。

Animal 关闭普通裁剪和翻转，使用 ImageNet mean=(0.485,0.456,0.406)、std=(0.229,0.224,0.225)。CIFAR 保持 GPU padding4 crop32／flip0.5，mean=std=(0.5,0.5,0.5)。APR 先反归一化到 [0,1] 像素，重组幅度和相位、clip 后重新归一化。

每个数据集按 batch 128→64→32 做三轮短程试运行，SURE 和 SURE-APR 都必须完成训练及 SWA-BN 检查，冻结第一个通过的最大值，全部 CE／SURE／APR 正式运行共享。batch32 仍 OOM 就停止并保存失败记录。试运行使用真实数据子集，不做测试；总耗时只依据实测步耗时和 SWA 额外开销外推，明确标注未包含验证、存盘、热降频等误差来源。

每轮保存模型、SGD 动量、cosine、SWA、SWALR、CRL、各随机流／Python／NumPy／CPU／CUDA 状态、曲线和最早最佳选择，恢复时比较完整配置、源码／数据／划分／batch 冻结摘要。支持轮次边界暂停；不声称支持 batch 内恢复。

2026-12-12 速度修订保持 batch 128、float32、原 cudnn／TF32 设置、原优化器、增强与随机状态不变：保留 Train／Val uint8 像素驻留 GPU，统计采用原 float64 顺序累积并在轮末同步，SAM 保留原梯度范数核，只合并参数复制与加法。有限性检查移至轮末，发现非有限值不发布该轮 checkpoint。旧源码、产物与失败尝试保留；必须先通过三方法真实 Train 三轮精确对照／恢复和实际 SURE-242 下一完整轮对照，再迁移 checkpoint 到新执行目录。迁移只修改执行源码、显存冻结及执行元数据，模型／SGD／SWA／CRL／随机状态原样保留。

## 验证与报告

最小检查覆盖 APR 归一化／相位标签、历史 CIFAR 数值兼容、CRL 本地索引、SAM 恢复／四次前向、Train-only SWA、恢复结果与连续运行一致，以及最早最高验证选模。先 CIFAR 再 Animal，固定种子与 200 轮，不按测试结果追加或剔除。

冻结后保存每张官方测试图片的 ID、标签、预测，独立读取 CSV 复算正确数／总数、每类准确率和混淆矩阵；两数据集分别报告两种子均值、样本标准差（ddof=1）、SURE-APR−SURE 逐种子差（pp）及配对 t 95% 区间（n=2、df=1）。区间含零写证据不足，两个种子结论为探索性、推断能力有限。报告附逐种子训练／SWA 时间、峰值 allocated／reserved 显存、曲线、配置／checkpoint／预测摘要。完成标准是 12 次训练和评测完整且结果可核验，不要求 APR 胜出。

## 文献可比性与来源

本轮称为“统一协议下的复现与扩展”。作者 Animal 默认验证路径是测试集，公开管线有裁剪／翻转；本轮独立验证并按用户提供的论文说明关闭普通增强。论文准确率只可列参考，当前未重新核验论文数值。CIFAR-10N 是新增扩展数据集，采用同一噪声配方。

- [Animal 官方说明与申请](https://dm.kaist.ac.kr/datasets/animal-10n/)；网页仅提供申请表，不能把第三方下载包默认为官方已核验输入。
- [CIFAR-10N 官方标签与顺序说明](https://github.com/UCSC-REAL/cifar-10-100n/blob/main/README.md)。下载当前官方原文件后以实际 SHA-256 冻结版本。
- 作者固定 commit `5ce0193bc93e73b1c7f1f53aeda8854e997011e2`：[配置](https://github.com/Intellindust-AI-Lab/SURE/blob/5ce0193bc93e73b1c7f1f53aeda8854e997011e2/utils/option.py)、[数据管线](https://github.com/Intellindust-AI-Lab/SURE/blob/5ce0193bc93e73b1c7f1f53aeda8854e997011e2/data/dataset.py)、[VGG](https://github.com/Intellindust-AI-Lab/SURE/blob/5ce0193bc93e73b1c7f1f53aeda8854e997011e2/model/vgg.py)、[噪声运行配方](https://github.com/Intellindust-AI-Lab/SURE/blob/5ce0193bc93e73b1c7f1f53aeda8854e997011e2/README.md)。
