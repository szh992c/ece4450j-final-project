# 第十四轮固定计划

批准日期：2026-11-21。目标是检验固定 C25 的平均收益是否经得住完整训练重复，并在 STL-10 九个共同类别上外部确认。允许个别 seed 退化；不根据成绩更换 seed、档位、数据或实现。

## 固定配方与成员

五组 main／aux-A／aux-B：142／143／144、242／243／244、342／343／344、442／443／444、542／543／544。A 为正式版本，B 为预定复验，全部保留。十五个 ResNet-18 均使用 CIFAR 的 3×3 stem、无 maxpool、十类输出，float32、200 epoch、batch 128；SGD lr 0.1、momentum 0.9、weight decay 0.0005；CosineAnnealingLR T_max=200。GPU uint8 padding4、crop32、flip0.5，固定 mean=std=0.5；干净 Validation accuracy 最早最佳 checkpoint。

文献／课程对照：MSP、Margin、DOCTOR-α、三成员 Deep Ensemble。项目对照：RM-Clean、R0、完整 R1-A/B、C25-A/B；Entropy 附表。Ensemble 平均成员 softmax 概率，使用自己的预测与错误标签，其他方法的分类答案来自本组 main。

每组重拟 Scaler／LR 并重校准阈值。R0/R1 沿用四维主特征／四维辅助信号，LR C0.1、L2、lbfgs、max_iter5000、tol1e-6、无 class weight，Fit clean／augmented 各权重0.5。RM-Clean 使用同一 Fit 原图的 clean，沿用 C1.0、max_iter2000、tol1e-8。固定 C25，辅助仅在 R0 error logit 严格大于开发两视图75%顺序统计量的较高者时前向；未调用使用 R0，调用使用 R1。接受阈值仅在开发 clean 的90%顺序统计量上校准。

## 来源、划分与封存

先从原像素建立精确 SHA-256／pHash64 距离≤4 的完整连通组，再排除触及旧来源的组及跨类别组，避免先删除近邻后漏掉桥接重叠。CIFAR 训练若与旧外部图同组先排除；其余按整组、按类别分层分配 Train／Validation／Fit／开发留出，目标80／8／6／6%，split seed20261171，五组共用，实际数量服从组完整性。所有训练 ID、角色、真实数量、来源摘要随模型／缓存保存。冻结历史入口保持兼容。

CINIC train 为阈值开发，历史 valid 为确认；核验官方包 MD5 与全部210,000张 ImageNet 候选的像素及旧清单绑定，含旧排除图。保守连通组隔离后保存纳入和排除原因。配对受扰沿用 light-moderate-v1，seed20261155。

STL 官方二进制包 MD5=91f7769df0f17e558f3565bffb0c7dfb；test_X.bin=7f263ba9f9e0b06b93213547f721ac82，test_y.bin=36f9794fa4beb8a2c72628de14fa638e。另存 SHA-256。剔除 monkey，最多7,200张；car→automobile，其余共同类别对应。RGB、Pillow bilinear 整图缩32，不裁剪；保留十类概率，frog 输出计错，不作九类重归一化。与74,000张旧 CIFAR 系列和210,000张 CINIC 候选按完整连通组排重。每共同类别至少400独立组，不足则评分前停止 STL 确认并保留来源失败证据。

先封存五组权重、Scaler、路由／接受阈值、纳入清单，再统一评价 CIFAR-10、Gaussian noise／Motion blur／Fog／JPEG × severity1／3／5、历史 CINIC 确认、STL。技术故障只同 seed、同配置恢复；不利结果不触发省略。

## 统计与成本判据

主比较 C25-A−MSP；CINIC／STL 各自 M=(clean risk@90+配对受扰 risk@90)/2，每域接受 ceil(0.9N)，同分使用 round10-v1 原图 ID 哈希。保存每组差值、五组均值／样本标准差、双侧95% t 区间（df4）；另做10,000次 seed＋类别内近重复组层次配对 bootstrap，所有方法、seed、视图共享图片组权重。训练重复和图片抽样证据分别报告。

平均收益达标要求两个数据集分别均值<0、t 与层次 bootstrap 区间上界均<0；未达标报告证据不足并列出收益和退化 seed。质量保持目标：C25−对应 R1 的 M 区间上界≤+0.20pp、clean≤+0.10pp。B 完整报告但不择优替代 A。

CINIC／STL 各固定1,024张原图池，类别分层、组隔离，batch1／128；每组两个新进程各五块交错测量。计时从已解码 CPU 输入到 CPU 类别／接受输出，包含实际条件辅助前向，报告相对MSP耗时、相对完整R1节省、调用率、P95、吞吐与共同驻留／增量显存。单图平均节省≥25%，节省95%区间下界>0，P95增幅区间上界≤5%。不因质量未达标而省略成本。

## 核验、归档与发布

正式运行前核验完整连通组、成员角色、错误标签、Scaler 边界、真实配置与 checkpoint 恢复，复用关键测试，补核心回归，做不计入正式结果的最小冒烟。独立从 logits／标签复算特征、路由、接受集合、风险、区间；少量真实输入重载权重重放。保存 AUROC、AURC、完整 risk-coverage、分类 accuracy 与分类／识错校准指标。

文档集中本目录，产物在 outputs/experiments/round14/{runs,audits,analysis,history}。五组正式结果、权重、预测、协议、manifest、源码快照、轨迹、抽样及失败均保留。复核后归档试跑／失败／被替代版本；PowerShell 原生命令移动前确认工作区内绝对路径，移动后核验逐文件数量、大小、SHA-256，更新索引、登记、恢复映射和复现入口。只清理可再生缓存或有同摘要保留副本的重复。上传代码、中文文档和小型证据至既有 GitHub，完整数据／权重／大数组留本地。

来源：[STL 官方](https://cs.stanford.edu/~acoates/stl10/) · [torchvision 官方解析／校验实现](https://github.com/pytorch/vision/blob/main/torchvision/datasets/stl10.py) · [上轮泄露审计](../shared/data-leakage-audit-20261121.md)
