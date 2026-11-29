# 第十八轮 · SURE 冻结特征错误预测头

CIFAR-10-C 的 12 个历史条件上，MSP 加 8 维内部特征使错误检测 AUROC 从 **0.85979** 升到 **0.85995**，配对差值 95% 区间为 **[−0.00065, +0.00117]**。risk@90 从 **20.218%** 升到 **20.220%**，未通过预设扩展门槛。在 24 个 seed 与条件组合中，特征头相对 MSP 新拦截 80 个错误预测事件、新放行 81 个。新增 GPU 训练为零。[结果、图表与案例](results.md)

每个 seed 使用第十六轮的冻结 SURE 权重。头只在第十四轮的 2,926 张干净 Fit 上拟合，在 2,921 张干净 Holdout 上检查。配对评价使用种子 20261129 抽取的 2,000 张原图，每类 200 张。干净 CIFAR-10 与 CIFAR-10-C 的 Gaussian noise、Motion blur、Fog、JPEG compression 各强度 1、3、5 共用这些 ID。两份头均在读取本轮受扰模型输出前封存。

比较 A 是 `1−MSP`。比较 B 对 MSP 错误对数几率拟合逻辑回归。比较 C 加入 512 维池化特征在 Fit 上拟合的前 8 个主成分。两组回归均使用 Fit 标准化、等权样本和默认 L2 正则（`C=1`，`lbfgs`，最多 1,000 次迭代）。概率用 sigmoid 转换，排序使用线性输出。扩展门槛要求 C 在两个 seed 上的受扰宏平均 AUROC 都严格高于 A、B，且 C 的受扰宏平均 risk@90 至多等于 A。

在项目根目录复现，运行名使用新值。默认在 CUDA 提取特征，`--device cpu` 可进行全 CPU 复现。

```powershell
conda activate ece4450j
python -m scripts.run_sure_head_round18 --run-name pilot-reproduction
```

最终运行产物保存在本地 `outputs/experiments/round18/runs/pilot-20261129-delivery/`，包含 `sample-ids.json`、`protocol.json`、每个 seed 的 `heads.npz`、各条件特征和逐图预测、成本、配对区间及执行源码快照。结果和图表是该次运行报告的副本。每个条件的 AUROC、risk@90、接受集合和完整曲线从逐图预测复算。另用显式重抽样核对了两个 seed 上各 9 个 bootstrap 样本，并在全部条件上核对了合并成单个仿射头后得到的错误概率。审查修正和补充报告后重跑，64 份样本清单、头参数、特征、预测和指标文件逐字节一致。24 个受扰 seed 与条件组合均各接受 1,800 张，因此直接用整数接受错误总数比较扩展门槛。

首轮冒烟入口的两个分支分别在 CPU 和 GPU 做像素归一化，logits 最大绝对差为 2.03×10⁻⁶，超出当时的 10⁻⁶ 容差。统一归一化顺序后，原前向、特征提取前向和重新应用余弦头的 logits 在两个 seed 上均逐位一致。正式运行的分类器参数与 BN 状态逐位核对通过。
