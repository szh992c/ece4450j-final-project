# Round 27：紧扣 B3 干净训练约束的 SURE 效率与高频鲁棒性改进协议

冻结日期：2026-12-05。本协议在 Round 16 既有的近重复组隔离划分与五种子 200 轮框架下，验证严格满足课程 B3“仅在干净图像上训练（Train on clean images）”且保持**推理单次前向（1× forward）**的三层递进 SURE 改进机制（M2 → M1 → M3）。所有方法超参数与门控阈值均在测试前冻结，**绝不依据 CIFAR-10-C 测试结果调参**。

## 1. 固定问题与诊断动机

Round 16 五种子 200 轮历史对比（`docs/experiments/round16/b3/metrics-mean.csv`）暴露了原版 SURE 在 B3 场景下的三处精准瓶颈：

1. **高频噪声分类短板（核心痛点）**：SURE 在 Clean、Motion Blur、Fog、JPEG 上全面优于单模型 MSP 和 3 成员 Deep Ensemble，但在 `gaussian_noise-3` 上准确率仅 `36.63%`（低于 MSP `38.42%` 和集成 `39.34%`），导致 `risk@90` 反升 `+1.35 pp`；同一条件下 SURE 的 Error AUROC 却高达 `0.7220`（高于集成 `0.6793`）。根因在于 `RegMixup` 属空间低通线性混合，未建立高频振幅谱不变性。
2. **Cosine 头丢弃特征幅值与偏移信号**：`CosineClassifier(scale=8.0)` 在计算 logits 前强行做特征 L2 归一化，丢弃了对重度受扰高度敏感的特征范数 $\|\mathbf{h}\|_2$ 与类中心距离；推理端仅使用单指标 MSP。
3. **4× 训练开销与后期 CRL 饱和**：原版 SURE 每步执行 2 次 SAM ×（原图 + Mixup）共 4 次前向/反向（5 种子耗时 16.72 小时），且 `CorrectnessHistory`（CRL）在干净训练集后期准确率逼近 99%+ 后排序信号饱和。

## 2. 固定实验底座（零重训复用 Round 16 既有基线）

- **网络结构**：CIFAR 适配 ResNet-18（`src/models.py:build_classifier`）。
- **数据划分**：复用 `outputs/experiments/round14/runs/sources-20261121/split-manifest.json` 近重复组隔离划分，38,992 Train / 3,901 Validation / 10,000 Test。
- **训练数据约束**：**100% 仅使用 38,992 张干净 CIFAR-10 Train 图像**（禁止引入任何模拟或官方 CIFAR-10-C 扰动，禁止引入外部图集）。
- **评价数据范围**：Clean CIFAR-10 Test（10,000 张）+ 12 个官方 CIFAR-10-C 条件（`gaussian_noise`、`motion_blur`、`fog`、`jpeg_compression` × severity `1, 3, 5`，每条件 10,000 张）。注：原 12 条件已在历史轮次查看过，记作历史固定条件上的配对同口径对比；所有超参与选轮均仅依赖干净 Train/Validation。
- **既有基线（本地封存，直接同口径对齐）**：Round 16 `seed 142, 242, 342, 442, 542` 的 `ResNet-18 + MSP`、`3-member Deep Ensemble` 与 `原版 SURE`。
- **选模规则**：每轮按干净 Validation 最高准确率选最早最佳 checkpoint（第 1–120 轮评估 online 模型，第 121–200 轮评估 SWA 模型，与 Round 16 完全一致）。
- **核心 B3 指标**：Clean 及 12 受扰条件等权宏平均 Accuracy（含逐扰动、逐 severity 拆解）、`risk@90`（每条件接受 9,000 张，同分用 `round10-v1` 原图 ID SHA-256 打破）、Error-detection AUROC、ECE15、AURC、`risk@80/95`、高置信错误数（`MSP ≥ 0.99` 与 `≥ 0.95`），以及训练总秒数、GPU batch 1 延迟与 batch 128 吞吐。

## 3. 三层递进改进机制（冻结定义与超参）

### Phase 0 · M2：后处理双评分 `SIRC`（零训练成本，<0.02 ms 推理）
- 参考：Xia & Bouganis (ACCV 2022, arXiv:2207.07506)；SURE+ (arXiv:2603.03903)。
- 在冻结模型单次前向中同步提取分类头前 512 维池化特征 $\mathbf{h}(x)$ 与 logits $\mathbf{z}(x)$：
  - 主置信度 $s_1(x) = \max_k \operatorname{softmax}(\mathbf{z}(x))_k$；
  - 两种冻结的无参几何偏移量（统计量仅在干净 Train 上计算）：
    1. `sirc_norm`：$s_2(x) = \|\mathbf{h}(x)\|_2$；
    2. `sirc_centroid`：$s_2(x) = -\min_{c \in \{0..9\}} \|\mathbf{h}(x) - \boldsymbol{\mu}_c\|_2$（到最近干净类中心的负欧氏距离）。
  - 风险分数（越大越不可靠，保持预测类别和分类概率不变）：
    $$R_{\text{SIRC}}(x) = \max(1 - s_1(x), 10^{-12}) \cdot \Big(1 + \exp\big(\operatorname{clip}(-a\,(s_2(x) - b), -30, 30)\big)\Big)$$
  - 标定参数 $a = 1 / \sigma_{\text{val}}$、$b = \mu_{\text{val}} - \sigma_{\text{val}}$ **严格由干净 Validation 上 $s_2$ 的均值与标准差确定**，不看 CIFAR-10-C。

### Phase 1a · M1：频域干净增强 `Clean-APR`（0 额外训练前向、0 额外推理延迟）
- 参考：Chen et al. (ICCV 2021, arXiv:2108.08487)；Yin et al. (NeurIPS 2019, arXiv:1906.08988)。
- 复用原 `sure_loss` 中的第二路辅助前向槽位（与原版保持完全相同的 128 batch 大小与前向次数）：
  - 每个 batch 前一半样本（`[:m]`）执行原 `RegMixup`（`Beta(10,10)` 软标签 CE）；
  - 后一半样本（`[m:]`）执行 `Clean-APR`：将图像从 `[-1, 1]` 映射回 `[0, 1]`，与同 batch 随机置换的另一张**干净图像**做 2D `rfft2`，保留自身相位谱 $F_1 / (|F_1| + 10^{-8})$，振幅谱按逐图 $\alpha \sim U(0, 1)$ 线性混合 $(1-\alpha)|F_1| + \alpha|F_2|$，经 `irfft2` 裁剪到 `[0, 1]` 再映射回 `[-1, 1]`，保持原标签 $y_i$ 计算 CE。
  - 辅助支路总损失按样本等权合并，权重沿用 `RECIPE['mixup_weight'] = 0.5`。
  - `update_swa_bn` 保持干净增强 Train 遍历，确保 M1 严格只改变单一主因素（辅助混合支路）。

### Phase 1b · M3：训练提效与去饱和优化（`Friendly-SAM + LookSAM` + 去 CRL，保持 `CosineClassifier` 严格单因素对照）
- 参考：Friendly-SAM (CVPR 2024, arXiv:2403.12350)；LookSAM (CVPR 2022, arXiv:2203.02714)；SURE+ (arXiv:2603.03903)。
- 正式训练前冒烟核查记录（未接触任何测试集）：3 轮干净冒烟与 10 步隔离测试发现，① `LookSAM` 的 `alpha = 0.7` 在 CIFAR ResNet-18 + SGD(`lr=0.1`) 下梯度发散，改为 `alpha = 0.1` 后收敛稳定；② 无界线性分类头在 `lr=0.1` 与 1.5× 组合损失下首轮出现 logit 爆炸（`val_loss=5860`），`ELogitNorm` 与 SAM 上升步在分类头权重范数上也存在冲突。因此正式训练前将 M3 冻结为**保留 `CosineClassifier(scale=8.0)` + 移除后期饱和的 CRL + `FriendlyLookSAM(period=5, alpha=0.1)`**，既保证数值稳定与低 ECE15，又使 `sure_apr` 与 `sure_apr_fast` 构成严格的“优化器提效 + 去 CRL”单因素受控对照：
  1. **Friendly-SAM**：梯度 EMA 衰减 $\beta = 0.9$，全梯度消除系数 $\sigma = 1.0$，扰动半径 $\rho = 0.05$；每步计算扰动方向 $\mathbf{d}_t = \mathbf{g}_t - \sigma \mathbf{m}_{t-1}$ 后再更新 $\mathbf{m}_t = \beta \mathbf{m}_{t-1} + (1 - \beta)\mathbf{g}_t$。
  2. **LookSAM**：周期 $k = 5$，正交锐度复用系数 $\alpha_{\text{look}} = 0.1$。每 5 步执行完整 2-step Friendly-SAM 并缓存逐参数正交分量 $\mathbf{g}_v$；其余 4 步仅执行 1 次前向/反向并合成 $\mathbf{g}_{\text{eff}} = \mathbf{g} + \alpha_{\text{look}} \frac{\|\mathbf{g}\|_2}{\|\mathbf{g}_v\|_2 + 10^{-12}} \mathbf{g}_v$。
  3. **移除后期饱和的 CRL**：`crl_weight = 0.0`，保留 `CosineClassifier(scale=8.0)`，推理阶段零额外前向，并继续支持基于归一化前特征范数 $\|\mathbf{h}\|_2$ / 类中心距离的 M2 SIRC。

## 4. 分阶段执行、统计检验与预设过线门槛

- **统计检验**：2,000 次按真实类别分层的原图近重复组配对 bootstrap（seed `20261205`），所有方法与条件共享同一次重抽样。
- **Phase 0（零训练，5 种子 `142..542`）**：在 Round 16 封存的 5 份 200 轮 SURE 权重上评估 `sirc_norm` 和 `sirc_centroid`。
  - **保留门槛**：受扰 12 条件宏平均 `risk@90` 下降（95% 区间上界 < 0）或 Error AUROC 提升（95% 区间下界 > 0），且干净集 `risk@90` 与 AUROC 不退化（退化幅度 ≤ 0.05 pp / 0.0005）。
- **Phase 1（2 种子 `142, 242` 全量 200 轮）**：训练 `sure_apr`（SURE + M1）与 `sure_apr_fast`（SURE + M1 + M3），并叠加评估 M2。
  - **M1 扩训门槛**：两种子 12 条件宏平均 `risk@90` 均低于同种子原 SURE 且平均下降 ≥ `0.50 pp`（95% 区间上界 < 0），Gaussian Noise 3 准确率明显回升，且干净测试准确率平均下降 ≤ `0.30 pp`。
  - **M3 扩训门槛**：200 轮训练耗时相对同种子 `sure_apr` 下降 ≥ `35%`，且 12 条件宏平均 `risk@90` 不劣于 `sure_apr` 超过 `0.15 pp`（同时干净准确率相对原 SURE 下降 ≤ `0.30 pp`）。若 M3 质量未过线，则如实记录为效率—质量权衡消融，主方案以 `sure_apr`（+ 过线的 M2）扩训。
- **Phase 2（5 种子对齐与同合同计时）**：仅对 Phase 1 胜出主方案补齐 `seed 342, 442, 542`，执行统一 CPU-to-CPU GPU 推理计时（batch 1 / batch 128）与独立复算审计。
