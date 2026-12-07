# Round 27 · 严格一次性独立盲测验证（Confirmatory Single-Shot Evaluation）

完成日期：2026-12-07。为严格满足“不在测试集上调参、并在未曝光受扰测试集上仅评估一次（*evaluate once on unseen corrupted test sets*）”的协议合规要求，本阶段**不重训任何模型、不调整任何超参数或 Clean Val 门控**，直接复用已冻结的 25 份 5 种子模型权重（`seed 142, 242, 342, 442, 542`）与 Clean Validation 标定的 `SIRC-Norm` 门控 $(a, b)$，对本仓库此前从未下载、从未评估、也未在早期合成增强中出现过的 4 类官方 CIFAR-10-C 腐败（`shot_noise`、`defocus_blur`、`frost`、`elastic_transform` × severity `1, 3, 5`，共 12 个盲测条件）执行严格单次前向推理与独立全量复算审计。

- 原有 12 个 CIFAR-10-C 条件（`gaussian_noise`、`motion_blur`、`fog`、`jpeg_compression`）现明确重定位为 **历史开发与诊断基准（Historical Diagnostic Benchmark）**（见 [Phase 2 历史基准结果](phase2-results.md)）。
- 本次 12 个全新条件为 **严格一次性独立验证（Confirmatory Single-Shot Evaluation）**，原始产物位于 `outputs/experiments/round27/runs/phase2-blind-eval-20261207/` 与 `phase2-blind-audit-20261207.json`（内置防覆盖保护）。仓库内轻量副本与图：[phase2-blind-summary.json](evidence/phase2-blind-summary.json) · [phase2-blind-metrics.csv](evidence/phase2-blind-metrics.csv) · [phase2-blind-audit.json](evidence/phase2-blind-audit.json)。

---

## 1. 合规冻结边界与未曝光证明

- **零历史曝光**：全仓库既有 CIFAR-10-C 仅使用过 `data/cifar10-c`（`gaussian_noise`、`motion_blur`、`fog`、`jpeg_compression`）与 `data/cifar10-c-extension`（`impulse_noise`、`snow`、`contrast`、`pixelate`），早期合成增强仅使用过 `gaussian_noise`、`gaussian_blur` 与 `brightness`。本次盲测选取 4 大类均衡组合：`shot_noise`（Noise）、`defocus_blur`（Blur）、`frost`（Weather）、`elastic_transform`（Digital），经 HTTP `Range` 分段拉取至独立目录 `data/cifar10-c-blind`（13 个文件 SHA-256 与 10,000 标签逐一校验通过）。
- **零重训与门控锁定**：25 份 `best.pt` 权重 SHA-256 全量登记；`r16_sure` 与 `sure_apr` 的 `SIRC-Norm` 门控 $(a, b)$ 在 Clean Validation（`3,901` 张）复算后与已封存 [phase2-summary.json](evidence/phase2-summary.json) 最大差 `<= 1e-12`，且推理前后全部模型 `state_dict` 零变动。

---

## 2. 12 项未曝光盲测条件宏平均主结果（5 种子均值，`seed 142..542`）

| 评价域 | 方法 | 推理前向 | Accuracy ↑ | ECE15 ↓ | Error AUROC ↑ | AURC ↓ | risk@80 ↓ | risk@90 ↓ | risk@95 ↓ |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **12 盲测条件宏平均** | Round 16 `MSP` | 1× | 74.736% | 16.581% | 0.83607 | 0.12258 | 18.226% | 21.307% | 23.139% |
| 12 盲测条件宏平均 | Round 16 `Deep Ensemble` | **3×** | 76.275% | 10.398% | 0.84757 | 0.11069 | 16.906% | 19.820% | 21.598% |
| 12 盲测条件宏平均 | Round 16 原版 `SURE` | 1× | 78.388% | 6.333% | 0.87898 | 0.08856 | 14.199% | 17.328% | 19.264% |
| 12 盲测条件宏平均 | 原版 `SURE + SIRC-Norm` | 1× | 78.388% | 6.333% | 0.88124 | 0.08752 | 14.119% | 17.279% | 19.244% |
| 12 盲测条件宏平均 | `sure_apr` (M1, MSP) | 1× | **80.511%** | **5.713%** | 0.88766 | 0.06913 | 11.992% | 15.119% | 17.111% |
| **12 盲测条件宏平均** | **`sure_apr + SIRC-Norm` (M1+M2)** | **1×** | **80.511%** | **5.713%** | **0.88937** | **0.06836** | **11.909%** | **15.097%** | **17.092%** |

### 高置信错误事件统计（5 种子合计，`600,000` 次盲测预测）

| 阈值 | `r16_msp` | `r16_ensemble` | `r16_sure` | `sure_apr` |
| --- | ---: | ---: | ---: | ---: |
| `MSP ≥ 0.99` | `21,627 / 345,365` (`6.262%`) | `7,833 / 294,127` (`2.663%`) | `209 / 161,186` (`0.130%`) | `239 / 186,531` (`0.128%`) |
| `MSP ≥ 0.95` | `46,998 / 420,513` (`11.176%`) | `20,797 / 358,254` (`5.805%`) | `5,261 / 315,025` (`1.670%`) | **`5,193 / 334,953` (`1.550%`)** |

---

## 3. 2,000 次配对近重复组 Bootstrap 统计检验（seed `20261205`）

| 对比项（12 盲测条件） | `risk@90` 差值 | `risk@90` 95% CI | `Error AUROC` 差值 | `Error AUROC` 95% CI |
| --- | ---: | ---: | ---: | ---: |
| **`sure_apr + SIRC-Norm` − 原版 `SURE`** | **−2.2311 pp** | **[−2.3451, −2.1083] pp** | **+0.01039** | **[+0.00882, +0.01195]** |
| **`sure_apr + SIRC-Norm` − 3 成员 Ensemble** | **−4.7230 pp** | **[−4.8759, −4.5653] pp** | **+0.04180** | **[+0.03948, +0.04413]** |
| **`sure_apr + SIRC-Norm` − `r16_msp`** | **−6.2102 pp** | **[−6.3662, −6.0475] pp** | **+0.05330** | **[+0.05089, +0.05571]** |
| **`sure_apr + SIRC-Norm` − 原版 `SURE+SIRC-Norm`** | **−2.1822 pp** | **[−2.2961, −2.0662] pp** | **+0.00813** | **[+0.00659, +0.00963]** |
| `sure_apr` (MSP) − 原版 `SURE` | −2.2091 pp | [−2.3211, −2.0877] pp | +0.00869 | [+0.00717, +0.01018] |
| `sure_apr + SIRC-Norm` − `sure_apr` (MSP) | −0.0220 pp | [−0.0522, +0.0024] pp | **+0.00170** | **[+0.00125, +0.00212]** |

---

## 4. 逐未曝光腐败与强度拆解（5 种子均值）

![五种子未曝光 CIFAR-10-C 盲测各扰动与强度对比](blind-corruption-comparison.png)

| 条件 | `r16_ensemble` Acc / AUROC / risk@90 | `r16_sure` Acc / AUROC / risk@90 | `sure_apr + SIRC-Norm` Acc / AUROC / risk@90 |
| --- | :---: | :---: | :---: |
| `shot_noise-1` | 88.17% / 0.9080 / 6.88% | 87.06% / 0.9110 / 7.79% | **89.98% / 0.9246 / 5.15%** |
| **`shot_noise-3`** | 55.64% / 0.7555 / 41.25% | 53.33% / 0.7917 / 42.85% | **61.65% / 0.8355 / 33.85%** |
| **`shot_noise-5`** | 33.04% / 0.6799 / 65.49% | 32.63% / 0.7429 / 65.11% | **40.37% / 0.7703 / 56.70%** |
| `defocus_blur-1` | 95.38% / 0.9407 / 1.32% | **95.70%** / 0.9493 / **1.02%** | 95.52% / **0.9505** / 1.12% |
| `defocus_blur-3` | 89.91% / 0.9038 / 5.60% | 91.87% / 0.9307 / 3.66% | **92.37% / 0.9324 / 3.24%** |
| **`defocus_blur-5`** | 54.89% / 0.7393 / 42.07% | 66.40% / 0.8209 / 29.42% | **71.67% / 0.8405 / 23.96%** |
| `frost-1` | 92.21% / 0.9222 / 3.63% | 92.68% / 0.9316 / 3.09% | **93.02% / 0.9369 / 2.75%** |
| `frost-3` | 79.53% / 0.8657 / 15.60% | 83.42% / 0.8926 / 11.46% | **83.70% / 0.9012 / 11.01%** |
| `frost-5` | 68.94% / 0.8209 / 26.77% | **75.25%** / 0.8655 / **19.67%** | 74.48% / **0.8707** / 20.35% |
| `elastic_transform-1` | 91.54% / 0.9107 / 4.26% | 92.40% / **0.9300** / **3.26%** | **92.45%** / 0.9286 / 3.30% |
| `elastic_transform-3` | 87.77% / 0.8912 / 7.63% | 89.55% / **0.9204** / 5.68% | **90.26%** / 0.9198 / **5.17%** |
| `elastic_transform-5` | 78.30% / 0.8330 / 17.34% | 80.37% / 0.8612 / 14.92% | **80.67% / 0.8613 / 14.56%** |

> **观察与如实披露**：Clean-APR 对未曝光的高频泊松散粒噪声（`shot_noise-3/5` `risk@90` 分别降低 `9.00 pp / 8.41 pp`）和重度失焦模糊（`defocus_blur-5` `risk@90` 降低 `5.46 pp`）均带来显著的跨腐败泛化收益；在 `frost-5` 上原版 SURE 的分类准确率和 `risk@90` 略优（`75.25% / 19.67%` vs `74.48% / 20.35%`），但 `sure_apr + SIRC-Norm` 的 Error AUROC 仍保持更高（`0.8707` vs `0.8655`）。总体 12 个盲测条件上，`sure_apr + SIRC-Norm` 仍以 `1×` 单次前向显著优于 3 成员 Deep Ensemble（`risk@90` `−4.723 pp`）与原版 SURE（`risk@90` `−2.231 pp`），且 `SIRC-Norm` 稳定贡献了 `+0.00170` Error AUROC 提升（`95% CI [+0.00125, +0.00212]`）。

---

## 5. 独立全量复算审计（`phase2-blind-audit-20261207.json`）

执行 `python -u -m scripts.audit_blind_round27` 对全部盲测结果完成零信任独立重算校验，**全部通过（`"pass": true`）**：

- 独立校验 `data/cifar10-c-blind` 全部 14 个文件（含 `source.json`）SHA-256 与 10,000 测试标签对齐；
- 独立重载 25 份冻结权重（`r16_msp` / `r16_ensemble` / `r16_sure` / `sure_apr`），校验 SHA-256 一致、Clean Val 门控重算一致（`max_sirc_gate_abs_diff = 0.0`）且推理后权重零篡改；
- 独立重算全部 **360 行**明细指标与汇总均值，与 `metrics.csv` 和 `summary.json` 逐项比对：`max_metric_abs_diff = 0.0`、`max_summary_agg_abs_diff = 0.0`、`integer_mismatches = 0`。
