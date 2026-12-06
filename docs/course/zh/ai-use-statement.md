# AI 使用声明（AI Use Statement）

更新日期：2026-12-06。本声明对应 ECE4450J 课程项目最新交付基线（B3 课程基线 + Round 27：Clean-APR 与 SIRC-Norm）。

## 1. AI 辅助范围与工具边界

团队成员（Lin Duo、Shao Ziheng）在项目开发中使用了编码与研究型 AI 助手，辅助范围严格限定于：

1. **实验脚手架与代码重构**：起草并重构 Clean-APR 2D FFT 混合（`src/round27_mechanisms.py`）、SIRC 评估与分层 bootstrap（`src/round27_sirc_eval.py`、`src/round27_phase2.py`）、GPU 计时与独立审计（`scripts/audit_round27.py`）及课程图表/PPT 脚本。
2. **数据与文献核查辅助**：整理 Round 16 / Round 27 已落盘指标与配对置信区间，下载核对 7 篇核心参考文献（Deep Ensemble、SURE、APR、SIRC、LookSAM、ELogitNorm、CIFAR-10-C）原始 PDF。
3. **文稿与图表排版**：将实验报告（`docs/experiments/round27/phase2-results.md`）同步到中文 Final Report 与英文 Presentation，生成配图及 PDF/PPTX。

## 2. 禁止 AI 替代与事实防篡改原则

1. 所有实验数字均直接读取自持久化产物（`docs/experiments/round27/evidence/`、`outputs/experiments/round27/runs/`、`outputs/experiments/b3-ensemble/`），未经 AI 估算或插值。
2. 核心逻辑与产物经独立测试及复算验证：单元测试（`tests/test_round27.py` 等）；独立复算审计 `phase2-audit-20261206.json`（`195` 条 `metrics.csv` 行浮点差 `0.0`、`0` 项整型错配、`196,575` 次 GPU 计时差 `0.0`）。
3. **不保留未真实执行记录**：成员分工权重、核查签字（[individual-contributions.md](individual-contributions.md)）与排练时长（[rehearsal-log.md](rehearsal-log.md)）严格留作“待填写”或空白。

## 3. 已完成与待完成的人类核查清单

- **已通过自动化验证**：Clean Train `38,992` / Clean Val `3,901` 零泄露哈希审计；`scripts.repository check --metadata-only`；PPT 逐页渲染 PNG 与 PDF 视觉核查。
- **待团队提交前人工核查**：核对 Final Report（中文）与英文 Presentation 结论一致；补填 `individual-contributions.md` 分工签字与 `rehearsal-log.md` 真实排练记录。
