# 课程复现与提交清单

更新日期：2026-12-06。本清单对应 Round 27 收官版本（B3 课程基线 + SURE 瓶颈诊断 + Clean-APR 与 SIRC-Norm 改进），明确区分“仓库可读证据”“完整本地复现”和“课程提交包”。不把原始 CIFAR 数据、权重、逐图预测或完整复现 ZIP 上传 Git；不虚构未执行的排练或平台提交记录。

## 1. 环境与仓库健康检查

实验环境使用 Conda `ece4450j`（含 PyTorch CUDA、Matplotlib）；课程 PDF 构建使用仓库根目录 `.venv`（ReportLab / pypdf / Pillow）；原生 PPTX 与幻灯片渲染使用 Windows Office PowerPoint COM（`D:/Users/ld/anaconda3/python.exe`）。安装入口见 [environment guide](../guides/environment.md) 与根目录 `requirements.txt`。

```powershell
D:/Users/ld/anaconda3/envs/ece4450j/python.exe -m scripts.repository check --metadata-only
D:/Users/ld/anaconda3/envs/ece4450j/python.exe -B -m unittest discover -s tests -p "test*.py"
git diff --check
```

## 2. Round 27 主实验、计时与独立复算审计

Round 27 完整实验方案、Phase 0/1/2 结果与五种子证据位于 [round27 README](../experiments/round27/README.md) 与 [phase2-results.md](../experiments/round27/phase2-results.md)。仓库随附精简证据副本（`docs/experiments/round27/evidence/`）；本地完整权重（`phase1-20261205/`、`phase2-20261206/`）可通过独立复算审计与只读绘图脚本直接验证：

```powershell
D:/Users/ld/anaconda3/envs/ece4450j/python.exe -B -m scripts.audit_round27 `
  --runs-dirs outputs/experiments/round27/runs/phase1-20261205 outputs/experiments/round27/runs/phase2-20261206 `
  --eval-dir outputs/experiments/round27/runs/phase2-eval-20261206 `
  --timing-dir outputs/experiments/round27/runs/phase2-timing-20261206 `
  --output outputs/experiments/round27/runs/phase2-audit-new.json

D:/Users/ld/anaconda3/envs/ece4450j/python.exe -B -m scripts.plot_round27 `
  --eval-dir outputs/experiments/round27/runs/phase2-eval-20261206 `
  --timing-dir outputs/experiments/round27/runs/phase2-timing-20261206 `
  --audit outputs/experiments/round27/runs/phase2-audit-20261206.json `
  --output docs/experiments/round27
```

## 3. B3 课程基线与历史对照复现

B3 三成员深度集成基线、固定答案风险对比与成员数扩展分析见 [B3 results](../experiments/b3-ensemble/results.md) 与 [member-scaling](../experiments/b3-ensemble/member-scaling.md)。仓库内轻量成员数分析可直接重跑（需指定新输出目录）：

```powershell
D:/Users/ld/anaconda3/envs/ece4450j/python.exe -m scripts.analyze_b3_member_scaling --bootstrap-repeats 2000 --bootstrap-seed 20261201
```

## 4. 课程成品构建与视觉核查

1. **生成英文配图与病例分析图**（依赖本地 `seed-142` 模型与 CIFAR 数据）：
   `D:/Users/ld/anaconda3/envs/ece4450j/python.exe -B scripts/build_round27_course_assets.py`
2. **构建中文报告类 PDF**（`final-report.pdf`、`ai-use-statement.pdf`、`individual-contributions.pdf`）：
   `.venv/Scripts/python.exe -m scripts.build_course_pdfs --output outputs/course-materials/pdf-20261206 --sources final-report ai-use-statement individual-contributions`
3. **构建并原生渲染英文 PPTX / PDF**：
   `D:/Users/ld/anaconda3/python.exe -B scripts/build_round27_english_presentation.py`
   `D:/Users/ld/anaconda3/python.exe -m scripts.render_presentation_native --input docs/course/deliverables/presentation-final.pptx --output outputs/course-materials/ppt-render-20261206 --slides 16`

## 5. Git 内外材料边界

- **随 Git 交付**：源代码、单元测试、`docs/experiments/round27/` 与 `b3-ensemble/` 报告、精简 JSON/CSV 证据、7 篇核心 arXiv 参考文献 PDF、课程 Markdown 源稿、最终成品（`final-report.pdf`、`ai-use-statement.pdf`、`individual-contributions.pdf`、`presentation-final.pptx`、`presentation.pdf`、`manifest.json`）。
- **仅限本地磁盘**：原始 CIFAR / CIFAR-10-C 数组、PyTorch `.pt` 权重、逐图 logits/特征缓存、计时原始日志与 `outputs/` 审计产物。

## 6. 提交前最后核对

1. 核对 `final-report.pdf`（中文）、`presentation.pdf` / `presentation-final.pptx`（英文）与 `docs/experiments/round27/phase2-results.md` 关键数字完全一致。
2. 确认所有成品在 `docs/course/deliverables/manifest.json` 中的 `sha256`、`bytes`、`pages` 与实际文件吻合。
3. 团队成员亲手补填 [individual-contributions.md](individual-contributions.md) 中“待填写”字段与 [rehearsal-log.md](rehearsal-log.md) 实际计时排练记录。
4. 重跑 `repository check`、`unittest` 与 `git diff --check`，确保提交前仓库无未追踪或脏构建产物。
