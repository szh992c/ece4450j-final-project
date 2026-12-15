# 任务变更记录

- GPT-5.2、思考强度 high、harness codex | 2026-12-15 19:43 +08:00 | smoke test：`ece4450j` 环境 `pip check`、repository metadata check、8 项 repository 单元测试与 `verify_course_submission --report-only` 全部通过；过程中发现 `pypdf` 缺失，已在 `requirements.txt` 补充并安装。完整训练/推理 smoke 未跑，因原始数据与 checkpoints 不在当前提交包内。
- GPT-5.2、思考强度 high、harness codex | 2026-12-15 19:37 +08:00 | 按 `IntroML-FinalProject.pdf` 逐项核对 Final submission；修正 `docs/course/README.md` 中残留的旧 22 页/A8 deck 描述，改为当前 19 页 Group 2 deck 与全量证据绑定说明；`git diff --check` 通过。
- GPT-5.2、思考强度 high、harness codex | 2026-12-15 19:33 +08:00 | 将课程交付 PPTX/PDF 替换为 19 页 Group 2 版并修正 A7 排除描述；更新 manifest、课程文档与 `verify_course_submission.py` 的原生表格/图表证据绑定；新增根目录 `REPRODUCE.md` 与 `scripts/build_source_submission.py`，生成 16.65 MB source-code ZIP（不含 CIFAR/CIFAR-10-C 原始数据与模型权重）；`verify_course_submission` 全量与 report-only、repository metadata check、ZIP CRC/哈希及 `git diff --check` 全部通过。
- Antigravity | 2026-12-14 22:37 +08:00 | 去除根目录讲稿 `Defense-script.pdf` 全部口播正文（Slide 01/02/05/12）中的破折号 `—` 并改为更自然的短句/逗号表达，Slide 02 `CIFAR-10-C` 介绍改为口语化 `This dataset is made of corrupted versions of the 10,000 test images, and the labels stay the same.`；共 5 页、正文 `743` 词（纯口播约 `5.72` 分钟），第 1/2/4 页 PNG 渲染确认无异常。

- Antigravity | 2026-12-14 22:23 +08:00 | 更新根目录讲稿 `Defense-script.pdf` 第 1 页 Slide 02：删除重复描述卡车外观的句子，改为在 `CIFAR-10-C` 后简明说明其为 10,000 张官方测试图的受扰版本且标签不变（并同步更新舞台提示）；共 5 页、正文 `727` 词（纯口播约 `5.59` 分钟），第 1 页 PNG 渲染确认无异常。

- Antigravity | 2026-12-14 22:19 +08:00 | 更新根目录讲稿 `Defense-script.pdf` 第 1 页 Slide 01/02：Slide 01 采用简洁金句开场（`A reliable classifier should know when it might be wrong...`），Slide 02 首句显式点明 `Our research question is simple: ...`；共 5 页、正文 `736` 词（纯口播约 `5.66` 分钟），第 1 页 PNG 渲染确认无异常。

- Antigravity | 2026-12-14 22:08 +08:00 | 优化根目录讲稿 `Defense-script.pdf` 第 2 页 Slide 06 交接句为 `Next, Ziheng will walk through how we tested this change and what results we got.`，更好衔接 Slide 07 测试集设计；共 5 页、正文 `729` 词（纯口播约 `5.61` 分钟），第 2 页 PNG 渲染确认无异常。

- Antigravity | 2026-12-14 22:06 +08:00 | 优化根目录讲稿 `Defense-script.pdf` 第 2 页 Slide 05 末句表述，衔接前文 `30/70` 示例说明训练时混合权重在 `0` 到 `1` 间随机采样（`During training, that 30/70 ratio isn’t fixed—each image gets a random weight between zero and one.`）；共 5 页、正文 `719` 词（纯口播约 `5.53` 分钟），第 2 页 PNG 渲染确认无异常。

- Antigravity | 2026-12-14 22:01 +08:00 | 调整根目录讲稿 `Defense-script.pdf` 第 1 页 Slide 01 结尾表述为 `Our goal is to reduce confident errors on corrupted images.`，避免与 Slide 02 重复 `noise or blur`；共 5 页、正文 `710` 词（纯口播约 `5.46` 分钟），第 1 页 PNG 渲染确认无异常。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-14 18:53 +08:00 | 在根目录讲稿 `Defense-script.pdf` 第 2 页 Slide 04 补充 `RegMixup` 混合方式（`taking a weighted average of two images and their labels`）；共 5 页、正文 `708` 词（纯口播约 `5.45` 分钟），第 2 页 PNG 目视检查无重叠或截断。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-14 18:46 +08:00 | 精简根目录讲稿 `Defense-script.pdf` 第 1 页 Slide 01 为单句开场（`0:00–0:10`，16 词），同步调整 Slide 02/03 起始时间（`0:10–1:00`、`1:00–1:42`）；共 5 页、正文 `703` 词（纯口播约 `5.4` 分钟），第 1 页 PNG 目视检查无重叠或截断。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-14 18:36 +08:00 | 在根目录讲稿 `Defense-script.pdf` 第 5 页（Q&A 备答）扩充数据划分说明（`How did you split the data and avoid tuning on the new conditions?`），补全 `64-bit pHash distance ≤ 4`、`1,260` 剔除、`5,847` 预留（`2,926 fit + 2,921 holdout`）、`38,992 / 3,901` 共享划分与 `10,000` 测试原图复用 24 条件；共 5 页、正文 `717` 词，第 5 页 PNG 目视检查无重叠或截断。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-14 18:32 +08:00 | 优化根目录讲稿 `Defense-script.pdf` 第 2 页 Slide 04→05 衔接：在 Slide 04 末尾先点出 `with APR` 呼应画面橙色提示条，在 Slide 05 首句补齐英文全称 `amplitude-phase recombination, or APR` 避免缩写突兀；共 5 页、正文 `717` 词，第 2 页 PNG 目视检查无重叠或截断。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-14 17:29 +08:00 | 调整根目录讲稿 `Defense-script.pdf` 第 1 页 Slide 03 语序：改为先介绍 `SURE`（CVPR 2024 基线、置信度排序 + RegMixup）再说明其在高斯噪声下的局限，同时首句仍点明核心结论；共 5 页、正文 `712` 词，第 1 页 PNG 目视检查无重叠或截断。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-14 17:25 +08:00 | 微调根目录讲稿 `Defense-script.pdf`（5 页，714 词，纯口播约 5.5 分钟、标定 ~6:50 收束）口语化表达：润色 Slide 01/05/08 句式与过渡（`degrades the input`→`get noisy or blurry`、`alters appearance`→`changes how an image looks`，并在 Slide 08 增加 `On the left` / `And on the right` / `So that’s` 指图停顿词，同时保持与 PPT 符号口径一致的 `excludes zero`）；重渲染第 1–3 页 PNG 目视检查无重叠或截断。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-14 17:23 +08:00 | 优化根目录讲稿 `Defense-script.pdf`（5 页，720 词，纯口播约 5.5 分钟、标定 ~6:50 收束）使其更贴合 PPT 画面：缩短 Slide 01 为简明背景开场（`0:00–0:18`），去掉 Slide 01/02 的 `budget` 措辞改为自然的 `keeping 90% of predictions` 并贴合 Slide 02 划分与条件数字，同步修正 Slide 09 移除孤立的“frog”回扣并直接对应画面左右两辆卡车的排名与标签变化；重渲染第 1/3 页 PNG 目视检查无重叠或截断。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-14 16:58 +08:00 | 在根目录讲稿 `Defense-script.pdf` 第 5 页（Q&A 备答）新增 `Why did you choose APR, and how does it help RegMixup?` 英文标准回答并微调第 5 页字号与行距；保持 5 页与正文 `731` 词不变，重新渲染第 5 页 PNG 目视检查无重叠或截断。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-14 16:51 +08:00 | 更新根目录讲稿 `Defense-script.pdf`（5 页，731 词，纯口播约 5.6 分钟、标定 ~6:50 收束，未向 PPT 写回演讲者备注）：重写 Slide 01–11 首句使每页第一句话直接点明本页重点，并在第 5 页补充附录 A1–A7 的中文速查表（标明每个附录页对应的 Q&A 问题）；全部 5 页渲染 PNG 目视核查无乱码、重叠或截断。

- Antigravity (Gemini 4 Hydrogen High) | 2026-12-14 15:39 +08:00 | 修复 `Selective Image Classification under Corruption _ Group2.pptx` Slide 10 图表 `Aux weight = 1.0` 系列残留的原单系列 `c:dPt`（`50% APR` 节点 `64.77%` 误呈橙色）问题：清空两个系列的 `c:dPt` 后仅保留 `Aux weight = 0.5` 在 `50% APR`（最矮柱 `48.33%`）为橙色 `#FF792C`，`Aux weight = 1.0` 全部三柱恢复灰蓝 `#688597`；确认 `ser[0] dPt = 1`、`ser[1] dPt = 0`、PowerPoint COM 溢出警告 `0`，`slide_10_fixed.png` 目视确认仅 `48.33%` 单柱为橙色。

- Antigravity (Gemini 4 Hydrogen High) | 2026-12-14 15:31 +08:00 | 调整 `Selective Image Classification under Corruption _ Group2.pptx` Slide 10 柱状图配色：`Aux weight = 0.5` 改为深蓝 `#05162B`（仅将最低的 `50% APR` `48.33%` 单柱标橙 `#FF792C` 高亮），`Aux weight = 1.0` 改为灰蓝 `#688597`；PowerPoint COM 全 19 页溢出警告 `0`、非空演讲者备注 `0`，Slide 10 渲染图目视核查通过。

- Antigravity (Gemini 4 Hydrogen High) | 2026-12-14 15:20 +08:00 | 恢复 `Selective Image Classification under Corruption _ Group2.pptx` 的 11 处页底细则脚注（Slide 2/5/7/8/10 与附录 A1/A2/A3/A4/A6/A7，Slide 6 保持去底注新版损失结构图）并清空全部 19 页 PPT 演讲者备注（同时移除讲稿脚本对 PPT 备注的写入逻辑）；校验全部 19 页非空备注为 `0`、PowerPoint COM 溢出警告为 `0`，Slide 2/5/8/10 目视核查通过。

- Antigravity (Gemini 4 Hydrogen High) | 2026-12-14 15:15 +08:00 | 去除 `Selective Image Classification under Corruption _ Group2.pptx` 全部 11 处页底灰字注释（Slide 2/5/7/8/10 与附录 A1/A2/A3/A4/A6/A7 底部细则脚注），并微调 Slide 5/7/8/10 纵向留白与柱状图高度；PowerPoint COM 全 19 页溢出警告保持 `0`，7 张调整页目视检查通过。

- Antigravity (Gemini 4 Hydrogen High) | 2026-12-14 15:11 +08:00 | 按方案 A 统一 Slide 4 与 Slide 6 色系语义，并在 Slide 10 补齐辅助权重 `1.0` 对照：将 Slide 4 `RegMixup` 分支由橙色改为 `SURE` 深蓝灰（`#1B3654`），下方加橙色小提示条 `↑ 50% replaced by APR next`；将 Slide 10 柱状图扩展为 `Aux weight = 0.5` vs `1.0` × `0%/50%/100% APR` 六组完整消融对比（高亮 `50% APR, 0.5` 最低 `48.33%`），并完成 PPT 备注与根目录 `Defense-script.pdf`（5 页、718 词）同步覆盖；PowerPoint COM 全 19 页溢出警告 `0`，Slide 4/10 与讲稿第 2/4 页核查通过。

- Antigravity (Gemini 4 Hydrogen High) | 2026-12-14 15:03 +08:00 | 重绘答辩课件 Slide 6（`How APR changes the SURE loss`）为原生矢量损失结构对比图：以 `SURE` 与 `SURE + APR` 上下对齐分块直观展示 `1.0 × L_CE` + `0.5 × L_CRL` 不变及辅助项由 `0.5 × L_RegMixup`（128 样本）50/50 拆分为 `0.25 × L_RegMixup`（64 样本）+ `0.25 × L_APR`（64 样本、保留原标签），并删除页底两行注释文字；PowerPoint COM 全 19 页溢出警告保持 `0`，Slide 6 渲染目视检查通过。

- Antigravity (Gemini 4 Hydrogen High) | 2026-12-14 14:58 +08:00 | 修订根目录答辩课件 `Selective Image Classification under Corruption _ Group2.pptx` 与讲稿 `Defense-script.pdf`：补齐 `Standard ResNet-18` 单前向基线对比（Slide 8 柱状图与 Slide 11 三列对比，不加入 3-model ensemble），为 Slide 3/8/10 全部三张柱状图补全标题，统一全文术语与指标大小写（`Standard ResNet-18`、`SURE`、`SURE + APR`、`Risk@90`、`Elastic transform`），修正表述严谨性并在 Slide 2→3 过渡及 Slide 3 补充 `SURE` 引出说明；开启自动换行并消除全部文本框溢出（PowerPoint COM 实测 19 页溢出警告 0）；同步更新 5 页讲稿与 PPT 备注并标注每页 `[NEXT SLIDE]` 翻页节点（主讲 714 词、预计约 6:50 收束于 7 分钟内），19 页幻灯片与 5 页讲稿 PDF 均已逐页渲染核查。

- Antigravity (Gemini 4) | 2026-12-09 00:48 +08:00 | 强化英文演示文稿中 M2 (`SIRC-Norm`) 深度剖析并将 M3 负消融收拢至附录 A4：更新 `scripts/build_round27_english_presentation.py`（Slide 5/7/9 与 Appendix A1）及配套讲稿 `docs/course/presentation.md`，重导出 `docs/course/deliverables/presentation-final.pptx` 与 `presentation.pdf`（18 页）并同步 `manifest.json`；逐页目视与文本框边界检查（0 溢出）、`verify_course_submission`、`repository check --metadata-only` 与 `git diff --check` 全部通过。

- Antigravity (Gemini 4 Hydrogen High) | 2026-12-08 22:44 +08:00 | 按“问题与协议→基线与 SURE 架构→RegMixup 高斯瓶颈→M1 Clean-APR + M2 SIRC-Norm 改进→主结果（历史+盲测）与 2×2 消融→真实图片案例→GPU 效率→局限与审计→Q&A 方法总览页”重构 `scripts/build_round27_english_presentation.py`（11 页主线 + 7 页隐藏 Q&A 附录）与完整英文讲稿（`docs/course/presentation.md` 及内嵌 Presenter Notes），新增高清矢量架构图 `docs/course/assets/r27-sure-architecture-en.png` 与样本谱混合对比图 `docs/course/assets/r27-regmixup-vs-apr-en.png`（`scripts/build_round27_course_assets.py`），重导出并逐页目视检查 `deliverables/presentation-final.pptx` 与 `deliverables/presentation.pdf`（18 页）且同步 `manifest.json` 与 `rehearsal-log.md`；`verify_course_submission`、`repository check --metadata-only` 与 `git diff --check` 全部通过。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-08 01:48 +08:00 | 新增 Round 28 无重训练正交后验消融与 `SURE+`（arXiv:2603.03903）机制对照（`src/round28_posthoc.py`、`scripts/eval_round28.py`、`scripts/audit_round28.py`、`docs/experiments/round28/`），并在 `.gitignore` 放行 Round 14 划分与 15 个主线配置等 19 个小体积复现元数据文件；增量更新 `README.md`、`docs/course/final-report.md`、`presentation-final.pptx`（新增隐藏附录 A7 第 18 页）、`deliverables`（`final-report.pdf` 10 页、`presentation.pdf` 18 页）与 `verify_course_submission.py`。5 种子 GPU 评估（750 行）与零信任复算审计（`0.0` 最大指标差）、单元测试、交付清单校验及 `repository check --metadata-only` 全部通过。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-07 23:10 +08:00 | 在根目录 `README.md` 表 1 与 `docs/course/final-report.md` Table 2 补齐 5 种子 `原版 SURE + SIRC-Norm` 消融行构成完整 `2×2` 对照，重编译 `final-report.pdf`（9 页）并更新 `manifest.json`；`verify_course_submission` 与 `git diff --check` 通过。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-07 22:52 +08:00 | 在根目录 `README.md` 的 `数据与评价方式` 与 B3 基线小节明确区分早期 B3（`40,000 / 6,000 / 4,000`）与 Round 16–27 五种子主线（`38,992 / 3,901` pHash 近重复隔离划分）以及历史诊断基准 vs 盲测集定位；`git diff --check` 通过。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-07 21:14 +08:00 | 填写并确认 `docs/course/individual-contributions.md` 与 `docs/course/ai-use-statement.md`（明确林铎负责数据划分/基线/方法/5种子实验/GPU计时/盲测评估，邵子恒负责实验复现/代码核对/零信任独立审计，工具清单仅含 OpenAI Codex 与 Antigravity，2026-12-07 双方确认）；重编译 `individual-contributions.pdf`（4 页）与 `ai-use-statement.pdf`（2 页）并同步 `manifest.json`；`verify_course_submission`、`repository check --metadata-only` 与 `git diff --check` 全部通过。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-07 20:59 +08:00 | 在根目录 `README.md` 补充“严格一次性独立盲测（12 未曝光 CIFAR-10-C 条件，5 种子均值）”主表、配对检验与盲测对比图，并在 `README.md` 与 `docs/course/final-report.md`（重编译 `final-report.pdf`、同步 `manifest.json`）明确核心指标优先级与三张核心图表定位；`verify_course_submission`、`repository check --metadata-only` 与 `git diff --check` 全部通过。

- Antigravity (Gemini 4 Hydrogen Medium) | 2026-12-07 20:31 +08:00 | 完成 Round 27 零重训单次独立盲测验证（Confirmatory Single-Shot Evaluation）：完善 `scripts/download_cifar10c.py` 与 `tests/test_download_cifar10c.py` 并拉取 4 类零历史曝光 CIFAR-10-C 切片（`shot_noise`、`defocus_blur`、`frost`、`elastic_transform` × sev 1/3/5，13 文件至 `data/cifar10-c-blind`）；新增 `scripts/eval_blind_round27.py` 与 `scripts/audit_blind_round27.py` 复用 25 份冻结 5 种子权重及 Clean Val SIRC-Norm 门控完成单次前向评估与零信任独立复算审计（`sure_apr + SIRC-Norm` 盲测 12 条件 Acc `80.511%`、AUROC `0.88937`、`risk@90` `15.097%`，相对原 SURE `−2.231 pp`、3 成员 Ensemble `−4.723 pp`；360 行全量复算 `max_diff = 0.0`）；更新 `scripts/plot_round27.py`、`docs/experiments/round27/blind-evaluation-results.md`、`phase2-results.md`、`docs/project-status.md`、英文 `final-report.md`/PDF（8 页）、英文 17 页 PPTX/PDF（11 主讲 + 6 附录，原生渲染核查无重叠）及 `verify_course_submission.py`/`manifest.json`；15 项单元测试、`verify_course_submission`、`repository check --metadata-only` 与 `git diff --check` 全部通过。

- GPT-6、思考强度未提供、harness codex | 2026-12-07 14:54 +08:00 | 复核收尾条件，更新英文贡献／AI确认表及PDF、排练模板、复现依赖清单与状态，新增轻量核验入口（docs/course、docs/project-status.md、scripts）；455行指标及8份成品摘要、独立目录轻量核验、196,575条计时复算、8项Round27测试、依赖／元数据／链接／渲染检查通过。未重跑训练或完整迁移复现，成员填写及Canvas／扩展范围确认待补。

- GPT-6、思考强度未提供、harness codex | 2026-12-06 19:34 +08:00 | 核对课程任务书与 Round 27 进度，将课程报告、基线检查点、AI 声明、贡献表和复现入口定为英文，修订并重导出演示（`docs/course/`、`scripts/`）；通过成品页数、哈希、链接及渲染核查，独立复算 196,575 条计时记录，8 项 Round 27 测试和仓库元数据检查通过。未重跑训练，Canvas 状态待核验。

- Antigravity | 2026-12-06 18:27 +08:00 | 完成 Step 2 课程最终报告与英文演示文稿交付：新增 `scripts/build_round27_course_assets.py` 生成英文机制图、SURE 瓶颈诊断图及 seed-142 真实样例分析图；重写 `docs/course/final-report.md`（中文，6 页）及 `ai-use-statement.md`（1 页）、`individual-contributions.md`（1 页，保留人工“待填写”留白）、`reproduction-checklist.md`、`docs/course/README.md` 与 `deliverables/README.md` 并构建更新 PDF；新增 `scripts/build_round27_english_presentation.py` 与 `docs/course/presentation.md` 构建 16:9 英文原生 `presentation-final.pptx` / `presentation.pdf`（11 主讲 + 5 隐藏 QA 附录），16 页 PNG 渲染检查无重叠/裁切并更新 `deliverables/manifest.json` 与 `scripts/README.md`。

- Antigravity | 2026-12-06 16:16 +08:00 | 完成 Step 1 仓库与文献整理：移除早期无关论文 `1910.04851v2.pdf` 及临时 `.licenses/`，补全 `SURE`/`APR`/`SIRC`/`MSP`/`Deep Ensembles`/`Friendly-SAM`/`LookSAM` 7 篇核心 arXiv 原文并更新 `docs/references/README.md`；新增 `scripts/plot_round27.py` 导出 `docs/experiments/round27/evidence/` 轻量表与两幅对比图并更新 `phase2-results.md`、`round27/README.md`；归档 `phase0-sirc-20261205` 与旧 `tmp/` 产物并收拢 `README.md`、`docs/experiments/README.md`、`src/README.md`、`scripts/README.md`；355 项 `unittest` 沙箱内通过 354 项（`test_experiment_migration.py` 的 Windows Junction 测试单独运行 6 项全部通过），`scripts.repository check --metadata-only`（835 条登记/47 份报告）与 `git diff --check` 通过。

- Antigravity | 2026-12-06 15:46 +08:00 | 完成 Round 27 Phase 2（5 种子 `sure_apr` 全量评估、CPU-to-CPU GPU 计时与独立全量审计）：修复 `scripts/audit_round27.py` 中 `cudnn.allow_tf32` 校验口径、相对路径解析与 CPU 输入归一化对齐；新增 `docs/experiments/round27/phase2-results.md` 与独立指标说明 `docs/guides/metrics.md`，同步更新 `README.md`、`docs/README.md`、`docs/experiments/README.md` 与 `docs/project-status.md`。独立审计 `phase2-audit-20261206.json` 通过（195 行指标与 196,575 条计时最大误差均为 0.0），`tests/test_round27.py` 与 `tests/test_repository.py` 16 项测试及 `scripts.repository check --metadata-only`（835 条登记/47 份报告）均通过。

- GPT-6、思考强度未提供、harness codex | 2026-12-03 17:35 +08:00 | 完成 Round 26 可调非对称排序：新增 α=0.25 同图 pair 与原始 CRL 损失、训练/评价入口、8 项测试、协议/结果/README，并同步导航与状态；10 次训练后两条 α=0.25 路线均未过继续门槛，全套 347 项测试通过，15 个封存阶段登记核验通过。

- GPT-6、思考强度未提供、harness codex | 2026-12-03 13:12 +08:00 | 在 README 增加 SURE 改进指标与开销总览，覆盖 Round 18–24；核对报告原值、本地链接和 git diff 格式，未运行训练。

- GPT-6、思考强度未提供、harness codex | 2026-12-02 23:08 +08:00 | 推送前修正 README 错误转移解释，明确净变化要求固定错误标签和相同接受数量；git diff 格式检查通过。
- GPT-6、思考强度未提供、harness codex | 2026-12-02 23:06 +08:00 | 扩充 README 指标解释，加入分类、识错、校准、拒答、成本和区间的计算示例与适用范围；检查链接和 Markdown diff，未运行训练。
- GPT-6、思考强度未提供、harness codex | 2026-12-02 23:04 +08:00 | 更新 README 指标说明，补充分类、识错、校准、拒答和成本指标方向及比较条件；核对本地链接与 diff 格式，未运行训练。
- GPT-6、思考强度未提供、harness codex | 2026-12-02 22:59 +08:00 | 扩充 README 主实验设置与方法解读，覆盖可靠性模型、B3 集成、SURE、early-exit 和 Looped CNN；核对实验报告、原命令及链接，git diff 检查通过，未运行训练。
- GPT-6、思考强度未提供、harness codex | 2026-12-02 22:54 +08:00 | 更新根目录 README 的仓库结构、Round 导航和运行示例，核对本地链接与示例帮助命令通过。
- GPT-6、思考强度未提供、harness codex | 2026-12-02 22:50 +08:00 | 按 Round 01–25 整理代码导航及兼容命令入口（scripts/rounds、README）；原源码和历史路径保留，339 项测试、登记元数据、链接与入口语法检查通过，Round 25 帮助命令通过。
- GPT-6、思考强度未提供、harness codex | 2026-12-02 21:13 +08:00 | 整理 B3 课程交付材料：重写 final report 为三成员集成/固定答案/成员扩展主线，更新 AI 声明、贡献证据菜单、复现清单、排练模板、成品 README、演示 README、三份 PDF 与成品/演示 manifest；Poppler 页数和渲染检查通过，仓库 metadata check 与 339 项测试通过。
- GPT-6、思考强度未提供、harness codex | 2026-12-02 20:20 +08:00 | 更新当前中文课件与课程副本：封面日期改为 2026-12-02，第 9／16 页加入 Round 24 GPU 成本区间并修正来源与布局；PowerPoint 导出 16 页 PDF，第 9／16 页渲染检查通过。
- GPT-6、思考强度未提供、harness codex | 2026-12-02 19:55 +08:00 | 补测 Round 24 固定答案评分真实 GPU 成本：新增成本模块、运行入口、2 项测试、成本报告/图表，同步 README、状态与登记；类别逐图一致，CE 时延 +2.664 ms，全套 339 项测试通过，登记保留 819 行并新增 1 行。
- GPT-6、思考强度未提供、harness codex | 2026-12-02 19:00 +08:00 | 完成 Round 25 Looped CNN 结构探索：新增三结构模型/训练/冻结头/评价/计时流水线、5 项测试、协议、结果与图表，同步导航和项目状态；6 次训练后 B−A 门槛未通过，全套 337 项测试通过，20 个 manifest 登记核验通过并标注首次错误运行。

- GPT-6、思考强度未提供、harness codex | 2026-12-02 17:29 +08:00 | 更新课程演示与双语演示入口：新增 current-method-zh-20261202.pptx/PDF，同步 course deliverables、README 与课程演示说明，并替换 16 页讲者备注；PowerPoint 只读渲染 16 页通过，仓库登记 metadata check 通过。
- GPT-6、思考强度未提供、harness codex | 2026-12-02 16:56 +08:00 | 重构首页、文档与实验导航，新增登记元数据检查，归档 Round 23／24 的 12 个未完成试跑并修正 Round 21／24 统计口径；332 项测试通过，799 条登记、5 份 manifest 和 36 个归档文件核验通过。
- GPT-6、思考强度未提供、harness codex | 2026-12-02 16:45 +08:00 | 完成 Round 24 固定答案外部评分诊断：新增 src/round24_fixed_scores.py、分析入口、4 项测试、协议/结果/README 与登记凭证，同步索引和状态文档；v9 78 行指标独立复算最大差 0，CE 评分通过拒答门槛，全套 330 项测试通过，登记新增 3 行并保留 796 行。
- GPT-6、思考强度未提供、harness codex | 2026-12-01 17:45 +08:00 | 完成 B3 固定答案成员数扩展：新增 scripts/analyze_b3_member_scaling.py、测试、结果报告、指标/图表与登记凭证，同步索引和状态文档；复现 seed42 高置信拦截 23→599，全套 313 项测试通过，登记新增 3 行并保留 773 行。
- GPT-6、思考强度未提供、harness codex | 2026-12-01 16:21 +08:00 | 完成第21轮 C40 early-exit 收尾发布：新增 src/early_exit_round21.py、运行入口、测试、协议/结果/README 及登记凭证，并同步索引与状态文档；预设门槛因真实 batch1 未加速失败。目标 4 项、全套 309 项测试通过，产物登记新增 1 行并保留 772 行。
- GPT-6、思考强度未提供、harness codex | 2026-11-13 18:42 +08:00 | 初始化常见 GitHub 仓库结构：新增 docs/、src/、tests/、scripts/ 及 .gitkeep，补充 README.md 与通用 .gitignore；已检查目录占位文件可被 Git 跟踪及 diff 格式，未运行测试（尚无代码和测试配置）。
- gpt-6.1-sol、思考强度未提供、harness codex | 2026-11-13 19:02 +08:00 | 按批准的两轮审计整理 docs/project-plan.md（V4.1），明确加权增强对照、基线、评估与拒答协议及复现要求，更新 README.md 入口；文档格式与本地链接检查通过，未运行模型训练或实验。
- gpt-6.1-sol、思考强度未提供、harness codex | 2026-11-13 19:13 +08:00 | 新增 requirements.txt 固定直接依赖，README.md 补充 Conda、CUDA/CPU 安装与环境检查，同步项目计划依赖说明；pip dry-run 解析、已有环境 pip check、CUDA 矩阵计算及文档检查通过，未安装缺失依赖或运行训练。
- gpt-6.1-sol、思考强度未提供、harness codex | 2026-11-13 19:53 +08:00 | 新增 src/ 分类器训练与固定分层划分、tests/ 基础测试及 docs/smoke-test.md，更新 README 和忽略规则，修正本机 Torchvision CUDA 构建；真实 CIFAR-10 GPU 试跑及模型重载通过，5 项测试与 pip check 通过，未进行正式训练或测试集评估。
- GPT-6、思考强度未提供、harness codex | 2026-11-14 15:49 +08:00 | 启动 ResNet-18 正式训练，保存 outputs/train-20261114-154340-749171/ 配置、权重、环境快照及临时防睡眠辅助程序，新增 docs/classifier-training.md 并更新 README 与项目进度；5 项测试、pip check、CUDA、前三轮及权重加载检查通过，按用户要求后台继续 200 轮，尚无最终结果。
- GPT-6、思考强度未提供、harness codex | 2026-11-14 19:33 +08:00 | 核查已有可靠性方法作为基线的必要性：新增 docs/research/reliability-baselines.md，记录 MSP、Margin、DOCTOR、Entropy 与可选 ConfidNet 的依据及执行建议；原始来源、5 个本地链接和文档格式检查通过，未运行模型实验，未修改正式实验方案。
- GPT-6、思考强度未提供、harness codex | 2026-11-14 19:53 +08:00 | 实现并运行 MSP、Margin、DOCTOR、Entropy 的 Validation 基线：新增 src/ 评估入口与指标、tests/、docs/validation-baselines.md，保存 outputs/validation-baselines-20261114-194944-904381/ 并同步进度；4,000 张准确率 95.50%，Margin AUROC 0.930876，11 项测试、缓存逐字节复算、模型冻结及文档图表检查通过，未运行 RM 或最终测试。
- GPT-6、思考强度未提供、harness codex | 2026-11-14 20:09 +08:00 | 双轴审查代码与结果可靠性：新增 scripts/audit_validation_baselines.py、docs/reviews/validation-baselines-review.md，补充结果报告及 10,000 次配对 bootstrap 产物；发现缓存回放完整性 P2 缺陷（未修改生产代码），原始 logits 重推理、独立指标复算、11 项测试及区间核验通过，未运行 RM 或最终测试。
- GPT-6、思考强度未提供、harness codex | 2026-11-14 20:28 +08:00 | 修复缓存回放 P2 缺陷：新增 src/validation_cache.py，更新评估入口、回归测试与文档，校验完整数据及来源摘要并区分推理／回放证据，保留旧产物并生成新缓存；17 项测试、真实回放、双轴复核通过，全部预测／指标／CSV 及 10,000 次 bootstrap 与原结果一致。
- GPT-6、思考强度未提供、harness codex | 2026-11-14 20:55 +08:00 | 准备 6,000 张 Reliability Train 四特征及正确性标签：新增提取／缓存代码与测试、docs/reliability-train-data.md，保存逐图 CSV、原始 logits／池化向量及 55 条 trajectory 事件并同步进度；5,704 正确、296 错误，21 项测试、冻结／缓存／轨迹及独立特征复算通过，未拟合标准化器或训练 RM。
- GPT-6、思考强度未提供、harness codex | 2026-11-14 21:41 +08:00 | 完成 RM-Clean MVP 与去 Norm 消融：新增训练／评估代码、tests/、docs/rm-clean-mvp.md，保存共享 scaler、两个模型、Validation 记录及配对区间，记录轻中度增强方案；28 项测试和双轴复核通过，四／三特征 AUROC 为 0.932187／0.932260，10,000 次 bootstrap 可复算，未训练增强 RM 或运行最终测试。
- GPT-6、思考强度未提供、harness codex | 2026-11-14 23:38 +08:00 | 根据现有数据诊断小幅收益瓶颈：新增 scripts/diagnose_reliability.py、回归测试及两份开发报告，更新 README／计划，修复分段下载重试并补齐 12 个受扰条件；37 项测试、pip check、双轴复核与真实复算通过，定位 Norm 迁移和特征冗余，主模型／阈值未变，最终测试未运行。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 00:36 +08:00 | 按计划冻结协议并完成两个最终实验：新增 src/ 最终数据／协议／评估／绘图／Demo、tests/ 和 docs/final-experiments.md，更新 README／计划／诊断，保存 13 万预测、三张核心图及六类案例；50 项测试、双轴复核、独立指标与 640 张重推理通过，增强主指标未改善且 Norm 瓶颈得到支持，模型／阈值未调整，课程材料待整理。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 12:02 +08:00 | 续接课程交付收尾：新增 scripts/replay_submission.py 与 docs/course/README.md，完善打包／忽略规则和进度入口，生成课程材料及完整复现 ZIP；50 项测试、pip check、双轴复核、材料数据核对及 13 万预测逐字节回放通过，18 次 CPU Demo 类别／决定一致，严格概率一致性检查未通过（最大差 0.000442），未重复逐页看图。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 12:39 +08:00 | 续接原型／kNN 第一轮：修正 scripts/run_geometry_round1.py、补充测试，新增独立回放脚本与结果报告并更新 README，保存正式实验及审计产物；55 项测试、依赖检查、双轴复核、8,000 条评分与两域各 2,000 次 bootstrap 回放通过，原型有小幅增益、kNN 无额外收益，初次沙箱读取失败已授权重跑。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 13:59 +08:00 | 完成 A–D 四组实验：新增 src/round2_reliability.py、运行／独立审计脚本、测试及第二轮方案／报告，更新 README 并保存四个 LR 与结果；60 项测试、依赖检查、两域各 2,000 次 bootstrap 回放和 1,920 次重推理通过，分类器未重训，C 在模拟增强域减少 33 个接受错误。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 14:54 +08:00 | 完成 C 增强训练、固定阈值迁移及 CIFAR-10.1 独立验证：新增第三轮实现／运行／审计／测试和方案／报告，更新 README，保存模型与结果并修复审计历史缓存校验；66 项测试、依赖检查、四域各 2,000 次 bootstrap 回放、1,920 次重推理及双轴复核通过，增强训练无稳定额外收益，正式主模型未替换。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 15:42 +08:00 | 完成错误诊断、嵌套 CV 树融合、独立 ResNet-20 辅助训练及 CIFAR-10.2 验证：新增第四轮 src／scripts／tests 与方案／报告，更新 README，保存模型、图表及完整产物，补齐来源／纳入审计和下载回退；71 项测试、依赖检查、CV 外层重拟合、完整 bootstrap 回放与 1,792 次重推理通过，Aux-LR 干净排序略增但主要拒答指标未改善，正式主模型未替换。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 15:58 +08:00 | 核查置信度头及同类工作：新增 docs/research/confidence-heads-and-related-work.md，记录 ConfidNet、联合拒答训练、统一复评及冻结特征头适配建议；原论文／补充材料／作者代码交叉核对、研究复核及本地链接检查通过，未修改模型、未运行新实验或测试。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 16:40 +08:00 | 整理目录与进度：重组 README，新增 docs/ 指南／进度／46 项产物登记及源码导航，将 3 篇论文归入 references、4 个失败运行和 3 份临时缓存归档至 outputs/_archive；10 项移动摘要、382 个链接、32 组产物 manifest、冻结来源及 147 个受保护文件校验通过，未重训或重跑测试。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 17:45 +08:00 | 完成第五轮完整表示头对照：新增 confidence_heads、运行／审计／图表脚本和测试，保存三个家族×三个 seed、嵌套 CV 与六条件结果，更新方案／报告／进度及 53 项目录登记；78 项测试、45 个外层头重载、三次训练复现、完整 bootstrap 和来源检查通过，risk@90 未超越 C-LR，主分类器未重训。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 21:02 +08:00 | 续接 ConfidNet 核验与 baseline 适配：新增原版核验／训练／比较／审计／图表脚本，完成 500＋20 轮和六条件对照，新增第六轮报告并更新进度、文献补注与 65 项目录登记；82 项测试、模型／bootstrap 回放、5 组正式产物及 321 个链接校验通过，PIL 像素和原文 risk@90 差异如实保留。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 21:35 +08:00 | 根据数据分析 RM 改进空间：新增 diagnose_rm_improvements.py、诊断报告及图表／模型产物，完成错误余量、互补性和两种固定特征方案五折诊断，更新进度与 67 项登记；15 个外层模型重载、独立指标／抽样、来源及 258 个链接核验通过，未重跑全套测试，新模型未做外部评估或替换主模型。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 22:39 +08:00 | 编写第七轮计划：新增 docs/experiments/round7-plan.md，规定逐变换 RM、难例拒答目标、ConfidNet 融合的顺序、分组嵌套验证、预算及未用样本确认，更新首页／进度／文档与实验导航；5 份文档的 147 个本地链接、格式及 diff 检查通过，未启动训练、下载确认集或运行单元测试。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 22:53 +08:00 | 将 baseline 比较工程化：在 docs/experiments/round7-plan.md 补充自动处理率、每千张漏错／接管、固定阈值及统一延迟／吞吐／显存测量口径，保持主指标与门槛；既有计数换算、2 个本地链接及格式检查通过，未运行训练、性能测量或单元测试。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 23:16 +08:00 | 补齐 RM 成本对照：新增 benchmark_reliability_cost.py、独立审计及成本报告，完成四方法三轮计时，更新计划／导航与 71 项登记；2,640 次统计复算、评分／冻结／26 份来源、3 组 manifest 和 279 个链接检查通过，早期 smoke 层级错误修复后通过，未重训或重跑全套测试。
- GPT-6、思考强度未提供、harness codex | 2026-11-15 23:47 +08:00 | 核查早期 RM 成本与文献重合：新增 benchmark_rm_variants_cost.py 及研究报告，补测八方法并核验六篇原文，更新计划贡献边界／导航与 74 项登记；5,280 次统计回放、评分／23 份来源、4 组新旧 manifest 和 304 个链接通过，未重训或重跑全套测试。
- GPT-6、思考强度未提供、harness codex | 2026-11-16 00:17 +08:00 | 取消 C 多次变换后续路线并研究提前退出：新增低成本 RM 原文研究与第七轮修订计划，更新首页／进度／文档和实验导航；八项原文及关键代码核查、主干 MAC 复算与 178 个本地链接通过，旧计划摘要未变，未训练出口或运行新性能／单元测试。

- gpt-6.1-sol、思考强度未提供、harness codex | 2026-11-16 01:09 +08:00 | 增补全局报告可靠性规则：更新 C:/Users/ld/.codex/AGENTS.md，要求代码审查、trajectory／来源校验与独立复算支撑报告并披露失败和不确定性；UTF-8 回读、规则唯一性及原有章节保留检查通过。

- gpt-6.1-sol、思考强度未提供、harness codex | 2026-11-16 01:17 +08:00 | 读取批准计划并准备作者核验源码：新增 third_party/sdn/upstream/ 与 UPSTREAM.json，固定 SDN 提交和许可证；下载／SHA-256核验通过，初始中断前未运行训练。
- gpt-6.1-sol、思考强度未提供、harness codex | 2026-11-16 01:17 +08:00 | 续接并完成第七轮：新增 early_exit、门控／评估／独立审计脚本和测试，保存六头、冻结策略、28,380次正式计时、逐图预测及一次性确认，更新方案／报告／导航／89项登记；92项测试、pip check、来源／冻结／trajectory、完整配对bootstrap及374个本地链接通过，新增确认M退化0.178pp超限，保留Demo。

- gpt-6.1-sol、思考强度未提供、harness codex | 2026-11-16T01:29+08:00 | 解释第七轮结果并复核口径：修正 round7-results.md、报告生成器及分析产物中的90%覆盖／10%接管表述，限定对MSP的速度优势为平均延迟；原始预测、计时／区间和错误增量拆分核验通过，报告manifest与语法检查通过，未重跑模型或测试。

- gpt-6-astra、思考强度未提供、harness codex | 2026-11-16 11:07 +08:00 | 根据早退增量收益重拟计划：新增 docs/experiments/round8-cost-first-plan.md，明确公平成本对照、两版等价优化、固定路由质量／过拟合诊断及停止门槛，更新首页／进度／导航；182 个本地链接、32 项原始计时统计复算及格式检查通过，初次校验脚本的中文编码问题已修正，未启动实验或运行单元测试。

- gpt-6.1-sol、思考强度未提供、harness codex | 2026-11-16 11:58 +08:00 | 执行第八轮成本优先计划：新增等价推理／配对计时模块、运行／诊断／审计／图表脚本及测试，保存独立产物并更新报告／进度／导航与90项登记；99项测试、pip check、208,800次计时及全部bootstrap／288,000条质量／36张校准表复算通过，保留CSV与GPU预处理失败，历史加速10.13%未达门槛，Demo未升级。

- gpt-6.1-sol、思考强度未提供、harness codex | 2026-11-16 12:33 +08:00 | 完整确认指标并解释 early-stop：新增补充核验／独立审计脚本、10项测试及指标／评审报告，补齐RM-Clean、接管／检错／校准／长尾与成本分解，更新导航及96项登记；109项测试、依赖检查、208,800条计时与全部旧bootstrap、320,000条指标、80组评分、311链接及双轴评审通过，保留失败与开发数值差异，无新训练／独立测试。

- gpt-6.1-sol、思考强度 xhigh、harness codex | 2026-11-16 16:35 +08:00 | 恢复上一会话并完成提前识错优化计划：新增 docs/experiments/round9-early-error-plan.md，更新首页／进度／双索引，明确错误标签、同预算早拒、分组验证与条件成本门槛；3组共415项产物摘要、错误计数／MAC独立复算、200个本地链接和文档格式检查通过，未实施新模型或运行测试。

- gpt-6.1-sol、思考强度 xhigh、harness codex | 2026-11-16 18:02 +08:00 | 按第九轮计划实现并执行有界提前识错：新增early_error核心／eager、运行／独立审计／分析及测试，完成11次LR与四个Policy策略，保存失败／源码／轨迹并更新报告导航及104项登记；147测试、pip check、双轴问题修复复核、53项产物／12,000条决定独立重算与415链接通过，Policy未达0.20pp，Check／性能未执行。

- GPT-6、思考强度未提供、harness codex | 2026-11-16 19:08 +08:00 | 整理本地目录：归档32个旧运行及15个独有解包验证文件，删除748个重复／缓存文件释放1.04GiB，更新导航、105项登记与整理记录；2771个保留文件、274个移动文件、91份manifest、正式协议、两个ZIP及732个链接核验通过，未重训或重跑单元测试。

- GPT-6、思考强度未提供、harness codex | 2026-11-17 01:19 +08:00 | 核查其他剪枝与拒答质量路线：新增 docs/research/pruning-and-selective-quality.md，比较六种方法的原理／重训／适配边界并更新四个导航；原论文与固定作者代码、两项独立复核、228个本地链接及442项冻结产物摘要通过，未训练新候选或运行测试。

- GPT-6、思考强度未提供、harness codex | 2026-11-17 14:01 +08:00 | 对齐B3课程要求与当前进度：新增docs/course/b3-requirements-and-progress.md，更新课程元数据／报告／AI声明／讲稿、导航及课件生成文案，修复重复JSON键并注明旧成品未同步；104行指标与宏平均／风险分母、两ZIP摘要、182链接、语法／格式及两项复核通过，未训练、重跑模型测试或生成成品。

- anyrouter/gpt-6.1-sol、思考强度 xhigh、harness codex | 2026-11-18 16:26 +08:00 | 续接B3交付：同步当前成品审计，更新课程／进度／实验导航及123项登记，生成新ZIP与独立解包记录（outputs/course-delivery-20261117/）；162测试证据、成品审计和候选两套回放通过，正式包验证另见package-summary.json／package-replay-audit.json，未重训或新增图片推理。

- anyrouter/gpt-6.1-sol、思考强度 xhigh、harness codex | 2026-11-18 17:14 +08:00 | 核对一页Proposal并整理目录：归档326文件、清理1,437个重复／缓存文件（1.505 GiB），新增cleanup-20261118.md及交付目录入口，更新导航／123项登记和30项恢复映射；Proposal为A4一页，537项保护摘要及归档文件核验通过，成员分工待补，未重跑模型测试。

- GPT-6、思考强度未提供、harness codex | 2026-11-18 19:46 +08:00 | 改写通俗英文一页Proposal并填写两人署名：更新docs/course/源稿与元数据、7份PDF／PPTX及生成工具，复制展示图表／结果表并完善Git忽略规则；Proposal实测A4一页，162测试、pip check、35张渲染与材料审计通过，实际贡献／人工排练待补。

- GPT-6、思考强度未提供、harness codex | 2026-11-18 19:58 +08:00 | 继续整理文件夹：归档1,029个旧构建／工具／包文件，删除136个核对一致的副本／下载／字节码缓存（175.82 MiB），新增folders.md与cleanup-20261118-evening.md并补24项恢复映射；1,029个归档文件和2,673个保护文件SHA-256一致，正式模型目录未移动，未重跑模型测试。

- GPT-6、思考强度未提供、harness codex | 2026-11-18 20:19 +08:00 | 整理GitHub上传范围与用户执行命令：更新github.md、inventory.md／runs.json及课程／目录说明，补24项恢复映射并修正尚未生成的新ZIP路径；272个候选文件无数据／模型／ZIP，197个当前链接、归档映射、git diff --check与add dry-run通过，未实际暂存／提交／推送。

- GPT-6、思考强度未提供、harness codex | 2026-11-18 21:58 +08:00 | 具体解释当前结果并可视化：新增results-explained.md、两张解释图及复算JSON，制作可切换条件／保留比例的交互图并更新文档入口；65组保存预测独立复算585字段、540条计时一致，静态图检查、42组图配置与交互状态检查通过，未重训、图片推理或新抽bootstrap。

- anyrouter/gpt-6.1-sol、思考强度xhigh、harness codex | 2026-11-19 01:38 +08:00 | 按第十轮计划实现并执行跨层统一评分：新增cross_layer／CINIC模块、运行／审计／分析／计时入口、测试及结果评审，更新导航与132项登记并保留失败证据；24相关／186完整测试、pip check、145,784指标字段及24,000基线分数复算、540链接与35保护摘要通过，Fit未过线，后续确认／计时未执行。

- anyrouter/gpt-6.1-sol、思考强度xhigh、harness codex | 2026-11-19 12:36 +08:00 | 安装ppt-master技能：使用skill-installer将hugohe3/ppt-master的v6.10.0技能包安装到C:/Users/ld/.codex/skills/ppt-master；SKILL.md与上游blob一致、入口文件及官方完整性检查通过，未运行PPT生成或安装可选依赖。

- GPT-6、思考强度未提供、harness codex | 2026-11-19 16:46 +08:00 | 实施第十一轮并按实验实体分组：迁移177实体／2384文件，新增路径适配、六阶段CLI、独立审计／来源失败核验、源码快照及报告图表（docs/experiments、outputs/experiments、src、scripts、tests），保留原132登记／98映射，现144登记／279映射；203测试、pip check、两套各13万回放、24LR／336000特征／2000次Check bootstrap、2957案例与1315链接核验通过，Fit／Policy／Check通过但CINIC灰度输入失败停止，无独立评分／计时、未升级Demo或课程包。

- GPT-6、思考强度未提供、harness codex | 2026-11-19 19:37 +08:00 | 继续测试冻结R1：新增round12确认／证据核验／成本／报告与14行为测试，保存独立分组产物及源码修订并更新152项索引；69,373原图主版及44复验过线，217测试、pip check、2,000bootstrap／125,280计时／49,267案例像素及1,377链接核验通过，保留144登记／279映射与6ZIP、全部失败和来源限制，无新训练／LR拟合，Demo及课程包未升级。

- GPT-6、思考强度未提供、harness codex | 2026-11-19 21:25 +08:00 | 结束新增实验并发布GitHub：新增publication三轮展示报告／43份证据图表副本及来源校验脚本，更新导航／上传说明、冻结换行与迁移快照白名单并排除.deja，新增4项发布测试；最终检出221测试、pip check、71摘要副本／121公开链接／4015路径映射及双轴复核通过，当前代码文档提交上传，保留模型／数据／ZIP本地，Demo和课程包未升级。

- GPT-6、思考强度未提供、harness codex | 2026-11-20 12:43 +08:00 | 准备当前方法的中英文演示PPT：新增docs/presentations/current-method-20261120/briefing.md及outputs/presentations/current_method_zh_20261120来源归档／目标建议；8份源字节及风险／区间／成本倍率复算通过，确认页缺Flask转聊天待第一阶段确认，PPTX生成和渲染尚未执行。

- GPT-6、思考强度未提供、harness codex | 2026-11-20 13:05 +08:00 | 继续中英文演示策划：新增solution.md的8页主讲／3页备份与三种视觉方案，更新briefing.md并归档B3报告／案例索引；11组双语页序、420秒计划、4组指标、11链接与3案例摘要／决定核验通过，第二阶段待确认，PPTX及渲染未执行。

- GPT-6、思考强度未提供、harness codex | 2026-11-20 15:26 +08:00 | 按A制作当前方法双语演示：新增docs/presentations/current-method-20261120两版可编辑PPTX／11页PDF／讲者备注／精简稿／预览与摘要清单，保留制作工程并更新导航；22页PowerPoint渲染、186数值单元、图表工作簿／备注／案例及46摘要绑定／162链接核验通过，8旧课程成品字节不变；工具venv全环境依赖检查有继承冲突，原实验环境通过，未重评实验／推送，人工排练未执行。

- GPT-6、思考强度未提供、harness codex | 2026-11-20 17:34 +08:00 | 区分我们与baseline指标：修改双语课件SVG及原生表格的行底色／字重／配色，主版43青色加粗、44复验单列、baseline灰蓝，更新PPTX／PDF；318表格单元样式及原指标核验通过，初版字节保留。

- GPT-6、思考强度未提供、harness codex | 2026-11-20 17:34 +08:00 | 加入提升幅度Δ：补双语风险／排序／成本差值行列、M相对降幅和讲稿备注，新增comparison-deltas.json并更新清单／说明；214数值单元、原始精度复算、48摘要绑定及163链接核验通过，无新推理或bootstrap。

- GPT-6、思考强度未提供、harness codex | 2026-11-20 17:34 +08:00 | 适当增加图标与可视化：准备trending-down／trending-up图标并用于风险／成本／收尾，强化方法与baseline视觉区分，更新双语预览；SVG最终无阻塞项、22页PowerPoint渲染及图标嵌入通过，保留低分辨率案例建议。

- GPT-6、思考强度未提供、harness codex | 2026-11-20 17:34 +08:00 | 补充演示图表：第6页新增可编辑风险Δ水平柱图、第7页强化成本柱图，更新导出／复核工具及双语PPTX／11页PDF／预览；14图值、两类坐标、4图表／工作簿及备注／隐藏页核验通过，119初版快照与18保护资产字节一致，未重评实验或推送。

- GPT-6、思考强度未提供、harness codex | 2026-11-20 22:49 +08:00 | 续接round13：启动confirm来源／质量独立复算并保存验证日志（outputs/experiments/round13/audits/）；237项完整测试出现3项临时路径／目录链接失败，确认审计当时仍在运行，正式计时未执行。

- GPT-6、思考强度未提供、harness codex | 2026-11-21 01:03 +08:00 | 完成round13续跑：确认／三池成本独立复算、修复封存与凭证边界，新增报告／图表／161登记并更新双语PPTX及源图PDF（scripts、src、tests、docs、outputs/experiments/round13）；243测试、pip check、250,560计时／决定重放、原152登记／279映射／6ZIP及1,577来源解析链接通过，保留失败；隔离规格复核及PowerPoint原生渲染因服务额度／权限未完成。

- GPT-6、思考强度未提供、harness codex | 2026-11-21 13:32 +08:00 | 核对baseline收益并上传GitHub：新增round13公开报告／23份小型证据副本，更新入口、上传说明与摘要换行规则，提交累积代码／报告／双语课件；本次4发布测试、pip check、66副本／49课件来源摘要／147公开链接及整数指标复算通过，181源码与历史243测试绑定一致，无新评分或计时。

- GPT-6、思考强度未提供、harness codex | 2026-11-21 15:00 +08:00 | 盘点方法、重复实验与数据泄露：新增只读audit_data_leakage.py、中文审计／23份绑定证据，更新入口／数据状态及摘要换行规则；74,000原图／CINIC两阶段完整来源、模型／路由和历史敏感性复算、41已有测试／381链接通过，发现跨集合近重复及正式RM旧留出训练重叠，保留失败，无新训练／模型图片推理／计时／bootstrap，未提交或推送。

- GPT-6、思考强度未提供、harness codex | 2026-11-21 15:00 +08:00 | 写入全局可靠性与运行前核验要求：向C:/Users/ld/.codex/AGENTS.md追加关键bug／实际实验设置与pipeline核验、复用必要测试并避免细枝末节大量test case；写后逐字回读一致、原有三节保留，新节唯一，本需求未新增测试。

- GPT-6、思考强度未提供、harness codex | 2026-11-22 13:39 +08:00 | 完成第十四轮固定五组pipeline与STL确认：新增十五成员训练、分组隔离、拟合封存、评分／统计／成本、独立审计、曲线与归档证据（src/round14_*、scripts、docs/experiments/round14）；3000epoch、254测试／依赖、六阶段审计、22,337,590分数／2,200,000风险／2,088,000成本请求及真实权重重放通过，主收益两域达标、完整R1质量保持未通过；保留睡眠／慢请求和原成本精度失败，补充高精度审计通过，隔离子agent评审未完成。

- GPT-6、思考强度未提供、harness codex | 2026-11-22 14:33 +08:00 | GitHub发布前管理整理仓库：更新根／文档／源码／脚本导航与维护指南，原生移动206文件、保留失败及三份恢复映射，新增仓库／Git对象核验入口和217项登记（docs、scripts、outputs/experiments/round14）；122封存源码、206移动文件、21泄露副本、1958链接／完成态复现及首次暂存101来源副本／529公开链接通过，无删除或新实验，代码／文档／小型证据按原授权发布。

- GPT-6、思考强度未提供、harness codex | 2026-11-22 15:43 +08:00 | 发布前继续管理仓库并评估early-exit：精简README／文档与实验导航、归档9份旧入口、删除3902个可再生字节码74.01MiB，新增清理脚本与历史复核证据（docs/experiments/shared/history、docs/research）；122封存源码／217登记／279映射及完成态CLI、原8万预测／4策略复算通过，未运行新实验或整套模型测试，首次导航失败3文件保留。；Git对象／1815链接及新增来源摘要核验通过，准备发布维护补充。

- GPT-6、思考强度未提供、harness codex | 2026-11-22 19:48 +08:00 | 修改presentation PPT／PDF：同步第十四轮双语12页与课程入口、五组／STL／成本异常／early-exit、讲稿和摘要，新增制作／原生渲染／复核脚本并保留29旧文件（docs/presentations、docs/course、scripts）；24页PowerPoint及PDF／Poppler、178数值／16图值／24统计、122封存源码／76绑定／1835链接核验通过，其他6课程PDF未变，无新实验；人工排练及完整工具依赖检查未运行。

- GPT-6、思考强度未提供、harness codex | 2026-11-24 01:12 +08:00 | 重构双语PPT／PDF：正式命名风险引导的按需辅助错误检测，11＋5页六部分教学、本轮全量错误分析／真实病例、讲稿／课程同步与43文件归档（docs/presentations、docs/course、scripts）；32页PowerPoint／Poppler、154数值／36图值／24统计、8,037,590接受复算、122封存源／1,874链接及课程副本核验通过，无新实验；人工排练未执行。

- GPT-6、思考强度未提供、harness codex | 2026-11-25 11:06 +08:00 | 完成第十五轮辅助差异化与按需纠错：新增独立训练／门控／评分／统计／成本及交付入口、中文指标比较／四图、238项登记和发布版本兼容／链接修正，代码／文档／小型证据普通提交推送GitHub（src、scripts、tests、docs/experiments/round15）；10次训练2000epoch、267测试、原始预测／统计／1032000成本请求、122封存源兼容、6899文件双遍SHA-256及28副本／752链接通过，远端提交一致、正式进程退出；纠错与单图成本通过、质量未达标保留现行方案，旧版本／链接失败保留，隔离子agent评审未完成。

- GPT-6、思考强度未提供、harness codex | 2026-11-25 19:09 +08:00 | 调研简历呈现与效果优先方法：新增现有结果归因、一手文献比较及后续实验建议（docs/research）；60份预测结果与来源摘要复核、论文关键表核查；未运行新实验或重算区间。

- GPT-6、思考强度未提供、harness codex | 2026-11-25 19:18 +08:00 | 整理目录导航与研究索引，归档四份旧导航快照（README、docs、outputs）；四份摘要、122份正式源码、144份归档、455条登记与2074条链接核验通过，未移动实验产物或运行模型测试。

- GPT-6、思考强度未提供、harness codex | 2026-11-26 15:21 +08:00 | 实施第十六轮 SURE 筛选：续训 seed 142，补齐串行调度、逐图复算、成本、统计及报告入口（scripts、src、docs/experiments/round16）；两组参照 1,071,984 次接受事件及 274 项测试通过，正式筛选仍在运行。

- GPT-6、思考强度未提供、harness codex | 2026-11-27 09:41 +08:00 | 继续并完成 SURE 五种子训练及历史比较，新增复核导出入口、结果索引和三份证据表（scripts/report_sure_round16.py、docs/experiments/round16、outputs/experiments/round16）；77 组逐图评价、15 组区间、30,960 次推理计时与 274 项测试通过。

- GPT-6、思考强度未提供、harness codex | 2026-11-27 09:42 +08:00 | 上传 GitHub：提交第十六轮代码、报告、紧凑证据及已有研究导航更新；远端基线核对一致，模型、数据和逐图预测遵循忽略规则保留本地。

- GPT-6、思考强度未提供、harness codex | 2026-11-27 09:44 +08:00 | 更新项目首页：加入第十六轮五种子结果、区间、准确率、受扰表现和成本，并明确历史实验范围（README.md）；首页链接及12项五种子平均值核对通过。

- GPT-6、思考强度未提供、harness codex | 2026-11-27 09:46 +08:00 | 上传 GitHub：提交并推送第十六轮 README 更新及变更记录；远端基线一致，暂存差异检查通过。

- GPT-6、思考强度未提供、harness codex | 2026-11-27 14:34 +08:00 | 重构仓库管理与上传准备：新增统一实验列表／路径核验／原子追加登记入口及7项回归，补齐第十六轮213阶段登记、状态与源码／脚本导航（scripts/repository.py、tests/test_repository.py、README、docs、outputs/README）；281测试、213 manifest、668登记、279映射、122历史源码、2137链接及三份证据表逐字节核对通过，重复登记新增0，隔离审查工具失败改为本地审查，原链接失败保留。

- GPT-6、思考强度未提供、harness codex | 2026-11-29 00:08 +08:00 | 调研 SURE 组合改进，新增先例核查、配对排序／选择性风险候选与诊断复算片段，更新研究索引（docs/research）。45份NPZ／15阶段40万预测、两seed后处理、28表值／26链接及配对损失梯度核验通过，候选训练待执行，隔离文献工具启动失败。

- GPT-6、思考强度未提供、harness codex | 2026-11-29 10:50 +08:00 | 完成第十七轮 SURE 两seed八组消融，新增训练／评价／审计／统计／成本入口、结果与绑定证据并更新导航和83阶段登记（src、scripts、tests、docs/experiments/round17、README）；16次训练960epoch、294＋2测试／依赖、逐图风险／区间及24,768计时请求重放核验通过，组合准确率与排序增量门槛未通过，保留负结果及初版报告失败，隔离审查工具失败后完成本地审查。

- GPT-6、思考强度未提供、harness codex | 2026-11-29 15:00 +08:00 | 按 B3 指标增加高置信错误数，新增 ECE15／AUROC 复算、干扰强度图和完整风险曲线，更新首页与导航（src/b3_metrics.py、scripts/report_b3_metrics.py、tests/test_b3_metrics.py、docs/experiments/round16/b3、round17/b3）；392 行指标／5,847,592 次预测、298＋2 测试／依赖及来源绑定通过，修正图例裁切并保留初版，隔离审查工具失败后完成本地审查。

- GPT-6、思考强度未提供、harness codex | 2026-11-29 15:24 +08:00 | 核对当前效果并上传 GitHub，提交第十七轮代码／B3 指标／负结果及已有文档定位修正，补充课程待办并保护证据字节（src、scripts、tests、docs、README、.gitattributes）。298＋2 测试／依赖、83＋213 阶段、1030 输入／27 证据副本／2301 链接核验通过，远端提交与本地一致。

- GPT-6、思考强度未提供、harness codex | 2026-11-29 15:29 +08:00 | 明确 SURE 为文献 baseline，记录已有模块、项目组合设计与算法归属（README.md、docs/README.md、docs/experiments、docs/project-status.md、docs/research）；原绑定报告与数字保留，来源及导航核对通过。

- GPT-6、思考强度未提供、harness codex | 2026-11-29 15:32 +08:00 | 修正将 C25-A 定为最终主方法的过早结论，记录其有限收益、组合退步及仅排序待完整验证（README.md、docs/project-status.md、实验与研究入口）；准确率差及区间逐表核对、2301 链接通过，最终主方法待验证。

- gpt-6.2-sol、思考强度未提供、harness codex | 2026-11-29 16:51 +08:00 | 完成两种子 SURE 冻结特征错误预测头预实验（scripts/run_sure_head_round18.py、src/sure_head_*、docs/experiments/round18），未通过扩展门槛；逐图独立复算、64 份关键产物重跑一致、298 项测试及登记核验通过。

- gpt-6.2-sol、思考强度未提供、harness codex | 2026-11-29 17:01 +08:00 | 整理第十八轮 GitHub 发布入口（README.md、docs/experiments/round18/README.md、.gitattributes）；暂存报告与源码摘要、公开链接及登记增量核验通过。

- gpt-6.2-sol、思考强度未提供、harness codex | 2026-11-29 17:44 +08:00 | 实现第十九轮三种 SURE 改法及双阈值评估（scripts/run_sure_round19.py、src/round19_*、src/sure_round19.py、docs/experiments/round19）；301 项测试、真实冒烟、基线重放与两种子去 CRL 训练核验通过，其余矩阵运行中。

- gpt-6.2-sol、思考强度未提供、harness codex | 2026-11-29 19:43 +08:00 | 恢复并完成第十九轮 8 次训练、评价、统计与报告，四组改法均未通过扩展门槛；新增轮次结果文档、状态导航及 15 阶段登记（docs/experiments/round19、docs/experiments、docs/project-status、runs.json）；301 项测试、15 manifest 与登记、5 份结果副本哈希核验通过。

- GPT-6、思考强度未提供、harness codex | 2026-12-01 13:45 +08:00 | 新增 B3 固定单模型答案的集成评分对照（scripts/analyze_b3_fixed_answer.py、README.md、docs/experiments）；受扰 risk@90 降 0.7225 pp，高置信错误新拦 583/新放 7；A/C 封存指标零差复算、301 项测试与登记核验通过。

- GPT-6、思考强度未提供、harness codex | 2026-12-01 15:11 +08:00 | 完成第二十轮轻量 early-exit 协议、报告、导航与运行登记（src/early_exit_light*、scripts/run_early_exit_light_round20.py、docs/experiments/round20、runs.json）；v14/v16 manifest、报告副本哈希与 305 项测试核验通过，保留门槛未通过。

- gpt-6.1-terra、思考强度未提供、harness codex | 2026-12-02 00:40 +08:00 | 新增 B3 固定答案评分对照及重抽边界测试（scripts/analyze_b3_score_variants.py、tests/test_b3_score_variants.py、docs/experiments/b3-ensemble/score-variants-preliminary.md）；316 项测试及逐图接受数复算通过，图表、案例和登记待完成。


- gpt-6.1-terra、思考强度未提供、harness codex | 2026-12-02 09:23 +08:00 | 完成 B3 评分对照图表、案例、逐图独立审计与运行登记（scripts、docs/experiments/b3-ensemble、runs.json）；316 项测试通过，195 组评分及接受集合复算通过，登记产物哈希核验通过。

- gpt-6.1-terra、思考强度未提供、harness codex | 2026-12-02 09:35 +08:00 | 实现第 22 轮单向排序损失与训练变体隔离（src/sure_round22.py、src/sure_extensions.py、src/round17_training.py、tests/test_sure_round22.py）；4 项专项和 320 项全套测试通过，旧版代码完成一组真实图三轮冒烟，正式实验及恢复核验待完成。

- gpt-6.1-terra、思考强度未提供、harness codex | 2026-12-02 12:02 +08:00 | 继续第 22 轮：补充错误／正确端梯度诊断、恢复核验、训练与评价入口和协议文档（src、scripts、docs/experiments/round22、tests）；真实图片恢复逐项一致、322 项测试通过，六组正式训练进行中。

- gpt-6.1-terra、思考强度未提供、harness codex | 2026-12-02 14:13 +08:00 | 继续第 22 轮训练，补充报告中高置信事件计数口径（scripts/report_sure_round22.py）；训练进行中，报告生成待最终核验。

- GPT-6、思考强度未提供、harness codex | 2026-12-02 14:49 +08:00 | 完成 Round 22 单向排序训练、评价、报告、文档导航与登记（docs/experiments/round22、runs.json）；322 项测试通过，12 个阶段登记核验通过，预设工程门槛未通过。

- GPT-6、思考强度未提供、harness codex | 2026-12-02 15:12 +08:00 | 新增 Round 22 训练与推理实际开销测量（scripts/measure_sure_round22_cost.py、docs/experiments/round22/cost.md）；修复配对区间归一并从原始计时恢复，323 项测试通过，正式产物 manifest 核验通过。

- GPT-6、思考强度未提供、harness codex | 2026-12-02 16:18 +08:00 | 实现 Round 23 新增扰动收尾实验与官方分片扩展下载（scripts/run_sure_round23.py、src/sure_round23.py、docs/experiments/round23）；完成四组八权重评价与计时，326 项测试通过，v9 manifest 核验通过，保留门槛均未通过。

- GPT-6、思考强度未提供、harness codex | 2026-12-09 22:38 +08:00 | 按 presentation rubric 压缩并用 humanizer 润色 718 词讲稿，同步备注及主讲页、修正评测归因和问答（docs/course、scripts）；18 页原生渲染、结构字体图表与提交检查通过，未实测排练用时。

- GPT-6、思考强度未提供、harness codex | 2026-12-09 22:38 +08:00 | 按补充要求保留第 3 页 SURE 架构图及第 5 页真实增强对比和改进流程图，调整指图口播（presentation.md、PPTX/PDF、构建脚本）；图像存在、备注同步及最终 PDF 18 页检查通过。

- GPT-6、思考强度未提供、harness codex | 2026-12-09 22:51 +08:00 | 为第 7 页 Variant 列标注 Baseline、M2 only、M1 only、M1+M2，同步构建脚本、PPTX/PDF 和 manifest；原生渲染及提交检查通过，数值与全部备注未变，其余 17 页像素一致。

- GPT-6、思考强度未提供、harness codex | 2026-12-09 22:56 +08:00 | 按要求将此前 presentation 修改及相关文档、构建脚本纳入 Git 提交并上传 GitHub（docs/course、scripts）；提交前语法、交付件摘要及保存数据复算检查通过，未重跑模型评估。

- GPT-6、思考强度未提供、harness codex | 2026-12-10 00:58 +08:00 | 第 4 页加入真实干净／Gaussian Noise 3 卡车对照及错误预测，同步 724 词讲稿、备注、PPTX/PDF、来源清单与提取脚本（docs/course、scripts）；像素与五种子准确率复算、18 页原生渲染和提交检查通过，其余 17 页像素一致，未实测排练用时。

- GPT-6、思考强度未提供、harness codex | 2026-12-10 01:17 +08:00 | 第 4 页加入 RegMixup 像素／软标签混合与 Gaussian 扰动三图对照，同步构建、来源、问答及 711 词讲稿（docs/course、scripts）；混合公式及舍入复算、备注、18 页原生渲染和提交检查通过，其余 17 页像素一致，因果机制仍为假设，未实测排练。

- GPT-6、思考强度未提供、harness codex | 2026-12-11 22:34 +08:00 | 补充 SURE／Clean-APR 损失、CRL 与 SAM／SWA 边界及 Animal-10N／Food-101N 未验证范围，同步 717 词讲稿、PPTX/PDF、构建脚本、清单与排练提示（docs/course、scripts）；18 页原生渲染及提交检查通过，11 页备注一致、其余 14 页像素一致，未额外训练或评测、未实测排练。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 00:59 +08:00 | 实现 Round 29 Animal-10N／CIFAR-10N 标签噪声五阶段入口、通用 APR、作者 VGG、恢复与冻结报告（src、scripts/rounds/round29、docs/experiments/round29）；372 项测试、真实 CIFAR 三轮 GPU 与恢复核验通过，CIFAR 九组正式训练已启动，Animal 缺数据，18 次训练及评测未完成。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 09:53 +08:00 | 优化 Round 29 GPU 缓存、轮末统计与等价 SAM，改为 142／242 并验证迁移续训（src、scripts/rounds/round29、docs/experiments/round29）；373 项测试、三方法精确恢复及真实完整轮一致性通过，吞吐实测提高 13.27%，两种子队列已恢复，Animal 仍缺数据、统一评测未完成。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 10:31 +08:00 | 审查 Round 27 并新增 APR 比例与辅助权重六格预实验计划（docs/experiments/round27/apr-ratio-aux-weight-pilot.md）；五种子划分、曲线、选轮、权重与验证正确数核对一致，导出 logits 复算 CE 最大差约 6.02e-7 待同路径核验，矩阵与预算复算通过，未训练或新增官方评测。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 10:36 +08:00 | 按 Q1A、Q2A 更新 Round 27 消融计划（docs/experiments/round27/apr-ratio-aux-weight-pilot.md），明确 Gaussian 开发集筛选与正式 8 次按条件扩至 12 次；两档运行量及 12 处链接核对通过，未改源码、未训练或评测。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 10:45 +08:00 | 将 Round 27 课程消融改为种子 142、六组各 40 轮，保留两档 SURE 对照并取消扩训（docs/experiments/round27/apr-ratio-aux-weight-pilot.md）；历史五种子曲线、约 3.13 小时外推、矩阵和链接复核通过，未改源码、未训练或新增官方评测。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 17:43 +08:00 | 按要求先完成 CIFAR 六模型冻结、官方测试、逐图复算与报告，新增独立评测／审计及补充协议（src、scripts/rounds/round29、tests、docs/experiments/round29）；修复测试缺失导入后 25 项检查、60,000 预测复核、27 产物哈希及文档链接通过，APR 均值增益 +2.02 pp、配对区间跨零，Animal 未完成。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 18:15 +08:00 | 将 CIFAR-10N 六模型结果写入英文报告 Appendix A 与隐藏 PPT A8，同步 PDF、讲稿、清单和复现构建（docs/course、scripts）；修正核验器备注关系定位后，统计复算、19 页原生渲染、16 页像素一致、98 处链接与提交检查通过，配对区间跨零，未训练或重跑模型评测。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 18:22 +08:00 | 按要求上传 GitHub，整理 Round 29 与课程附录发布，改为 Git 历史提取旧课件并保留证据原始字节（docs/guides、docs/course、.gitattributes）；25 项测试、交付统计、旧课件及暂存证据字节、链接检查通过。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 23:39 +08:00 | 等待 GitHub b551012 后实现并完成 Round 27 APR 比例／权重六组各 40 轮实验，保留修正前试跑，新增入口、测试、结果与精简证据（src/round27_ablation.py、scripts/rounds/round27、tests、docs/experiments/round27）；378 项测试、GPU 跨进程恢复、六组配对与最佳权重／logits 独立复算通过，B 的 Gaussian risk@90 最低，训练验证实测 4.963 小时，未扩训或官方测试。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 21:25 +08:00 | 在 PPT 第 2／8 页及隐藏 A9 增加 CIFAR-10-C 官方图片、24 条件分组和错误案例，同步 715 词讲稿、PDF、构建与清单（docs/course、scripts）；20 页原生渲染、13 图像素、16 页一致、94 处链接及提交检查通过，保留概率微差，未训练或新增模型评测。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 21:42 +08:00 | 重写 PPT 第 2 页 RQ 并明确 CIFAR-10 训练／干净 Val 选模标定、CIFAR-10-C 仅测试，同步讲稿、PDF、构建与核验（docs/course、scripts）；修复重复构建残留后，20 页原生渲染、其余 19 页像素／XML 一致、提交及 77 处链接检查通过，未训练或新增模型评测。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 21:46 +08:00 | 按授权整理 GitHub 课件发布范围，更新上传说明并显式暂存 RQ、CIFAR 训练／测试说明、官方图片及 PPT/PDF（docs/course、docs/guides/github.md、scripts）；30 个暂存文件、8 份交付哈希、13 图来源及 113 处链接核验通过，排除正在执行的 Round 27 消融改动，按授权提交推送。

- GPT-6、思考强度未提供、harness codex | 2026-12-12 23:57 +08:00 | 将 APR 六组短程结果加入隐藏 PPT A10，补充英文备注、问答和中文答辩提示，同步 21 页 PDF、清单、复现与构建核验（docs/course、scripts）；21 页 PowerPoint 渲染、原 20 页 XML／备注／图片一致、指标计数复算、JS 重建与 88 处链接检查通过，单种子结果不证明全预算最优，未重训或运行模型评测。

- GPT-6、思考强度未提供、harness codex | 2026-12-13 01:07 +08:00 | 重载主实验 25 份冻结权重复测五种子关键指标，保存逐图产物、ECE 分箱与独立差值审计，并加入隐藏 A11、同步 PPT／PDF、文档及复现核验（scripts、tests、docs/experiments/round27、docs/course）；750 行指标、11,250 行分箱、5,250 项原记录差值、3 项核心测试及 22 页交付检查通过，原 21 页保持一致，3 项阈值计数微差已追溯并保留，未重训、新盲测或重新计时。

- GPT-6、思考强度未提供、harness codex | 2026-12-13 01:11 +08:00 | 按授权整理并上传 APR 六组短程实验、主实验重测及 A10／A11 课件，补充发布说明、Round 27／28 字节属性并恢复 10 份旧证据原字节（docs/guides/github.md、.gitattributes、docs/experiments）；修复暂存导出发现的历史换行哈希失败后，12 项相关测试、22 页独立交付及暂存摘要核验通过，数据／权重／逐图预测留本地，正常提交推送至 main。
- GPT-6、思考强度未提供、harness codex | 2026-12-13 01:25 +08:00 | 演示聚焦 M1：更新 docs/course 下 PPT、PDF、清单和讲稿，主图改用 M1 单独结果，消融说明 M2 收益和代价；复核五种子摘要、PowerPoint 导出 22 页及隐藏页通过。
- GPT-6、思考强度未提供、harness codex | 2026-12-13 01:30 +08:00 | 更新 README.md 的 M1 主结果、M2 消融和补充实验，按课程评分表审阅演示稿；主表 24 个数值与原始摘要一致，本地链接目标存在，未实测排练。
- GPT-6、思考强度未提供、harness codex | 2026-12-13 01:42 +08:00 | 以 SURE 为唯一主基线，更新 README.md、PPT、PDF、清单和讲稿，重做 APR 示意、比例消融及 MSP 案例，补充论文归属；核对逐图排名、区间、链接、备注及原生导出 22 页，未实测口播。
- GPT-6、思考强度未提供、harness codex | 2026-12-13 11:22 +08:00 | 在第 2 页训练与选模标题注明 CIFAR-10，更新 PPT、PDF 和交付清单；原生导出 22 页，标题单行完整，其余文本一致。
- GPT-6、思考强度未提供、harness codex | 2026-12-13 11:24 +08:00 | 在第 3、5 页添加可编辑的 SURE 与 M1 对照架构图，同步 PPT、PDF、讲稿、备注和清单；原生导出 22 页，检查两页预览与隐藏页设置，其余页文本一致。
- GPT-6、思考强度未提供、harness codex | 2026-12-13 11:28 +08:00 | 第 3、5 页补全 SURE 与 M1 架构分支、样本数及可编辑损失公式，更新 PPT、PDF、讲稿、备注和清单；核对训练代码与配置、原生导出 22 页、讲稿备注及预览，其余页文本一致。
- GPT-6、思考强度未提供、harness codex | 2026-12-13 11:41 +08:00 | 统一 APR 命名，重绘第 5 页真实频谱及问答图表，CIFAR-10N 仅留附录，同步 PPT、PDF、讲稿、README 与清单；双路径复核重建，原生导出 22 页，检查预览、数值、隐藏页、命名、备注与链接。
- GPT-6、思考强度未提供、harness codex | 2026-12-13 11:49 +08:00 | 按要求整理并提交 APR 演示材料至 GitHub（README.md、docs/course）；暂存版 PPT、PDF 文件摘要、22 页及隐藏设置核验通过。
- GPT-6、思考强度未提供、harness codex | 2026-12-14 00:13 +08:00 | 新增英文版 README.en.md 并与中文 README 互链，删除重复研究问题行；两个版本本地链接核验通过，未运行测试。
- GPT-6、思考强度未提供、harness codex | 2026-12-15 19:05 +08:00 | 按 Group 2 PPT 核查并重写英文报告，区分 Development/New，更新分工、AI 声明、引用、曲线与清单（docs/course、scripts）；12 页及报告专项核验通过，未重训，整包校验仍因仓库 PPT A8 格式失败。

- GPT-6、思考强度未提供、harness codex | 2026-12-15 19:33 +08:00 | 将课程交付替换为 19 页 Group 2 PPT/PDF，更新核验器、交付清单和复现文档，新增源码提交打包脚本与 REPRODUCE.md（docs/course、scripts、requirements.txt）；整包检查、解压源码包检查及环境 smoke test 通过，未重训模型。

- GPT-6、思考强度未提供、harness codex | 2026-12-15 19:54 +08:00 | 对照课程要求审查 submission 与 final report，修正训练排除规则与表格断词并重建 final-report.pdf，补齐 pypdf/reportlab 依赖、CIFAR-10N 准备命令、交付页数说明和当前 19 页演示排练清单（docs/course、scripts、REPRODUCE.md、requirements.txt）；源码包补入 Round 28 证据与渲染回执后重建，仓库内及解压 ZIP 的报告／整包检查均通过；成员姓名占位符与更新版团队确认仍需人工完成。

- GPT-6、思考强度未提供、harness codex | 2026-12-15 21:28 +08:00 | 按答辩反馈新增五种子冻结模型 APR 机制诊断与 Uniform／Truncated Normal／Beta alpha 分布 40 轮消融，发现两种替代分布均未改善固定 Gaussian Validation risk@90（Uniform 最低），同步 13 页英文报告、Table 14、AI 声明、贡献记录、复现文档、检查脚本及交付清单（src、scripts、tests、docs/experiments/round27、docs/course、REPRODUCE.md）；18 项相关测试、仓库与解压源码包的报告／整包检查通过，重建 779 文件源码包，未访问官方测试集。

- GPT-6、思考强度未提供、harness codex | 2026-12-15 21:33 +08:00 | 整理可直接提交的定稿目录 `outputs/course-materials/ECE4450J_Group2_Final_Submission/` 与同名 ZIP：顶层放置报告、AI 声明、贡献记录、19 页演示文件、复现指南和清单，内含解压源码与紧凑证据并排除数据集与权重；解压 ZIP 后完整提交检查通过。
