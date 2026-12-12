# Round 29 实施与验证记录

2026-12-12，CIFAR 六组 200 轮训练已完成，用户要求先评测已完成模型。依照[补充协议](dataset-evaluation-amendment.md)，新增独立六模型冻结／评测入口，保留原训练绑定源码、配置与 checkpoint；25 项相关检查通过。六份最佳 checkpoint 的带噪 Validation 准确率与损失重放均完全一致，官方 10,000 测试图片与标签逐项对齐；六份测试预测 CSV 运行时与复算准确率一致。[CIFAR 结果](cifar10n-results.md)已生成，Animal 仍缺官方数据、完整 12 次实验未完成。

原[速度优化与两种子续训记录](speed-optimization.md)保留恢复与迁移证据：三方法旧／新数值和恢复、实际 SURE-242 下一完整轮一致性通过，373 项全套测试曾通过。本次不重跑训练；训练源摘要与完成模型保存值仍一致。原训练 summary 的 `test_evaluated=false` 是训练完成时字段，当前测试状态以独立 evaluation 与报告为准。

本次[独立复核](evidence/cifar10n-independent-audit.json)直接读取官方 CIFAR pickle 和 60,000 条 CSV 预测，六模型正确数、混淆矩阵、每类 1,000 张分母、均值、样本标准差及配对 t 区间一致；27 份评测产物摘要通过。CE／SURE／SURE-APR 测试均值分别为 76.615%／82.140%／84.160%，APR 配对均值 +2.02 pp、95% 区间 [−0.013, 4.053] pp，跨零，证据不足。

## 旧版实施记录（保留历史，18 次和三种子预算已被修订）

2026-12-12（北京时间）。代码实现与关键路径验证完成，CIFAR-10N 的 9 次正式训练已启动；完整 18 次训练及统一评测尚未完成。Animal 官方原始数据缺失，未生成该数据集的 prepare 清单或运行模型；不报告新实验测试准确率。

## 已完成的证据

- 官方 CIFAR-10N `CIFAR-10_human.pt` 下载后 SHA-256：`873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310`。原始 50,000 项 `clean_label` 与 torchvision CIFAR10 标签逐项一致；`worse_label` 全量 20,104／50,000 错标，即 40.208%；Train 15,719／38,992，即 40.3134%；Val 1,529／3,901，即 39.1951%。独立读取落盘标签与原始 CIFAR 标签再次复算全量正确。
- 完整训练／测试 60,000 图重新建立精确像素 SHA-256／pHash≤4 连通组，固定 Train 38,992、Val 3,901、官方 Test 10,000 保持组隔离。原始 CIFAR batch、官方标签文件、历史划分和落盘数组均保存来源摘要，重新读取核验通过。
- 最终源码的真实 CIFAR Train 512／Val 128 子集，CE、SURE、SURE-APR 各完成三轮 GPU smoke。SURE 两组从第 2 轮使用 SWA，完整 Train-only BN 重估，SAM 每步四次 BN 更新；三方法同种子主干及三轮样本顺序摘要一致。SURE 和 APR 的连续三轮与第 1 轮保存／恢复后继续的模型、SGD、cosine、SWA、SWALR、CRL、随机状态、选模、训练与验证数值逐项相等（时间不要求相等）。
- batch 128 是首个且最大的候选，冻结通过，无需试 64／32。smoke 峰值 allocated 显存 CE 0.759 GiB、SURE 1.407 GiB、APR 1.407 GiB；这是子集 smoke 的实测值，不能作为完整训练峰值。
- 全套 `python -m unittest discover -s tests`：372 项通过。Round 29 专项 10 项覆盖旧 CIFAR APR 数值兼容、ImageNet 归一化像素等价、相位源带噪标签、官方 binary／图片读入、冲突标签整组划分、CRL／SAM／SWA 与恢复、最早最高选模、完整冻结／报告生成／预测篡改拒绝。报告集成测试使用临时人工 fixture，不能作为实验结果。
- `git diff --check` 通过。正式 `evaluate` 在 Animal 清单缺失时拒绝运行，失败命令／traceback 保存在输出的 `failures/`；截至记录时没有逐图测试预测文件。

## 正式执行与限制

最终执行目录为 `outputs/experiments/round29/run-v4/`，早期 `run-v2`／`run-v3` 及默认目录保留为实施过程试运行记录，源码改动后未沿用其冻结结果。

后台执行命令为：

```powershell
D:/Users/ld/anaconda3/envs/ece4450j/python.exe -u -m scripts.rounds.round29.run_noise_round29 train --dataset cifar10n --output D:/ece4450j-final-project/outputs/experiments/round29/run-v4 --resume
```

启动时 PID `156548`，进程记录 `process.json`； stdout／stderr 为 `training.stdout.log`／`training.stderr.log`。已观察到 `ce-142` 完成完整 38,992 Train／3,901 Val 的第 1 轮并保存 `resume.pt`，实测该轮 13.174 秒。此为训练进度证据，不表示已完成 200 轮或其他种子。后续状态以新鲜日志、checkpoint 与 `summary.json` 为准。进程退出后可用上述命令恢复，尚未启动的组合会正常开始。源码变更会停止并保留上一轮 checkpoint。

短程 step 耗时外推每种子 CE 0.734 小时、SURE 2.532 小时、APR 2.700 小时，CIFAR 九组训练及 SWA-BN 合计约 17.90 GPU 小时。外推没有包含正式验证、checkpoint I/O、启动和热降频；不能当作实际完成用时或完成日期。Animal 未试运行，所以总 18 次 GPU 时间未知。

Animal 官方网页仅指向数据申请表，当前 `data/animal10n/training`／`testing` 无原始文件。取得官方 50,000／5,000 文件后，按[运行入口](../../../scripts/rounds/round29/README.md)在同一 `run-v4` output 做 Animal prepare／smoke／train。18 次正式训练完成后再执行 evaluate／report。不要把短程验证准确率用于比较方法胜负，不因结果删种子，也不要用历史权重替代本轮训练。

当前代码可生成两张主表、逐种子结果、训练曲线、配置／checkpoint 哈希、逐图预测与独立复算记录；这些正式交付件尚未生成。小型审计证据见 [implementation-audit.json](evidence/implementation-audit.json)。
