# Round 27 APR 六格实验执行记录

2026-12-12 按[六组计划](apr-ratio-aux-weight-pilot.md)执行；六组各 40 轮已于 23:37 完成，[结果与证据](apr-ablation-results.md)。先等待另一个会话提交，确认 GitHub `main` 与本地均为 `b551012e67d8354fe037a6e19efd8165f79141b0`，且工作树干净、Round 29 原队列进程已退出后开始实现。

正式运行根：`outputs/experiments/round27/runs/apr-ablation-v1-20261212-final/`。固定 A–F、种子 142、六组各 40 轮，A → F 串行，不扩训、不评官方测试。入口及恢复命令见[执行说明](../../../scripts/rounds/round27/README.md)。`protocol.json`、`inputs/` 保存协议、源码、环境、原始训练划分与标签和固定 Gaussian Validation；`process.json` 保存实际进程号，逐轮进度见 `training.stdout.log`，错误见 `training.stderr.log`。

已核验：修正后的 378 项仓库测试通过；六格 128／80 样本损失及梯度独立复算通过；APR 相位与标签、空分支、随机流和 CRL 本地索引检查通过。GPU 冒烟包含 A/C 真实批次及 B 三轮 SWA 边界，第 2 轮后跨进程恢复与连续三轮的所有恢复状态、最佳模型及 logits 完全一致，排除轮耗时字段。正式运行每轮原子保存恢复状态，六组全程 online，沿用 200 轮 cosine 的前 40 轮。

原目录 `outputs/experiments/round27/runs/apr-ablation-v1-20261212/` 保留第一次冒烟及 A 组两轮试跑。复查发现整套入口可能把自身 Python CUDA 进程误判为占用者，且恢复需核对实际环境版本；停止该试跑后修正，重新检查并建立 `-final` 独立运行。原目录 `superseded.json` 记录原因，原权重、曲线与恢复文件全部保留，不参与正式比较。

当前完成状态、最终指标及差值须以 `pilot/<ID>/seed-142/` 原始产物和 `analysis/audit.json` 为依据。计划、进程创建记录、旧试跑和冒烟均不构成六组实验完成证据。只有六组各 40 轮、严格重载、指标复算及初始化／逐轮顺序／增强配对通过后，才发布完整结果。

最终核验：六组均 12,200 个 SGD 步、48,800 次训练前向；合计 240 轮、73,200 步和 292,800 次训练前向。最佳轮为 A/B/C/D/E/F = 40/40/36/36/36/26。初始化及 40 轮顺序、常规增强配对通过，全部 online、SWA 平均次数为零。六份权重独立读取后与选择轮、摘要和导出 logits 一致，正确数及 float64 CE 复算通过。正式进程正常退出，错误日志为空，未扩训、未访问官方测试。
