# Round 27 APR 比例与辅助权重课程消融

[冻结计划](../../../docs/experiments/round27/apr-ratio-aux-weight-pilot.md) · [训练实现](../../../src/round27_ablation.py) · [关键检查](../../../tests/test_round27_ablation.py)

固定种子 142，A → B → C → D → E → F 串行各 40 轮。每个权重档含完整 RegMixup 的 SURE 对照；从相同初始化重训，排序、常规增强及辅助随机量独立配对。只使用原 Train 和 Validation，选轮按干净 Validation 首次最大正确数。Gaussian 固定视图仅在严格重载后评一次，不选轮，不接入官方测试、历史 Phase 1／2 或扩训。

在仓库根目录及已安装 CUDA PyTorch 的环境运行：

```powershell
python -m unittest tests.test_round27_ablation tests.test_sure_training tests.test_round27 -q
python -u -m scripts.rounds.round27.run_apr_ablation --output outputs/experiments/round27/runs/apr-ablation-v1-20261212-final --stage all
```

`all` 先保存协议、独立随机流派生表、源码快照、划分与标签及固定 Gaussian 视图，再进行 A/C 真批检查与 B 三轮含 SWA 的独立冒烟。B 同时进行第 2 轮后重启恢复，核对完整状态和 logits。通过后才开始六组正式训练，最后从保存的 logits 复算指标、审核配对并生成结果。

中断后在完整轮末恢复同一配置，源码和输入摘要必须不变：

```powershell
python -u -m scripts.rounds.round27.run_apr_ablation --output outputs/experiments/round27/runs/apr-ablation-v1-20261212-final --stage all --resume
```

也可分别运行 `--stage prepare`、`smoke`、`train` 和 `report`。新实验目录拒绝覆盖；完成组不得重训，显式 `--resume` 跳过完成组并恢复未完成组。每轮原子保存 `resume.pt`，完整状态包括 SGD、SWA、CRL 及全部随机流。只有含当前源码摘要的冒烟通过凭证才允许正式训练。首次 GPU 步骤前检查 Round 29 原队列 PID 和现有 Python GPU 进程，设备有其他训练时停止排队。

独立运行根保存 `protocol.json`、`inputs/`、`smoke/`、`smoke-replay/`、`pilot/<ID>/seed-142/` 和 `analysis/`。结果为 `metrics.csv`、`contrasts.csv`、`validation-curves.png`、`results.md` 和 `audit.json`。完整数据、权重和逐图 logits 留在本地输出目录。


## 原正式主实验关键指标重放

[结果与 ECE 定义](../../../docs/experiments/round27/main-remeasurement-results.md) · [重放入口](../../remeasure_round27.py) · [独立审计](../../audit_main_remeasurement.py)。使用原 25 份冻结 checkpoint 和 Clean Validation 门控，重放五种子、Clean Test 和 24 个已曝光条件，不训练、重新选模、重新拟合门控或创建新盲测。逐图 logits／范数写入独立目录；ECE 分箱、NLL／Brier、排序风险及原始差异保留。

```powershell
python -B -m unittest tests.test_round27_remeasurement -v
python -u -B -m scripts.remeasure_round27 --stage smoke --output outputs/experiments/round27/runs/main-remeasurement-smoke-new
python -u -B -m scripts.remeasure_round27 --stage full --output outputs/experiments/round27/runs/main-remeasurement-new
python -B -m scripts.audit_main_remeasurement --directory outputs/experiments/round27/runs/main-remeasurement-new
python -B -m scripts.publish_main_remeasurement --directory outputs/experiments/round27/runs/main-remeasurement-new
```

实际本次运行在 `outputs/experiments/round27/runs/main-remeasurement-20261213-full`。重新报告可运行同目录的 `--stage report`，只读保存的逐图输出；完整阶段会校验冻结绑定并跳过已有输出。对比使用原 fraction 单位，微小浮点排序差异和阈值跨越必须解释后才能发布。该模块独立于 APR 六组训练入口。
