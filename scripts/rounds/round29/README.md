# Round 29 运行入口

[协议](../../../docs/experiments/round29/plan.md) · [状态](../../../docs/experiments/round29/verification.md)

本机当前续训目录为 `outputs/experiments/round29/run-v5-speed/`，执行命令时传入 `--output outputs/experiments/round29/run-v5-speed`；旧 `run-v4` 的源码／冻结与当前代码不同，不能直接在旧目录恢复。[速度验证与迁移记录](../../../docs/experiments/round29/speed-optimization.md)。

从仓库根目录执行；本机可用 GPU Python 为 `D:/Users/ld/anaconda3/envs/ece4450j/python.exe`。以下 `python` 应替换为该解释器或已安装项目依赖的等价环境。

```powershell
python -m scripts.rounds.round29.run_noise_round29 prepare --dataset cifar10n --download
python -m scripts.rounds.round29.run_noise_round29 prepare --dataset animal10n --animal-root data/animal10n
python -m scripts.rounds.round29.run_noise_round29 smoke --dataset cifar10n
python -m scripts.rounds.round29.run_noise_round29 smoke --dataset animal10n
python -m scripts.rounds.round29.run_noise_round29 train --dataset all
python -m scripts.rounds.round29.run_noise_round29 evaluate
python -m scripts.rounds.round29.run_noise_round29 report
```

Animal 官方文件可为 `training/`、`testing/` 下的 `0_*.jpg`／PNG，或以数字类别 `0`–`9` 命名的子目录。也支持官方 little-endian binary：`training/data_batch_*.bin`、`testing/test_batch.bin`，每条记录为 4 字节 ID、4 字节标签、3×64×64 CHW uint8。不会改写原文件。正式 prepare 必须有 50,000／5,000 张，缺数据就报错。

`--dataset cifar10n|animal10n|all`、`--method ce|sure|sure_apr|all`、`--seed 142|242`、`--output <路径>` 可选择运行范围；不提供种子即固定两种子，342 仅保留为历史。`--label-file` 可绑定已获得的官方标签文件，`--download` 仅为 CIFAR 下载，Animal 需要通过官方申请取得。重复 prepare 会验证原数据和落盘数组摘要，数据变更须使用新 output。

`train --stop-after-epoch 1` 在轮次边界暂停；`train --resume` 从完整 checkpoint 继续。已有 checkpoint 时必须明确 `--resume`。`smoke` 只在真实 Train／Val 子集运行三轮；CPU 模式只能诊断，不产生 GPU batch 冻结。正式 train 必须有该数据集当前源码与数据对应的 GPU batch 冻结。

批量 `train --resume` 会恢复已有轮次 checkpoint，并正常启动尚未开始的组合；源码在运行期间变化会停止并保留上一个轮次 checkpoint。正式批量训练启用项目已有 Windows WakeGuard，进程退出后释放。

`evaluate` 即使指定一个数据集／方法／种子，也先要求全部 12 次正式训练完成并核验冻结。`report` 不接受缺失结果或未完成实验。测试准确率不参与训练、选模、batch 决策或失败筛除。两种子的配对 t 区间使用 df=1，报告结论为探索性。

速度验证入口为 `python -m scripts.rounds.round29.verify_training_speed --legacy-output <旧目录> --transition <原源码归档目录> --output <验证目录>`；默认比较三方法真实训练子集的三轮训练／SWA／验证／断点恢复，`--formal-next-epoch` 从实际 SURE-242 checkpoint 比较下一完整轮。通过后由 `migrate_verified_training` 验证配置语义并迁移到完成新 smoke 冻结的独立目录；旧运行不覆盖。驻留 GPU 的数据仍为原 uint8 图片，不改变 batch、增强或计算精度。

核心代码：[数据](../../../src/round29_data.py)、[训练](../../../src/round29_training.py)、[评测与统计](../../../src/round29_evaluation.py)。验证：`python -m unittest tests.test_round29 tests.test_round27 tests.test_sure_training`。

2026-12-12 用户要求先评测已完成的 CIFAR 六组，使用[单数据集补充协议](../../../docs/experiments/round29/dataset-evaluation-amendment.md)与独立入口，保留原训练源码和完整矩阵入口：

```powershell
python -u -m scripts.rounds.round29.evaluate_dataset all --dataset cifar10n --output outputs/experiments/round29/run-v5-speed
python -m scripts.rounds.round29.audit_dataset --output outputs/experiments/round29/run-v5-speed
```

该入口先要求选定数据集的三方法／两种子全部完成并冻结；先复核六份验证集结果，再统一测试。结果位于 `report/cifar10n-six-models/`，原始预测位于 `evaluation/cifar10n-six-models/`。重复执行复核已保存预测，完整 12 次实验仍未完成。
