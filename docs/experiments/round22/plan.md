# 第 22 轮：单向同图排序预实验

固定比较原 SURE、双向同图排序、仅错误端接收排序梯度。各用 seed 142／242、12,000 张分组 Train、60 轮，batch 128，SWA 第 37–60 轮；沿用第十七轮固定弱／受扰视图和训练配方。第 7 轮起启用权重 0.5、margin 0.05 的排序项，SAM 两步复用第一步正确性方向。候选正确端只在排序损失中停止梯度。

开发以 3,901 张 Validation 的干净和模拟受扰视图为准；主比较为候选与双向排序的受扰 risk@90。工程门槛：两 seed 均不升且平均下降至少 0.20pp、相对 SURE 两 seed 不升；相对两个对照干净 accuracy 平均下降均不超过 0.30pp；受扰 MSP≥0.95 的 E 和 E/H 相对两个对照均不升，候选各 seed H>0。类别内近重复组配对重抽 2,000 次，抽样 seed 20261202，共享各方法和模型 seed。区间跨零时不称为确认提升。

选模后评价第十八轮 2,000 张原图的干净视图及 12 个历史 CIFAR-10-C 条件，不进行测试调参。所有条件使用模型自己的答案及 MSP，记录高置信错误、risk@80／90／95、AUROC、ECE15 和接受集合。

运行 `python -m scripts.run_sure_round22 --run-name pilot-20261202-v2 --mode train` 先核验真实图片连续／恢复并启动矩阵；中断后同命令恢复。单次训练每 5 轮保存状态。完成后使用 `python -m scripts.evaluate_sure_round22 --run outputs/experiments/round22/runs/pilot-20261202-v2 --output outputs/experiments/round22/runs/pilot-20261202-v2/evaluation`；报告由 `python -m scripts.report_sure_round22 --run <训练目录> --evaluation <评价目录> --output <新报告目录>` 生成。

全流程入口为 `python -m scripts.round22_workflow --run-name pilot-<新名称> --mode all`，支持 `preflight`、`train`、`evaluate`、`report` 模式；对评价或报告失败使用新的 `--evaluation-name`／`--report-name`，保留已有目录。训练过程不得同时启动两个相同矩阵。

本轮训练是预实验；训练、评价和报告状态须以对应 manifest、summary 和实际产物为准，不以本文件推定完成。
