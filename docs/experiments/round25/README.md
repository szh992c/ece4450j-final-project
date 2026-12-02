# Round 25 · Looped CNN 结构探索

本轮按[固定协议](plan.md)比较 A、B、C 三个小型残差 CNN。A/B 参数量一致，B/C 卷积执行深度一致；第二阶段冻结主干并重新拟合输出头。CIFAR-10-C 只使用第十八轮固定 2,000 张原图的 12 个历史条件作配对诊断。

## 复现

```powershell
python -B -m scripts.run_loop_cnn_round25 --run-name pilot-20261205-v2 --mode all
```

阶段入口支持 `preflight / train / fit-head / evaluate / benchmark / report`。中断后用同一命令恢复；已完成阶段不可覆盖。冒烟与恢复证据在运行目录的 `smoke/`、`smoke-recovery/` 下。

## 结果

`pilot-20261205-v2` 已完成 6 次训练、冻结头拟合、13 个评价视图、共享 bootstrap 和 CPU 计时。独立头主候选 B−A 只提高 0.0396 pp，95% 区间跨零；干净 accuracy 平均下降 0.675 pp，batch1 延迟从 1.345 ms 增至 2.161 ms。预设扩大训练门槛**未通过**，因此不再扫描循环次数。C−A 受扰 accuracy 提高 0.7042 pp，但区间仍跨零。[完整结果](results.md)

首次 `pilot-20261205` 在正式训练中停止并封存：其 B 前向未重复模块，属于实现错误证据，不得使用。
