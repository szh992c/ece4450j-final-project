# 仓库内展示图片

本目录只保存当前课程Markdown使用的图表和少量CIFAR案例图片。原始数据集、逐图特征／预测与模型权重仍在本地`data/`和`outputs/`中。

文件由已完成实验产物逐字节复制，来源与SHA-256见[资产清单](../data/asset-manifest.json)。图片用于说明已观察到的结果，未参与后续调参。数据探索只使用训练与Validation；受扰案例属于历史测试描述性分析。

[results-overview.png](results-overview.png)和[results-severity.png](results-severity.png)是从保存预测独立复算后新生成的两张解释图，详见[结果说明](../results-explained.md)、[复算数据](../data/results-explained.json)及[解释图来源清单](../data/results-explained-manifest.json)。其余图片仍按原资产清单逐字节复制。

第 4 页的 [干净卡车](r27-noise-example-clean-id50089.png) 和 [Gaussian Noise 3 卡车](r27-noise-example-gaussian-noise-3-id50089.png) 为同一个 CIFAR-10 测试样本 #50089。由 [提取脚本](../../../scripts/extract_presentation_noise_example.py) 从原始 `test_batch` 与现有 `gaussian_noise-3.npy` 的索引 89 提取，校验完整测试标签对齐与 PNG 像素一致；未重新生成噪声。来源与摘要记入资产清单，重建命令为 `python -B -m scripts.extract_presentation_noise_example`。

[RegMixup 示意](r27-noise-example-regmixup-id50089.png) 用同一辆卡车与 airplane #50003 按 `0.5*x_truck + 0.5*x_airplane` 混合，标签为 50% truck / 50% airplane；RGB 保存时舍入至 uint8。此处固定 lambda=0.5 展示变换，实际训练从 Beta(10,10) 采样；这些测试图未用于训练。图示比较两种变换，噪声性能原因仍属于设计假设。
