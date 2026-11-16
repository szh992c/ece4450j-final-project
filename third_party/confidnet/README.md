# ConfidNet 原实现核验快照

来源：[valeoai/ConfidNet](https://github.com/valeoai/ConfidNet)，固定提交 `57d4a056adab1eb75f4a54c73422e60751ea3709`。`upstream/` 保留未修改的原始文件，文件 SHA-256、Git blob SHA-1 和下载 URL 见 [UPSTREAM.json](UPSTREAM.json)。原作者为 Valeo，许可为 [Apache-2.0](upstream/LICENSE)。

本项目不安装原仓库的旧依赖，也不运行其逐轮访问 test 的训练器。核验器从这些已检查文件中加载相关类／纯函数，跳过与 TCP 无关的 C++ ranking 扩展、日志和安装逻辑；原 VGG 结构仍按作者代码执行，而不是替换成 torchvision VGG。

项目适配实现在 [src/confidnet_baseline.py](../../src/confidnet_baseline.py)，改动和训练约定见[第六轮方案](../../docs/experiments/round6-plan.md)。作者发布 checkpoint 位于本地 `outputs/confidnet-upstream-release-v0.1.0/`，不包含在此源码快照中。

核验、500＋20 轮适配训练和完整对照已完成，见[第六轮报告](../../docs/experiments/round6-results.md)。已知边界：Tensor／PIL 旋转后端有少量像素差异；发布权重的 AUROC／AP 接近论文，risk@90 未复现补充表数值。适配模型应命名为 ConfidNet-R18，不能标为原论文全部实验的精确复现。
