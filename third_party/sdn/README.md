# SDN 作者实现核验

来源：<https://github.com/yigitcankaya/Shallow-Deep-Networks>，固定提交
`a55644624c9dc064d1372f6a486055edd94c9def`。许可证随原始文件保留于
`upstream/LICENSE`；文件来源和 SHA-256 见 `UPSTREAM.json`。

仅保留核验所需的混合池化分类头、IC-only 训练步骤及 ResNet 条件退出规则。
测试从原文件提取 `InternalClassifier`，核对两个位置的输出、交叉熵、梯度和
Adam 一步。项目适配为 CIFAR ResNet-18 单出口，强制主干与 BN 保持 eval；
未退出时返回原末层类别。作者原规则在末端选择置信度最高的头，另作诊断。
这项核验不等同于复现原论文多出口网络的准确率表格。
