# Reliability Train 数据准备与实验轨迹

2026-11-14 已完成预留 6,000 张干净 Reliability Train 图片的预测、四特征提取与正确性标注。用户指定的 trajectory 指实验操作过程和逐图片记录，本次已分别保留。没有拟合标准化器、训练 RM 或进行最终测试。

结果：**5,704 张预测正确，296 张预测错误，准确率 95.0667%，错误率 4.9333%。** 这是 Reliability Train 上的分类器表现；此前 4,000 张 Validation 的 95.50% 属于另一批图片，两者不应混为同一个结果。

## 按实际执行过程说明

1. **固定分类器。** 读取第 194 轮 `best.pt`，核对权重、训练源码和原始划分的 SHA-256。权重仍为 `97f4ae3a70cfb3fbb672bdcc773671b79d21344791958930521827b71edc5f8a`。
2. **只选择预留的 6,000 张。** 沿用 seed 42 的 `reliability_train` 原图 ID 顺序，每类 600 张；与 40,000 张 Classifier Train、4,000 张 Validation 均无交集。图片来自官方训练集，没有加载官方测试集或 CIFAR-10-C。
3. **冻结后逐批推理。** 使用 `eval()`、关闭参数梯度及 `inference_mode()`。预处理为 ToTensor 后 mean/std 均为 0.5，无随机裁剪、翻转或模拟干扰。batch size 128，共 47 批，最后一批 112 张。
4. **保存预测与生成特征的原始量。** 每张保留十类 logits，以及真正送入最后全连接层的 512 维池化向量；向量未经 L2 归一化。这使 Feature Norm 可以事后独立重算。
5. **生成四特征与标签。** 按顺序生成 `MSP、Entropy、Logit Margin、Feature Norm`，均为未标准化的原始特征。预测类别等于真实类别时 `correct=1`，否则 `correct=0`，得到 5,704 条正标签和 296 条负标签。
6. **核验并保存。** 确认模型参数、BatchNorm 缓冲区、权重文件及划分文件未改变；用池化向量和 FC 参数重构 logits；写出带摘要的缓存与逐图 CSV，再重载核对。最后保存完成标记和文件摘要清单。

## 时间与批次轨迹

以下时间为本机 UTC+08:00，来自实际 `trajectory.jsonl`；提取程序约 4.59 秒，不包含 Python 启动／模块导入和代码开发时间。

| 时间 | 事件 | 记录内容 |
| --- | --- | --- |
| 20:49:59.217 | started | 指定 checkpoint、设备及本次仅准备干净 Reliability Train |
| 20:49:59.306 | checkpoint_verified | 第 194 轮、权重摘要及训练源码核验 |
| 20:49:59.929 | split_verified | 6,000 个 ID、每类 600 张、划分互斥 |
| 20:50:00.158 | model_frozen | CUDA、evaluation mode、关闭梯度、512 维 FC 输入 |
| 20:50:01.349–20:50:02.857 | batch_completed × 47 | 连续行区间、对应原图 ID 边界、单批耗时及单批／累计正确错误数 |
| 20:50:02.926 | inference_verified | 标签顺序、参数／缓冲区不变、FC 投影核验 |
| 20:50:02.962 | features_computed | 四特征、5,704 正确／296 错误、Norm 范围 |
| 20:50:03.777 | artifacts_verified | 缓存重载一致、6,000 行 CSV、512 维原始向量 |
| 20:50:03.798 | completed | 全部 6,000 条完成 |

一共 **55 条事件**。首批处理第 `[0,128)` 行，119 正确、9 错误；末批处理第 `[5888,6000)` 行，106 正确、6 错误，累计 5,704 正确、296 错误。区间为 CSV 的零起始行号，不是原始图片 ID 的连续区间。

## 特征定义与观察

| 特征 | 定义 | 正确预测的中位数 | 错误预测的中位数 |
| --- | --- | ---: | ---: |
| MSP | 最大 softmax 概率 | 0.999301 | 0.864157 |
| Entropy | `-sum(p * log(p))`，自然对数 | 0.007188 | 0.485225 |
| Logit Margin | 最大 logit 减第二大 logit | 8.633128 | 2.080231 |
| Feature Norm | FC 前 512 维池化向量的 L2 范数 | 5.707392 | 5.039235 |

Feature Norm 范围为 **3.190558–7.760862**，标准差 **0.445828**，没有被预归一化为常数。上述中位数只是这批训练记录的描述，不能替代训练 RM 后的验证结果。

以下展示按原始划分顺序遇到的前两条正确记录和前两条错误记录；不是按置信度挑选的案例：

| CSV 行号 | 原图 ID | 真实类别 → 预测类别 | correct | MSP | Entropy | Margin | Norm |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 43132 | automobile → automobile | 1 | 0.998911 | 0.010661 | 8.227419 | 5.453609 |
| 1 | 18184 | bird → bird | 1 | 0.999312 | 0.007126 | 8.719367 | 5.893943 |
| 17 | 49735 | airplane → cat | 0 | 0.695354 | 0.796114 | 0.965745 | 5.088835 |
| 29 | 40646 | horse → bird | 0 | 0.799492 | 0.597823 | 1.487067 | 5.329380 |

例如 ID 49735 的真实类别是飞机，分类器预测为猫，因此标签记为 0；即使其 MSP 仍为约 69.54%，也不能把这条记录当作预测正确。

## 保留的产物

运行目录：`outputs/reliability-train-20261114-204959-216744/`。数据产物按项目约定仅在本地保存，Git 忽略 `outputs/`；本文保留主要事实与入口。

- [trajectory.jsonl](../../../outputs/experiments/baseline/runs/reliability-train-20261114-204959-216744/trajectory.jsonl)：55 条带时间戳、序号与计数的真实执行事件。
- [samples.csv](../../../outputs/experiments/baseline/runs/reliability-train-20261114-204959-216744/samples.csv)：6,000 行，含原图 ID、划分、无增强声明、真实／预测类别、0/1 标签、四特征与 checkpoint 标识。
- [features.npz](../../../outputs/experiments/baseline/runs/reliability-train-20261114-204959-216744/features.npz)：ID、真实／预测类别、正确性标签、`6000×10` logits、`6000×512` 原始池化向量及 `6000×4` 特征矩阵；约 10.1 MB，禁用 pickle。
- [config.json](../../../outputs/experiments/baseline/runs/reliability-train-20261114-204959-216744/config.json)：源文件及模型／划分摘要、设备、版本、种子、预处理与特征定义。
- [manifest.json](../../../outputs/experiments/baseline/runs/reliability-train-20261114-204959-216744/manifest.json)：配置、缓存、CSV 与轨迹文件的 SHA-256 清单。
- [summary.json](../../../outputs/experiments/baseline/runs/reliability-train-20261114-204959-216744/summary.json)：完成标记、计数、各类错误数、特征统计及示例。

## 验证与复现

21 项 unittest 通过。规范轴与规格轴审查无待修复问题。真实产物另核验：

- CSV 的全部 ID、真实类别、正确性标签和四特征与缓存逐元素一致。
- 47 批的行区间恰好覆盖 6,000 行，单批／累计正确数和 ID 边界与逐图数据一致；55 条事件序号连续、末条为 completed。
- 四特征经独立计算最大绝对差 `4.56e-16`；池化向量经 FC 重构 logits 的最大绝对差 `5.72e-6`，通过既定 `rtol=1e-5, atol=1e-5` 检查。
- 缓存完整载荷和原始数组摘要核验通过，派生特征／标签可以重算；4 个输出文件的摘要及 manifest 摘要均匹配。

重新提取会创建新目录，不覆盖本次产物：

```powershell
python -m src.prepare_reliability_data --checkpoint outputs/train-20261114-154340-749171/best.pt --device cuda --batch-size 128 --workers 0
```

后续程序应通过校验入口读取缓存：

```python
from pathlib import Path
from src.reliability_features import load_reliability_cache

records, provenance = load_reliability_cache(
    Path('outputs/reliability-train-20261114-204959-216744/features.npz')
)
X = records['features']   # 原始四特征，尚未标准化
y = records['correct']    # 5704 个 1、296 个 0
```

该次运行只完成数据准备。后续已补齐 Validation 的 Feature Norm，并仅用上述 6,000 条记录拟合标准化器、RM-Clean 与三特征消融，见 [MVP 结果](rm-clean-mvp.md)。原始数据准备产物保持不变。
