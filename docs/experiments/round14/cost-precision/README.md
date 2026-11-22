# 第十四轮成本独立审计精度与恢复证据

原固定绝对容差在长请求的加权均值上触发浮点求和差异。[原审计失败](original-audit-failure.txt)及[移动凭证](original-audit-failure-move.json)完整保留；随后在同一正式数据上执行补充高精度审计，无新计时或判据变更。

[通过的完整审计](compensated-audit.json)重建 2,088,000 个请求、所有抽样与真实决定重放，[实际审计源码](compensated-auditor-source.py)和[配置](compensated-audit-config.json)另行绑定。[2 项回归](regression.json)与[原输出](regression-output.txt)包括原容差失败、高精度通过、篡改拒绝和常规均值精度检查。

[原始 10,000 次抽样诊断](original-draw-diagnostic.json)与[补充入口真实抽样核验](original-draw-check.json)记录首组全部受影响字段的高精度差异。[恢复命令](recovery-command.json)和[原输出](recovery-output.txt)保存单次恢复执行与来源摘要。

数值审计确认原始数据和统计计算一致；[Windows睡眠证据](../delivery/windows-sleep-evidence.json)解释CINIC长请求，STL的46.37秒请求原因仍未知。[精度说明](../cost-audit-precision.md)、[成本异常与敏感性](../cost-observations/README.md)分别呈现算术证据与成本解释范围。

[逐文件绑定](publication-binding.json) · [正式结果](../results.md) · [交付](../delivery/README.md)
