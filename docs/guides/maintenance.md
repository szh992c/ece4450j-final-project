# 仓库维护指南

项目首页概述当前结论，完整数值从[第十四轮入口](../experiments/round14/README.md)进入；课程交付、双语演示和各轮历史报告分别保留自己的版本与证据。[运行登记表](../experiments/runs.json)记录当前实体路径，[文件夹说明](folders.md)说明目录用途。

| 位置 | 维护方式 |
| --- | --- |
| `src/` | 保留模型、特征、路由与指标实现的导入路径；影响实验的修订须说明适用协议。 |
| `scripts/`、`tests/` | 脚本从项目根用`python -m scripts.<模块>`执行；先看[脚本索引](../../scripts/README.md)，复用已有核心测试。 |
| `docs/experiments/<ID>/` | 同一实验的计划、结果、复核、图表、摘要与恢复说明集中放置。 |
| `outputs/experiments/<ID>/runs/` | 正式训练、拟合、评分、成本与接续产物，完成后按manifest保存原字节。 |
| `outputs/experiments/<ID>/audits/`、`analysis/` | 完成的独立核验及统计分析；新增检查使用新目录，不覆盖原通过或失败凭证。 |
| `outputs/experiments/<ID>/history/` | 试跑、失败、被替代版本及已退出的诊断日志；移动凭证和原始内容一起保留。 |
| `tmp/` | 运行期间的临时工作区；有证据价值的内容在任务收尾时归入所属实验history。 |
| `docs/course/`、`docs/presentations/` | 课程成品与另存的演示，按各自manifest维护；实验更新需要明确同步后才能修改成品。 |

第十四轮已经封存122份正式执行源码，自动生成的`results.md`和`review.md`也绑定原字节。维护导航、解释异常和新增归档检查可以单独更新；改变方法、阈值、训练设置、纳入清单或判据，应另立实验并保存新协议。后续说明不能重写旧报告的摘要来替代历史结果。

先核对原程序的命令、PID、近期日志和完成摘要，再处理产物。Windows待机事件506／507已解释本轮两次长暂停；正式成本保留原值，超过1秒请求的共同去块点数单独标为事后描述。长时间训练或计时期间，需确认系统不会在空闲时睡眠，测量结束后释放临时保持唤醒程序。[原始异常证据](../experiments/round14/cost-events/README.md)与[精度恢复](../experiments/round14/cost-precision/README.md)保留算术及来源核验。

归档前确认写入进程已退出，解析绝对路径并检查工作区边界，以PowerShell原生命令移动；移动后逐文件核对数量、大小和SHA-256。旧junction／hardlink用于历史协议兼容，不能当作垃圾目录递归删除。本轮临时材料使用[归档工具](../../scripts/archive_repository_materials.ps1)保存逐文件凭证；[正式映射](../experiments/round14/recovery-map.json)、[支持映射](../experiments/round14/recovery-map-support.json)与[维护映射](../experiments/round14/recovery-map-maintenance.json)分别保留，按旧来源前缀找到对应保留位置。新增登记只追加本次实体；旧161项字段和279条恢复映射保持原内容。

维护后的验证入口：

```powershell
conda activate ece4450j
python -X utf8 -u -m scripts.verify_round14_repository --output outputs/experiments/round14/audits/repository-check-new
```

该检查核对正式源码、已归档材料、登记和项目链接，并执行完成态接续与CLI帮助命令；不进行新训练、评分、计时或bootstrap。输出必须是新目录。临时诊断源码与原失败已保留于history，常用检查入口已进入`scripts/`，无需先恢复`tmp`才能检查当前仓库。

Git只上传代码、中文文档、小型图表、结果表和摘要绑定证据。数据、权重、完整预测、抽样、逐请求计时、环境与大型归档留本地。显式暂存[授权范围](github.md)后，用下面的入口核对实际Git对象、摘要、公开链接及排除规则：

```powershell
python -X utf8 -u -m scripts.verify_round14_publication --output outputs/experiments/round14/audits/prepublication-check-new.json
git diff --cached --stat
git diff --cached --check
```

通过后正常提交、推送并核对远端提交。远端领先时先保留本地提交并调查差异，不强推或改写历史。每次实际修改在根`CHANGELOG.md`合并为一条简短中文记录，写明实际验证结果；第十四轮的详细[整理凭证](../experiments/round14/repository/README.md)另存。

[项目首页](../../README.md) · [文件夹说明](folders.md) · [GitHub范围](github.md) · [执行与恢复](../experiments/round14/execution.md)
