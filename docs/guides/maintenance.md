# 仓库维护指南

项目首页概述最新结论，[第十六轮 SURE](../experiments/round16/README.md)保存五种子历史比较。课程交付、双语演示和各轮历史报告保留自己的版本与证据。[运行登记表](../experiments/runs.json)记录实体路径，[文件夹说明](folders.md)说明目录用途。

## 统一管理入口

从项目根目录运行以下命令，`list` 和普通 `check` 使用 Python 标准库，逐文件核验与登记使用项目实验环境。

```powershell
python -m scripts.repository list
python -m scripts.repository check --metadata-only
python -m scripts.repository check
python -m scripts.repository check --experiment round16 --verify-artifacts
```

`list` 从已有实验文档和登记发现实验，显示登记数量及本地产物是否存在。`check` 核对登记入口，加 `--verify-artifacts` 后重读原始 manifest 所列文件，并检查新登记的 summary 与 manifest 摘要。

仅有 GitHub 克隆时使用 `check --metadata-only`。它核对登记的输出路径和已关联报告，另计没有报告关联的历史条目。归档只移动明确选中的未完成试跑，逐文件核对后记录原位置和新位置。 [Round 23／24 归档凭证](../experiments/shared/history/maintenance-20261202/README.md)

新一轮产物完成后，使用 `register` 追加已有完成收据。输出为该轮 `audits/` 下的新目录，其中保存登记前原字节和追加清单。原有登记与迁移映射逐项保留，重复登记新增数量为零。登记入口使用独占锁和原子替换保存更新。

```powershell
python -m scripts.repository register --experiment round16 --report docs/experiments/round16/README.md --output outputs/experiments/round16/audits/registration-new
```

登记覆盖有 `summary.json` 和 `manifest.json` 的完成阶段，依据原收据标记核验或来源门槛失败，跳过执行源码快照。总流程的 `status.json`、子进程命令和中断记录从该轮文档追溯。第十六轮原始计时和预测的复算见[运行指南](running.md)。

## 目录与历史恢复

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

第十五轮全部正式阶段已完成，训练、评分、统计、失败与24份冻结源码在独立目录保存。267项完整测试另有源码绑定凭证；两份后处理比较／发布工具在后续审查记录中单独绑定。报告 `results.md` 保持自动交付receipt摘要，易懂指标比较、导航和后处理核验另外保存。最终文件清单为 `outputs/experiments/round15/analysis/archive-20261124/inventory.json`，由[交付核验](../../scripts/verify_round15_delivery.py)执行两遍不使用摘要缓存的逐文件核对；清单与核验凭证自身在同目录排除，避免循环摘要。此前217项登记与279条映射保留，新增238项后共455项。[执行与恢复](../experiments/round15/execution.md) · [实现边界](../experiments/round15/implementation.md)。

原五组主模型和辅助 A/B 保持原摘要。第十四轮完成态复现使用[只读兼容入口](../../scripts/verify_completed_round14.py)，避免后续新增模块进入原动态发现列表后改变旧运行配置；[仓库核验](../../scripts/verify_round14_repository.py)允许追加后续轮登记，原登记字段与恢复映射继续逐项保留。

先核对原程序的命令、PID、近期日志和完成摘要，再处理产物。Windows待机事件506／507解释了第十四轮的两次长暂停；原正式成本保留，超过1秒请求的共同去块点数单独标为事后描述。第十五轮100个正式计时块均有效，系统事件查询完整，没有因休眠或CUDA故障作废重测。长时间训练或计时期间临时保持系统唤醒，结束后释放。[原始异常证据](../experiments/round14/cost-events/README.md)、[精度恢复](../experiments/round14/cost-precision/README.md)与[第十五轮成本审计](../experiments/round15/evidence/cost-audit.json)各自保存来源和判据。

归档前确认写入进程已退出，解析绝对路径并检查工作区边界，以PowerShell原生命令移动；移动后逐文件核对数量、大小和SHA-256。旧junction／hardlink用于历史协议兼容，不能当作垃圾目录递归删除。本轮临时材料使用[归档工具](../../scripts/archive_repository_materials.ps1)保存逐文件凭证；[正式映射](../experiments/round14/recovery-map.json)、[支持映射](../experiments/round14/recovery-map-support.json)与[维护映射](../experiments/round14/recovery-map-maintenance.json)分别保留，按旧来源前缀找到对应保留位置。新增登记只追加本次实体；旧161项字段和279条恢复映射保持原内容。

维护后的验证入口：

```powershell
conda activate ece4450j
python -X utf8 -u -m scripts.verify_round14_repository --output outputs/experiments/round14/audits/repository-check-new
```

该检查核对正式源码、已归档材料、登记和项目链接，并执行完成态接续与CLI帮助命令；不进行新训练、评分、计时或bootstrap。输出必须是新目录。临时诊断源码与原失败已保留于history，常用检查入口已进入`scripts/`，无需先恢复`tmp`才能检查当前仓库。

Git只上传代码、中文文档、小型图表、结果表和摘要绑定证据。数据、权重、完整预测、抽样、逐请求计时、环境与大型归档留本地。显式暂存[授权范围](github.md)后，用下面的入口核对实际Git对象、摘要、公开链接及排除规则：

```powershell
python -X utf8 -u -m scripts.verify_auxiliary_publication --suffix 20261124 --output outputs/experiments/round15/analysis/archive-20261124/prepublication-check-new.json
git diff --cached --stat
git diff --cached --check
```

通过后正常提交、推送并核对远端提交。远端领先时先保留本地提交并调查差异，不强推或改写历史。每次实际修改在根`CHANGELOG.md`合并为一条简短中文记录，写明实际验证结果；第十四轮的详细[整理凭证](../experiments/round14/repository/README.md)另存。

原第十四轮发布检查仍按当时的维护源码／指南摘要核对，不能用于直接批准后续更新。当前第十五轮入口保留原公开文件及正式源码，维护脚本／指南的明确更新还需核对原Git对象、当前测试源码及实际兼容检查，不通过改写旧摘要处理版本差异。

[项目首页](../../README.md) · [文件夹说明](folders.md) · [GitHub范围](github.md) · [执行与恢复](../experiments/round14/execution.md)
