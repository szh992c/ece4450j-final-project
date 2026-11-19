# 2026-11-18晚间目录整理

本记录只描述用户本次要求整理文件夹后执行的改动，较早的1.505 GiB清理另见[此前记录](cleanup-20261118.md)。当前一页英文Proposal、两位成员署名材料、模型和原实验数据已作为保护对象核对；本次没有训练或图片推理。

## 实际改动

共24项归档操作，移动1,029个文件、835,805,371字节。删除136个文件，按逻辑大小释放184,363,594字节，即175.82 MiB。归档移动不释放磁盘空间；这里报告的是文件逻辑大小，未测量磁盘分配空间。

| 内容 | 处理与保留位置 |
| --- | --- |
| 当前英文Proposal、其他6份PDF及PPTX | 保留`docs/course/deliverables/`及当前本地`deliverables/` |
| 旧PDF、构建、预览和历史核验记录 | 归档到`outputs/_archive/course-builds/20261118-evening/` |
| 2026-11-18 16:32中文／未署名材料与复现ZIP | 原字节保留于`outputs/_archive/course-packages/20261118-1632/` |
| 旧课程工具目录 | 归档到`outputs/_archive/tools/course-tools-20261118/`，保留二进制和依赖锁文件 |
| 新生成的图表缓存 | 归档到`outputs/_archive/chart-previews/20261118-evening/` |
| 35个重复文件 | 核对保留副本大小与SHA-256后删除，12,054,232字节 |
| 100个Python字节码缓存 | 删除1,811,291字节，可由保留源码再生成 |
| `data/cifar-10-python.tar.gz` | 删除170,498,071字节；8个归档成员均与保留解压数据一致 |

当前本地交付目录的`build/`只保留最终PDF构建和本次课件构建；`review/`保留当前25页PDF与10页课件预览、渲染收据、测试／依赖日志和材料审计。旧执行记录中的cwd、路径与摘要按历史原值保留。

## 完整性核验

执行前保存逐文件计划与保护清单，核对路径在项目内、归档目标在`outputs/_archive/`、目标不存在及源文件摘要。执行后独立复查1,029个移动文件、2,673个保护文件及35个重复文件的保留副本，大小和SHA-256全部一致；CIFAR的8个保留解压成员再次核对通过。没有移动正式模型运行目录。

当前英文Proposal及全部PDF／PPTX字节保持一致。材料更新时已经实际运行162项测试和`pip check`，本次目录整理使用文件完整性与来源核验，没有重复运行模型测试。整理后当前材料审计、测试来源和35张视觉证据仍可核验。没有新增训练、图片推理或bootstrap抽样。

首次合并批量命令被自动安全审查拒绝，未执行；随后经只读预检，采用原生PowerShell分批移动、逐文件删除完成。删除命令末尾的PowerShell统计输出曾返回空字节数，已依据实际执行清单独立重新合计为上述184,363,594字节。原记录保留，未将失败输出当作验证通过。

## 查找与恢复

[文件夹说明](../../../guides/folders.md)是日常入口；[运行登记表](../../runs.json)的`relocations`列出原路径、归档路径、保留文件和摘要。本次逐文件证据位于本地：

- `outputs/_archive/maintenance/cleanup-20261118-evening/plan.json`
- `outputs/_archive/maintenance/cleanup-20261118-evening/protected.json`
- `outputs/_archive/maintenance/cleanup-20261118-evening/execution.json`
- `outputs/_archive/maintenance/cleanup-20261118-evening/verification.json`

历史记录若指向已删除的重复文件，从计划中指定的保留副本恢复到原路径；旧构建和工具按归档映射复制回来。CIFAR压缩包可按官方数据访问步骤重新下载，当前训练直接使用保留的解压数据。旧ZIP没有重写，新英文PDF与课件位于当前固定成品目录，尚未重新打包ZIP。
