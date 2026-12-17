# LiteSVC 协作指南

## 开始任务

- 后续功能以 README 的「落地基线与对照」4 号为默认起点。保留 1、2、3 号供复听和文档对照。新实验使用独立目录，勿覆盖本机 outputs/selected-v4 及其 controls 子目录。移调时禁用未经移调的源谐波回填，另行验证跨说话人音色。
- 阅读 README.md、项目规格 #1 和目标 Issue 的验收条件。先检查工作区，保留用户已有改动。
- 从最新 origin/main 创建 issue-编号-主题 分支。每个功能 PR 只关联一个任务，依赖前一个 PR 时先等它合并。
- 沿用 python -m litesvc 公开入口。模块代码、unittest 测试和依赖分别放在 litesvc/模块名、tests/模块名、requirements/模块名.txt。通过公开接口逐项验证行为。

## 提交前

- 使用 Python 3.11，按 README 安装相关模块依赖。执行以下检查，并按 ci/check.py 的路由补跑受影响模块。

```sh
ruff check .
ruff format --check .
python -m unittest discover -s ci -v
python ci/check.py policy
python ci/check.py data
python ci/check.py acoustic
git diff --cached --check
git diff --cached --stat
```

- 逐项检查暂存内容。只用可分发的合成样本做 CI 测试。原始对白、歌曲、复听副本、私人清单、缓存和权重留在本机。
- 涉及真实推理时在本机复验，记录设备、输入输出时长、资源占用、失败案例及听感验证范围。设置 LITESVC_WEIGHTS 可启用真实声码器测试。明确区分跳过与通过。

## PR、合并和关闭 Issue

1. 使用仓库 PR 模板说明可演示变化、验证结果和未完成项。全部验收条件满足时写 `Closes #编号`，部分完成时仅写 `Refs #编号`。
2. 等待当前 PR 的模块 CI 和 CI gate 成功，检查验收记录。失败时查日志、修复并重跑。若 main 前进，更新分支后重新验证。
3. 获得合并授权后，在可信本地 checkout 执行 `python ci/merge.py PR编号`。脚本核对目标分支、当前提交、基线和 CI gate，再按提交 SHA 执行 squash 合并。不得绕过检查直接合并或推送 main。
4. 用 `gh pr view PR编号 --json state,mergedAt,mergeCommit` 确认已合并，再用 `gh issue view 编号 --json state` 核对关联 Issue。仅当 CI 通过、PR 已合并且验收完整时，才可补关未自动关闭的对应 Issue。保留父规格和未完成任务。
5. 同步本地 main，向用户报告 PR、合并提交、Issue 状态和剩余限制。

## 输出与缓存管理

- 将用户指定的对照模型、基线音轨、当前成品及可复现所需的配置和评测记录分开保存。不要覆盖已有对照。
- 生成候选时优先在内存中重用特征。仅为必要的中间结果建立任务专用临时目录，验证最终输出后立即清理本次产生的临时音轨、失败候选、重复特征与过期缓存。
- 删除前核对绝对路径、所属任务和依赖关系，跳过链接及仍在使用的文件。保留原始素材、用户作品、独有模型和必要的公共依赖，不按目录年龄批量删除。

### WebUI 缓存清理步骤

1. 先检查正在运行的训练、分轨、试听和翻唱任务。等待相关任务结束，记录清理前的文件数与大小。
2. 从仓库根目录解析 `cache/webui/tracks/` 的绝对路径。逐级排除符号链接、目录联接和其他重解析点。仅将该目录直属、文件名符合 `^[0-9a-f]{64}[.]wav$` 的普通文件视为可重建分轨。未要求清理分轨时保留这些文件。
3. 旧版 `cache/studio/` 的有效分轨优先迁移到新目录。重名时先比较 SHA-256，内容不同则保留两份待核对。其他任务缓存按来源逐项确认，删除重复权重前核对保留副本的摘要。
4. 仅删除已核实且在清理范围内的文件，禁止整目录清空 `cache/`。保留 `cache/stems/`、`cache/pcnsf2025.oudep`、`cache/rvc-rin/`、角色库、原始素材、成品及续训数据。
5. 复核保留项，报告实际释放空间，归档和迁移不计入释放量。修改缓存逻辑后运行 `python -m unittest discover -s tests/web`，验证相同输入复用、输入变化后重新分轨以及损坏缓存重建。不得提交缓存或私人音频。
