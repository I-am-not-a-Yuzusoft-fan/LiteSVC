# LiteSVC

[项目规格 #1](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/issues/1) · 用日语对白训练轻量级歌声转换模型。当前仅有划分与声学网络原型，未验证真实歌声。

## PR 集成

从最新 main 创建 issue-编号-主题 分支，每个 PR 关联一项任务。提交前检查暂存区，禁止提交游戏原音、歌曲、特征缓存和私人权重。CI 只能事后发现部分文件类型。使用可分发的合成样本。

每个 PR 运行公共检查和受影响模块，main 推送及手动运行执行全矩阵。检查通过且人工核对验收记录后，在可信的本地 checkout 执行 `python ci/merge.py PR编号`。需要已登录的 gh 和 squash 权限。脚本检查当前 PR、基线、GitHub Actions 运行与 CI gate，按提交 SHA 合并。若 main 已前进，更新分支重跑。私有仓库当前无服务端保护，直接点击合并或推送可绕过，请勿绕过。

| 模块 | Issue | 覆盖范围 |
|---|---|---|
| data | #2 | 数据审计与划分 |
| acoustic | #3 #4 #5 #6 | 重建、特征、训练、干声转换 |
| evaluation | #7 #12 #13 | 音质、消融和跨语言 |
| audio | #8 #9 #10 | 分轨、混音、移调 |
| web | #11 | 本地试听与导出 |
| docs | #14 | 复现和课程交付 |

模块代码放在 litesvc/模块名，测试放在 tests/模块名，每套依赖写在 requirements/模块名.txt（显式包含所需上游依赖）。改动 data 会触发 acoustic，acoustic 触发 evaluation 和 audio，audio 触发 web。公共配置或未知路径全跑。新增模块代码须附可发现的 unittest 测试。未实现模块仅检查布局，docs 检查说明。路由与检查逻辑由公共测试覆盖。

## 本地验证

Python 3.11，在仓库根目录运行。声学测试使用 CPU，已有兼容 PyTorch 时无需重装。原型训练探针仅限本地 CUDA。

```sh
python -m pip install ruff==0.11.12
python -m pip install -r requirements/acoustic.txt
ruff check .
ruff format --check .
python -m unittest discover -s ci -v
python ci/check.py policy
python ci/check.py data
python ci/check.py acoustic
```

真实音频和 GPU 实验留在本机。按 #1 从统一命令行流程验收，保留数据划分、设备、耗时、峰值显存、盲听与旋律指标。CI 成功不代表训练音质达标。
