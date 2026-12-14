# LiteSVC

[项目规格 #1](https://github.com/I-am-not-a-Yuzusoft-fan/LiteSVC/issues/1) · 用日语对白训练轻量级歌声转换模型。已支持对白审计、划分和真实 Mel 重建，未验证真实歌声。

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

## 本地对白处理

在仓库根目录运行。只做审计时安装 requirements/data.txt 即可。重建使用 [Vocos 24 kHz](https://huggingface.co/charactr/vocos-mel-24khz) 的 pytorch_model.bin，放在 checkpoints 下。程序校验权重 SHA-256。

```sh
python -m litesvc audit ../characters/lan outputs/lan
python -m litesvc review outputs/lan
python -m litesvc reconstruct ../characters/lan/aid_000001.ogg outputs/lan-001.wav --weights checkpoints/pytorch_model.bin
```

有声片段总时长不足 1 秒或有效时长不足 0.5 秒时统一标为 `short`。只有解码后所有声道采样值全为零才标为 `silent`。两类均可复听。

每次审计请使用独立输出目录。audit.json 按相对路径记录指标，source.json 记录本机原件目录。review 将可解码的异常原件复制到 listen/原因/，损坏文件见 audit.json。复核时在 review 命令末尾追加 `--keep 相对路径`、`--exclude 相对路径` 或 `--slice 相对路径`。每次重跑需提供全部决定，未处理异常留在 review。切片以原始采样点区间 [start, end) 写入 manifest.json，保留原件。停顿至少 200 ms，片段至少 1 秒。首层子目录视为章节，平铺文件使用解码摘要分组。按组近似 8/1/1 分配，有效时长按 20 ms 帧统计。

重建在 CPU 上运行，输出同名 JSON 记录 Mel 参数、耗时和进程 CPU 时间。设置环境变量 LITESVC_WEIGHTS 指向本地权重即可在 acoustic 检查中执行真实重建测试。
