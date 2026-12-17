# sam3-service 开发、验证与发布

![书脊分割对比和三个目标的跟踪回放](assets/preview.gif)

下载并解压完整仓库，用支持 H.264 的浏览器打开 [index.html](index.html)，点击右上角的“中文”。页面在本地回放实测数据，无需启动服务或安装模型。

- **检测分割**　首帧使用 `book spine` 得到 21 个实例。拖动分隔线对比原图与掩膜，点击目标 ID 切换显示。百分比是检测分数。
- **目标跟踪**　从左数第 5、10、15 个实例对应本次运行的 ID 13、20、15。点击“播放跟踪”查看 295 帧结果，可调速、暂停和逐帧查看。目标旁的数值是原始掩膜的像素数，页面使用简化轮廓绘制。
- **目标离开视野**　帧号从 0 开始。第 209 帧起 ID 20 和 15 的掩膜为空，第 212 帧起三个掩膜均为空。回放没有执行 OCR 或重新搜索。

本次单张 RTX 4090 实测首帧检测耗时 671 毫秒，三个目标一起跟踪时每帧服务端处理耗时中位数为 437 毫秒。原视频的播放速度为每秒 30 帧，实际推理速度请以处理耗时为准。

## 1. 划分服务边界

| 组件 | 输入 | 输出和状态 |
| --- | --- | --- |
| Detect | RGB 图、文本提示、可选阈值、帧号 | 实例掩膜、检测分数、边界框。每次独立计算 |
| Track 首帧 | 初始 RGB 图、1–4 个目标 ID 和同帧掩膜 | 每条流创建独立会话，返回首帧结果 |
| Track 后续帧 | 新图像和递增帧号 | 逐帧返回相同 ID 的掩膜和可见性，结束流后释放会话 |
| BookGrasp | 书名、图书掩膜、OCR 文本、同步深度 | 选择目标、复核身份、估计位姿、控制动作 |

搜索时对每本书脊做文字识别。只有唯一匹配成功时才选定目标。把目标掩膜和对应原图送给跟踪服务。机器人按帧号从本地缓存取深度图和拍摄时刻的机械臂位姿。跟踪丢失时停止采用旧结果，重新搜索和核对书名，再创建新流。不能把检测数组下标当成跨帧身份。

## 2. 在开发机验证客户端和协议

在项目根目录运行。Python 3.12 是已验证版本。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
sam3-serve --demo
```

第二个终端进入相同目录，运行 `.venv/bin/python examples/smoke.py`。预期检测出一个白色矩形，收到帧号 20、21、22、23。演示后在第一个终端按 Ctrl+C。模拟后端不会跟随目标移动。

改动协议后用以下命令重新生成 Python 文件，并将两个生成文件一起提交。生成器固定在开发依赖中。

```bash
python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. sam3_service/api.proto
python -m unittest discover -s tests -v
```

## 3. 在 GPU 主机运行

将项目目录传到工作站，或从有权限的仓库拉取。仅服务端需要 PyTorch 和 Transformers。有匹配环境时可以从源码运行，不需要重装依赖。

```bash
conda activate sam3
export SAM3_DIR=/path/to/authorized/sam3
test -f "$SAM3_DIR/model.safetensors" || exit 1
CUDA_VISIBLE_DEVICES=0 python -m sam3_service.server --model-dir "$SAM3_DIR"
```

新环境可按 README 先安装适配驱动的 PyTorch 和 torchvision，再安装 GPU 依赖。需要本地完整 Transformers 权重目录，单独一个 sam3.pt 不够。服务默认只监听 127.0.0.1:50051。远程机器使用下列隧道，替换登录名与主机。若客户端本地端口冲突，可改用 50052，并把客户端地址设成 127.0.0.1:50052。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:50051:127.0.0.1:50051 user@gpu-host
```

客户端另开一个终端。先在带有明显目标的图像上检查通信与推理，再使用真实连续帧测试。

```bash
.venv/bin/python examples/smoke.py --image data/shelf.jpg --prompt 'book spine'
```

## 4. 真实场景验收

视频回放客户端需要 OpenCV。进入仓库根目录，指定输入视频及尚未创建的输出目录。

```bash
PYTHONPATH=. python examples/track_video.py data/books.mp4 --prompt 'book spine' --rank 1 --limit 64 --output outputs/trial-01
```

用 `--address 127.0.0.1:50053` 可指定其他端口。程序对首帧检测框按水平中心从左到右编号，`--rank` 从 1 开始。跟踪接口仅在首帧接收掩膜。长片段需要同时调整服务端 `--max-frames` 与客户端 `--limit`，并关注显存和主机内存。

输出目录中的 `overlay.mp4` 按原视频帧率播放。`timings.csv` 记录每帧的框、掩膜面积、目标存在分数和耗时。RPC 计时从 JPEG 编码完成开始，到客户端解码完结果结束。回放吞吐量还包含视频读写和绘制，需与 RPC 耗时分开看。目标 ID 和非空掩膜都不足以证明没有跟错书。

1. 用 D405 采集固定视角、横移、接近、夹爪遮挡和相邻同色图书等序列。保存原始帧号和时间戳。
2. 分开验证检测与跟踪。人工给定相同的第一帧掩膜可单独验证跟踪，应用层还应验证 OCR 选书正确率。
3. 记录推理预热后的 P50/P95 端到端延迟、有效帧率、GPU 峰值和主机内存。按人工标注检查掩膜 IoU、跟错书的次数与恢复成功率。样例图平移只验证程序调用。
4. 测试断流、重连、错误分辨率、空掩膜、超时与帧号错序。采集队列应有上限。应用提前分段，在 64 帧限制前用最新可信帧和同帧掩膜建立新会话。分段可能丢失历史信息，需单独评估。
5. 当前单工作进程只接受一条活跃跟踪流。客户端按约定使用整条流的截止时间，提前退出时关闭迭代器。服务尚未实现跨会话恢复、长视频自动分段、TLS 或多用户认证。

## 5. 首次提交与推送

先在独立目录确认当前项目。若从源码压缩包开始，执行下面的初始化。已有 Git 历史时沿用原分支和仓库。

公开前请完整查看 `docs/assets/books.mp4` 和 `docs/assets/preview.gif`，确认画面和背景可公开。静音处理只去除了音轨。若更换素材，请同步更新 `docs/assets/run.js` 的逐帧数据、预览动图和两份说明中的实测结果。

```bash
pwd
git init -b main
git add .gitattributes .gitignore .github README.md docs pyproject.toml sam3_service examples tests
git diff --cached --check
git diff --cached --stat
git ls-files
git commit -m "feat: add SAM 3 detection and mask-seeded gRPC tracking"
```

提交前检查暂存区，确保没有权重、访问凭据、未经确认的现场数据、内网地址或环境目录。以下路径二选一。

**新建私有仓库。** 使用有建仓权限的 GitHub 账户登录 GitHub CLI。将 OWNER 替换为自己的 GitHub 用户名或组织名。

```bash
gh auth status || gh auth login --web
gh repo create OWNER/sam3-service --private --source=. --remote=origin --push
```

**已在网页上新建空仓库。** 创建时留空 README、License 和 .gitignore。以下命令适用于本地没有 origin 的情况。

```bash
git remote -v
git remote add origin https://github.com/OWNER/sam3-service.git
git ls-remote --heads origin
```

若没有远端分支，执行 `git push -u origin main`。若有现成提交，先克隆已有仓库，创建功能分支，将源码复制进去并审查差异后正常提交，避免覆盖远端历史。若 origin 已存在，先确认地址，切勿把独立服务推到其他项目。

## 6. 确认提交和发布

```bash
git fetch origin
git rev-parse HEAD
git rev-parse origin/main
git status -sb
gh run list --limit 3
```

首次推送后比较两个提交 SHA，检查 GitHub Actions 的 RPC checks。未安装 gh 时直接使用网页 Actions。CI 采用模拟后端，只验证协议与软件打包。GPU 和真实视频测试需另行执行。正式公开前选定自有代码许可证，确认模型使用条件和样例图授权，准备可复现示例及环境说明。

确认首版通过验收后再更新 pyproject.toml 版本，提交并打标签。以下命令用于准备好了的正式版本。

```bash
git add pyproject.toml README.md
git commit -m "chore: prepare v0.1.0"
git push origin main
git tag -a v0.1.0 -m "SAM 3 detection and streaming tracking"
git push origin v0.1.0
gh release create v0.1.0 --verify-tag --draft --generate-notes
```

发布草稿由维护者检查后再发布。私有仓库中的发布不会自动改变仓库可见性。

参考 [GitHub CLI 创建仓库](https://cli.github.com/manual/gh_repo_create)、[GitHub CLI 发布](https://cli.github.com/manual/gh_release_create)、[SAM 模型许可](https://github.com/facebookresearch/sam3/blob/main/LICENSE)。
