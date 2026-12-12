# 角色迁移

上传单人照或多人照，将检测到的人物换成同一个所选角色。可以选择「跟随原图姿态」或「保留素材姿态」。页面还可查看替换人数、直接覆盖结果、人体关节和补洞区域。

## 运行

开发环境使用 Python 3.11、CUDA 11.8 和 PyTorch 2.7.1。本机的项目虚拟环境已安装依赖。

```bash
.venv/bin/python app.py
```

新环境可以用以下命令搭建。其他 GPU 和系统可按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 选择对应构建。

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.7.1' 'torchvision==0.22.1'
uv pip install -r requirements.txt
python app.py
```

默认地址为 `http://127.0.0.1:7861`。可用 `--host` 和 `--port` 指定地址，也可用 `--device cpu` 或 `CUDA_VISIBLE_DEVICES` 选择推理设备。初次运行模型会下载权重。

人物分割优先使用 Meta 的 [SAM 3](https://huggingface.co/facebook/sam3)。在模型页面获得访问权限后，在运行服务的账户下执行 `.venv/bin/hf auth login`。也可以用 `CHARACTER_SWAP_SAM3_PATH=/path/to/sam3` 指向已有的 Transformers 权重目录。授权或本地缓存可用后，下一次请求会重新分割。官方 SAM 3 权重不可用时使用 [SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny)，网页结果会显示当前模型。

页面使用原生 HTML、CSS 和 JavaScript，源文件在 `web/`。FastAPI 后端由 `app.py` 启动，推理和合成流程在 `core/workbench.py`。网页与 API 使用同一服务，通过 `/api/replace` 提交图片或示例 ID，再读取结果和诊断图。`/docs` 可查看接口。网页可以从结果标签直接下载 PNG。

## 素材和示例

- 把自定义角色图片放到 [roles/](roles/README.md)，再点「刷新素材目录」。推荐四肢分开的全身透明 PNG。程序会尝试自动找关节，也可通过同名 JSON 给卡通人物指定坐标。
- 页面内置机器人、宇航员，以及海边战士式、河边树式、林间徒步、四人跑酷、街舞定格和舞台群舞等[真实示例照片](assets/README.md)。选择照片、角色和姿态后，点击「替换所有人物」。选择「保留素材姿态」时，已有透明通道的图片可以直接等比放置，无需角色关节标注。

## 视频替换

在工作台的「示例素材」中切换到「视频」，或通过同一个上传入口选择 MP4、WebM、MOV、M4V（最大 256 MB）。然后选择角色、姿态和背景修补方式，点击「替换所有人物」。示例和自定义视频都默认选择「完整视频」，从第一帧处理到片尾。选择「指定片段」后可填写起始时间和处理时长，时长留空会处理到片尾。切换视频会恢复整片模式。导出为保留原音轨的 MP4，结果与原片在同一预览区切换。浏览器对部分 MOV 编码无法预览时，仍可以提交处理。

工作台按解码顺序对每一帧检测并分割人物，以源视频报告的帧率导出（可变帧率素材会转为恒定帧率），最长边缩放至不超过 640 像素。未检测到人物的帧保留原画面。跟随原图姿态时，在连续帧按掩码重合度关联每个人，短窗口平滑肢体位置和左右对应关系。稳定镜头会利用邻帧里露出的画面补背景，背景变化较大时改用逐帧修补。处理较长视频会分批执行，网页分别显示已分析和已合成的帧数。完成后显示实际帧数、帧率、单帧最多替换人数和未检出人物的帧数。长视频可先选择短片段检查效果。

### 视频处理速度与缓存

- CUDA 上每批检测最多 3 帧，显存不足时回退到逐帧检测。CPU 同时处理前面几帧的人体关键点。角色绘制最多并行 3 帧，按原顺序合成和编码。视频分割、姿态估计和渲染都保留原有模型和分辨率。
- 更换角色、姿态或修补方式时，服务用解码后画面的尺寸和 SHA-256、设备及分割模型匹配已有分析。只在内存中保存关键点和压缩掩码，不在分析缓存中保留原视频。最多缓存 4096 帧，估算内存预算为 192 MiB。近期帧可复用，网页会显示复用帧数。
- 示例视频重复提交时，如果视频、角色图片、关节及部件配置、时间范围、姿态模式、修补方式和分割模型均未变化，可接回已有任务或直接取已完成的结果。自定义上传具有独立的任务和下载地址。服务最多保留最近 8 个任务，重启后任务和内存缓存会清空。
- 对比首次与重复处理速度时，请区分模型首次加载、无缓存推理、复用人体分析后重新合成和直接复用成片。共享显卡上的耗时会随其他任务变化。

#### 30 帧性能对照

在共享 RTX 3090 上，使用黄色角色 `dot-naiwa-0204.png`、跟随姿态、SAM 2.1 和 LaMa。先用群舞第 48 秒处的 3 帧加载模型，再分别调用 `replace_video`，记录从解码到导出 MP4 的两轮平均时间。每轮首次使用空缓存，复用测试仍重新渲染并编码。

| 片段 | 原版 ca35e0d | 新版首次分析 | 新版复用分析 |
| --- | ---: | ---: | ---: |
| 黑白单人舞，从第 5 秒开始 | 11.52 秒 | 5.80 秒 | 2.06 秒 |
| 查尔斯顿群舞，从第 48 秒开始 | 18.28 秒 | 9.57 秒 | 3.94 秒 |

两段均输出 30 帧。新版同一片段首次和复用分析后解码的画面逐像素相同。批量推理和补洞计算会导致新旧版有少量像素差异。测试进程的 PyTorch 峰值显存分配约从 593 MiB 增至 1034 MiB。短样本包含初始化和编码开销，且共享 GPU 的负载变化较大，不可按比例推算整片耗时。

附加样片放在 `outputs/video-samples/`，文件名和来源见 `app.py` 中的 `VIDEO_EXAMPLES`。旧的黑白单人舞对照仍可通过 `/demo/dance.mp4` 播放。离线单人固定镜头也可使用 `.venv/bin/python -m scripts.replace_video --help` 导出左右对照。

## 课程项目分工计划

- 成员 A 负责人体感知和场景理解。维护 `core/people.py`、`core/vision.py`、`core/wholebody.py` 和 `core/video.py` 中的人物关联与姿态稳定逻辑。用多人交叉、转身和快速运动片段检查漏检、身份错配和关节抖动。
- 成员 B 负责角色迁移和视觉合成。维护 `core/materials.py`、`core/articulation.py`、`core/composite.py`、`core/inpainting.py`、视频渲染和 `web/`。用同一批素材对照关节变形、脚底滑动和背景残影。
- 两个模块通过 `core.people.Person` 交接每帧的检测框、人物掩码、移除区域与姿态。感知输出由 `core.workbench.role_renderer` 消费，视频由 `core.video.replace_video` 串联。实验时固定输入片段和角色，分别保存感知结果与合成结果，便于定位问题。

## 如何处理

1. [Faster R-CNN MobileNetV3 FPN](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn.html) 找出照片里的候选人物。SAM 2.1 或 SAM 3 Tracker 为每个框生成独立掩码，并在整张照片上复用图像特征。高度重叠的局部掩码会合并。紧贴原人物的背包和挎包一并分割清除。对明显抬高且屈膝的脚，会用踝部位置增加一次鞋子分割。多人密集重叠时，扩大碰到上边界的检测框重新分割，再用轻量的人物语义模型补充已经连到人物的漏分区域。
2. [RTMW-L WholeBody](https://github.com/open-mmlab/mmpose/blob/main/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.md) 从原图裁剪中估计 133 个关键点。用实例掩码检查关键点归属，搭配 [MediaPipe Pose](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) 补齐低置信关节和相对深度。RTMW-L 使用 256×192 的官方 ONNX 导出，在 CPU 上运行。首次使用会下载约 203 MiB 的 SDK 压缩包，缓存为 `models/rtmw-l-256.onnx`。
3. 「跟随原图姿态」沿骨架摆放内置角色。自定义角色按肩、髋和头部锚点变换躯干，按手掌和指尖对齐手部，支撑脚的鞋底对齐照片中的接触点。肘、膝用平滑的轮廓过渡连接各段肢体，合成时只在轮廓附近处理边缘。倒立时用手掌下沿确定支撑，避免把腾空的鞋底当成地面。带背面重建配置的素材会为背朝镜头的人切换到简化的背部贴图。「保留素材姿态」对素材整图进行等比放置，小尺寸角色先对预乘 Alpha 素材做面积采样，用原图支撑脚确定高度和中心。单脚支撑时会限制素材的站距，并在素材脚底加接触阴影。若后排角色的脚被挡住，可用前排可见脚底估计摆放高度。关节不足的人也会按素材姿态放置。
4. 按人物在画面中的底边高度估算前后顺序。合并所有原人物掩码后，用 [LaMa](https://github.com/advimman/lama) 一次补全背景，只回写换完角色后仍露出的区域，并在扩出的背景边缘做羽化。同一张照片换角色时复用补好的背景。设置里可切回 OpenCV Telea 做对照。

距离很远、只露出很小部分的人可能漏检。对单张素材采用二维关节投影。被手臂挡住的躯干通过同区域纹理补全，侧身及背面仍受素材原视角限制。大块遮挡后面的纹理和线条根据可见背景推测，阴影和复杂遮挡仍可能留下痕迹。LaMa 首次使用会下载约 196 MiB 的 TorchScript 权重，程序会按 [IOPaint 上游校验值](https://github.com/Sanster/IOPaint/blob/main/iopaint/model/lama.py) 核验。也可以把上游权重放到 `models/big-lama.pt`。

```bash
uv pip install --python .venv/bin/python httpx
.venv/bin/python -m unittest discover -s tests -v
```
