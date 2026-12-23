# 角色迁移

上传单人照或多人照，将检测到的人物换成同一个所选角色。可以选择「跟随原图姿态」或「保留素材姿态」。页面还可查看替换人数、直接覆盖结果、人体关节和补洞区域。

## 奶娃 3D

在工作台选择「奶娃 3D」和「跟随原图姿态」，可处理图片和视频。原来的 PNG 角色仍可选。保留素材姿态或没有检测到关节时，使用固定角度的渲染图。

![奶娃三视图](assets/naiwa3d/model.jpg)

[下载静态 GLB](assets/naiwa3d/Naiwa.glb) · [网格建模和渲染代码](core/naiwa3d.py)

根据奶娃参考图手工拟合躯干截面、腹斑、五官和四肢，侧面与背面由轮廓推算。程序逐帧按肩髋方向和四肢关节生成网格，估计手臂与抬膝深度，再用 OpenGL 深度测试处理遮挡。单目动作可能出现前后误判和穿模。肩髋交界处按曲面距离混合法线，四肢对身体的遮挡产生柔和接触影。视频按轨迹对朝向做七帧加权平滑。GLB 保存静态网格和顶点色，动作由 Python 驱动，细绒质感和环境侧光由工作台的着色器生成。

### Sculta 版

在工作台选择「奶娃 3D · Sculta」和「跟随原图姿态」。全身关节完整时使用 Sculta 网格，缺少腿部关键点时沿用参数化上半身。旧版角色仍可选。

![Sculta 正面、侧面及背面](assets/naiwa3d/sculta-views.jpg)

[转台预览](assets/naiwa3d/sculta-turn.mp4) · [闪身步对比，左为旧雕刻版，右为 Sculta](assets/naiwa3d/sculta-step.mp4) · [带骨骼 GLB](assets/naiwa3d/Naiwa-Sculta.glb) · [Sculta-Pipe 源文件](assets/naiwa3d/naiwa.sculta)

![从左到右依次为原图、上一版 Sculta 和新版](assets/naiwa3d/sculta-match.jpg)

上图从左到右依次为原图、上一版 Sculta 和新版。两版使用同一组手动设置的姿态关键点，方便对照眼神、嘴线和腹部轮廓。[闪身步新旧版对比](assets/naiwa3d/sculta-revision.mp4) 使用视频动作驱动，左边是上一版 Sculta，右边是新版。

Sculta 生成角色部件，Python 离线融合肩部曲面，分别封闭躯干和腿部网格，再生成顶点色和蒙皮权重。这样跨步时腹部仍能保留圆弧。工作台直接载入 sculta.npz，根据手腕与躯干的相对位置估计手指弯曲程度。复杂交叉和极端关节角度可能出现穿插。GLB 包含顶点色和 11 根骨骼。动作、腹部回弹和细绒光照在工作台实时计算，GLB 未烘焙这些效果。

如需重建，在项目依赖之外准备 [Sculta 0.4.7](https://github.com/wrong-nebula/sculta/releases/tag/v0.4.7)、SciPy 和 PyMCubes。以下命令从仓库根目录运行。也可以在第一条命令后添加 --cli 并指定 sculta-3d 包的 bin/sculta.mjs 路径，使用 Node.js 版。

```bash
PYTHONPATH=. python scripts/build_sculta.py
PYTHONPATH=. python scripts/sculta_glb.py
```

使用 scripts/render_showcase.py 制作 step 或 dance 片段时追加 --sculta 即可。

### Blender 雕刻版与单图重建

工作台的「奶娃 3D · 雕刻版」适合全身照片、舞蹈和有完整腿部关键点的视频。选择「跟随原图姿态」即可使用，原有「奶娃 3D」仍保留。缺少腿部关节时沿用旧版上半身渲染。复杂的关节折叠仍可能造成拉伸和穿模。

![同一张奶娃原图的两种建模方式](assets/naiwa3d/routes.jpg)

[Blender 工程](assets/naiwa3d/Naiwa.blend) · [绑定骨骼的 GLB](assets/naiwa3d/Naiwa-Sculpt.glb) · [TripoSR 静态 GLB](assets/naiwa3d/Naiwa-Tripo.glb) · [闪身步左右对比](assets/naiwa3d/sculpt-step.mp4)

- Blender 4.3 使用 [Python 脚本](scripts/sculpt_naiwa.py)封闭原始网格，以体素重建融合肩髋、手指和脚掌，随后调整眼睑、嘴角和脸颊。沿网格边扩散顶点权重，绑定躯干和四肢共 11 根骨骼。工程保留粒子短绒、灯光和相机。GLB 保留骨架和顶点颜色，未烘焙动作及粒子毛发。
- 工作台使用[网格蒙皮](core/sculpt.py)和导出的 skin.npz 驱动身体，保留独立五官、软体回弹和场景光照。视频左右分别为旧版和雕刻版。工作台用 OpenGL 模拟表面细绒，离线预览用 Cycles。视频与图片处理无需安装 Blender。
- [TripoSR](https://github.com/VAST-AI-Research/TripoSR) 使用[预训练权重](https://huggingface.co/stabilityai/TripoSR)从原始透明图重建，前景占比 0.85，灰色背景，等值面提取分辨率 192。生成的背部存在纵向条纹，两脚高度不一，因此仅用于静态比较。上图使用同一摄影棚渲染，第一行由手标姿态摆出近似原图的动作，第二行保留模型推断的原始姿势。

离线制作可选用以下命令，在项目根目录分别切换到相应环境。Blender 脚本使用 Python 3.11、bpy 4.3.0、NumPy 1.26、SciPy 1.14 和项目依赖，生成文件放在 outputs/three。重新生成后将 skin.npz 放入 assets/naiwa3d 才会更新工作台。TripoSR 脚本需要独立安装上游 tsr 和依赖，准备 DINO 的 facebook/dino-vitb16 配置及包含 config.yaml 和 model.ckpt 的权重目录。此次在服务器 CPU 上以 PyMCubes 提取等值面，兼容上游 torchmcubes 的坐标顺序。

```bash
PYTHONPATH=. python scripts/sculpt_naiwa.py
PYTHONPATH=.:/path/to/TripoSR python scripts/reconstruct_naiwa.py /path/to/weights
```

### 腹部惯性与回弹

[落地半速对比](assets/naiwa3d/bounce.mp4) · [闪身步实拍动作对比](assets/naiwa3d/soft-step.mp4) · [弹簧与网格形变](core/softbody.py)

两段视频左侧固定躯干，右侧启用腹部回弹。落地示例使用程序生成的同一条跳跃轨迹。闪身步使用同一段 96 帧人体关键点。

工作台在奶娃 3D 跟随视频姿态且能连续追踪全身时自动启用。程序用肩髋中心的加速度驱动两个方向的阻尼弹簧，按源帧率积分。横移和急停时腹部稍有滞后，落地减速时腹部下沉并向两侧和前后扩张。形变权重在颈部和腿部衰减，手脚保持骨架驱动。每个人独立保存运动状态，跨批次沿用，换镜头或轨迹中断时重置。

这是局部弹性形变近似，未模拟肢体碰撞。快速运镜也可能被当作人物加速。照片和静态 GLB 不包含回弹。

服务器需要可用的 EGL 和 OpenGL 3.3 环境。安装 requirements.txt 后，在项目根目录运行以下命令重新导出模型。展示视频脚本 scripts/render_showcase.py 支持追加 --three-d 选项。

```bash
python -c "from core.naiwa3d import export_glb; export_glb('assets/naiwa3d/Naiwa.glb')"
```

## 课堂展示

[离线演示](presentation/export/Show.html) · [静态幻灯片](presentation/export/Slides.pdf) · [双人讲稿与答辩备忘](presentation/export/Talk.pdf)

| 技术章节 | 页码 | 建议时长 | 个人讲稿 |
| --- | --- | --- | --- |
| 成员 A　人体感知 | 1–8 | 4 分钟 | [人体感知讲稿](presentation/export/Talk-A.pdf) |
| 成员 B　角色合成 | 9–15 | 4 分钟 | [角色合成讲稿](presentation/export/Talk-B.pdf) |

把单文件 HTML 保存到本机后用 Edge 或 Chrome 打开，无需启动模型或工作台。按 E 输入姓名，F 全屏，S 打开讲者窗口，数字键 1 和 2 可直接跳到章节开头。源码、素材及导出命令见 [presentation](presentation/README.md)。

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

人物分割优先使用 [SAM 3 Tracker](https://huggingface.co/facebook/sam3)，按人体检测框生成掩码。使用 Hugging Face 下载时，先在模型页面获得访问权限，再用运行服务的账户执行 `.venv/bin/hf auth login`。未指定本地目录且没有可用的 SAM 3 缓存或访问权限时，工作台使用 [SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny)。照片和视频处理完成后，网页会显示实际使用的分割模型。

如果已有原版 `sam3.pt`，可在项目根目录离线导出工作台使用的模型。转换只需执行一次，目标目录必须尚不存在。脚本会核对参数名称与形状，保留原文件，跳过文本检测和视频记忆模块。它适用于 SAM 3，不支持 SAM 3.1 Multiplex。

```bash
.venv/bin/python -m scripts.convert_sam3 models/sam3.pt models/sam3-tracker
export CHARACTER_SWAP_SAM3_PATH="$PWD/models/sam3-tracker"
.venv/bin/python app.py
```

已有 Transformers 格式的权重时，跳过转换并将 `CHARACTER_SWAP_SAM3_PATH` 指向对应目录。通过 systemd 运行时，在服务的环境变量中设置该目录的绝对路径并重启服务。显式指定的目录若无法加载，工作台会报错。权重请保存在 Git 忽略的 `models/` 目录。

页面使用原生 HTML、CSS 和 JavaScript，源文件在 `web/`。FastAPI 后端由 `app.py` 启动，推理和合成流程在 `core/workbench.py`。网页与 API 使用同一服务，通过 `/api/replace` 提交图片或示例 ID，再读取结果和诊断图。`/docs` 可查看接口。网页可以从结果标签直接下载 PNG。

## 素材和示例

- 把自定义角色图片放到 [roles/](roles/README.md)，再点「刷新素材目录」。推荐四肢分开的全身透明 PNG。程序会尝试自动找关节，也可通过同名 JSON 给卡通人物指定坐标。
- 页面内置机器人、宇航员，以及海边战士式、河边树式、林间徒步、四人跑酷、街舞定格和舞台群舞等[真实示例照片](assets/README.md)。选择照片、角色和姿态后，点击「替换所有人物」。选择「保留素材姿态」时，已有透明通道的图片可以直接等比放置，无需角色关节标注。

## 视频替换

在工作台的「示例素材」中切换到「视频」，或通过同一个上传入口选择 MP4、WebM、MOV、M4V（最大 256 MB）。然后选择角色、姿态和背景修补方式，点击「替换所有人物」。示例和自定义视频都默认选择「完整视频」，从第一帧处理到片尾。选择「指定片段」后可填写起始时间和处理时长，时长留空会处理到片尾。切换视频会恢复整片模式。导出为保留原音轨的 MP4，结果与原片在同一预览区切换。浏览器对部分 MOV 编码无法预览时，仍可以提交处理。

工作台按解码顺序对每一帧检测并分割人物，以源视频报告的帧率导出（可变帧率素材会转为恒定帧率），最长边缩放至不超过 640 像素。未检测到人物的帧保留原画面。跟随原图姿态时，在连续帧按掩码重合度关联每个人，短窗口平滑肢体位置和左右对应关系。稳定镜头会利用邻帧里露出的画面补背景，背景变化较大时改用逐帧修补。处理较长视频会分批执行，网页分别显示已分析和已合成的帧数。完成后显示实际帧数、帧率、单帧最多替换人数和未检出人物的帧数。长视频可先选择短片段检查效果。

### 动作和轮廓

- 「跟随原图」结合鼻尖、双耳与肩髋轴判断朝向。正脸时参考双手共同伸向的一侧。视频中用五帧中值确认方向，把已经确认的结果带到下一批。单张角色图仍只有正面、镜像和部分素材的简化背面，转身不是连续的三维旋转。
- 单人镜头中，若仍有分割掩码但骨架丢失一到两帧，先核对前后关节位移、身长、背向和躯干位置，再尝试插值。出画手腕只在前后帧都有向外伸手的证据时修正。多人交叉、长时间遮挡和整个人漏检时不做这种插值。
- 角色头部到上胸使用连续形变，脚尖朝向镜头时压缩脚长并加宽脚面。前臂和抬起的腿只对已有身体图层投影，支撑点加软阴影。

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
- 成员 B 负责角色迁移和视觉合成。维护 `core/materials.py`、`core/articulation.py`、`core/skinning.py`、`core/lighting.py`、`core/composite.py`、`core/inpainting.py`、视频渲染和 `web/`。用同一批素材对照关节变形、脚底滑动和背景残影。
- 两个模块通过 `core.people.Person` 交接每帧的检测框、人物掩码、移除区域与姿态。感知输出由 `core.workbench.role_renderer` 消费，视频由 `core.video.replace_video` 串联。实验时固定输入片段和角色，分别保存感知结果与合成结果，便于定位问题。

## 如何处理

1. [Faster R-CNN MobileNetV3 FPN](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn.html) 找出照片里的候选人物。SAM 2.1 或 SAM 3 Tracker 为每个框生成独立掩码，并在整张照片上复用图像特征。高度重叠的局部掩码会合并。紧贴原人物的背包和挎包一并分割清除。对明显抬高且屈膝的脚，会用踝部位置增加一次鞋子分割。多人密集重叠时，扩大碰到上边界的检测框重新分割，再用轻量的人物语义模型补充已经连到人物的漏分区域。
2. [RTMW-L WholeBody](https://github.com/open-mmlab/mmpose/blob/main/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.md) 从原图裁剪中估计 133 个关键点。用实例掩码检查关键点归属，搭配 [MediaPipe Pose](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) 补齐低置信关节和相对深度。RTMW-L 使用 256×192 的官方 ONNX 导出，在 CPU 上运行。首次使用会下载约 203 MiB 的 SDK 压缩包，缓存为 `models/rtmw-l-256.onnx`。
3. 「跟随原图姿态」沿骨架摆放内置角色。自定义角色按肩、髋和头部锚点变换躯干，按手掌和指尖对齐手部，支撑脚的鞋底对齐照片中的接触点。每条手臂和腿各用一条连续的二维网格变形，合成时只在轮廓附近处理边缘。倒立时用手掌下沿确定支撑，避免把腾空的鞋底当成地面。带背面重建配置的素材会为背朝镜头的人切换到简化的背部贴图。「保留素材姿态」对素材整图进行等比放置，小尺寸角色先对预乘 Alpha 素材做面积采样，用原图支撑脚确定高度和中心。单脚支撑时会限制素材的站距，并在素材脚底加接触阴影。若后排角色的脚被挡住，可用前排可见脚底估计摆放高度。关节不足的人也会按素材姿态放置。
4. 按人物在画面中的底边高度估算前后顺序。合并所有原人物掩码后，用 [LaMa](https://github.com/advimman/lama) 一次补全背景，只回写换完角色后仍露出的区域，并在扩出的背景边缘做羽化。同一张照片换角色时复用补好的背景。设置里可切回 OpenCV Telea 做对照。

### 自定义角色的四肢如何变形

1. `core/articulation.py` 把肩、肘、腕或髋、膝、踝三处的截面展开成一条纹理。相邻两段使用同一条关节截面。
2. `core/skinning.py` 根据两根骨骼在画面中的方向和投影长度确定内外轮廓，用相切的有理二次曲线连接转弯处。每条肢体有 21 个截面、40 个三角形。逐行求出每个三角形覆盖的像素，在三角形内插值贴图坐标，一次采样得到颜色。
3. 当关节半径接近 3.5 像素、骨骼朝镜头缩短或发生大幅反折时，逐渐过渡到两段距离场的平滑并集。三角形翻转时直接使用距离场。躯干、手掌和脚掌仍独立对齐。这一处理只用于自定义角色的「跟随原图姿态」模式。

### 小黄人的环境光和接地效果

在「跟随原图姿态」下，小黄人使用原素材的脸和左右朝向。背面从可见的皮肤估算颜色，补上肩背和腰部的明暗，无法还原素材中看不到的花纹。

- 角色配置中的 `scene_light` 启用环境光。`core/lighting.py` 排除人物区域后估计场景亮度、色偏和侧光方向。视频按时间顺序平滑测光，切镜后重新估计。背景可用面积不足时沿用本镜头上一次测光，没有记录时保留原贴图亮度。
- 根据轮廓内的距离梯度估计表面起伏，限制高光增益。脚底和支撑手掌附近叠加向背光侧衰减的软阴影。阴影只参考画面中的接触点和相对高度，无法准确推断地面深度或完整投影。
- `steady_extremities` 独立控制手脚稳定。手部关键点挤在腕部时参考前臂方向。视频中只在同一只脚连续接地时平滑鞋尖方向，离地后重新判断。

### 多素材对照

在同一个工作台选「跟随原图姿态」，固定示例视频和时间范围，依次选 `dot-naiwa-0204.png` 和 `genshen.png`。后一轮可以复用同一批人体分析。两个文件都需要放在本机 `roles/` 目录，见[部件标注说明](roles/README.md)。

- 海边战士式和河边树式适合检查袖子是否连到肩部、合掌时的遮挡和护膝图案是否连续。
- 现代舞第 7 秒起取 4 秒，检查肩髋反向倾斜和侧身。肩线投影过短时会减弱倾斜，头部不直接跟随肩线变形。
- 开合跳第 6 秒起取 3 秒，检查落地和抬脚。连续三帧都有脚底接点且脚踝移动较小时，根据邻帧修正中间帧的接点。快速跨步或接点消失时跳过修正。
- 群舞第 48 秒起取 2.5 秒，检查多人交叉。黑白单人舞第 4 秒起取 4 秒，比较带简化背面和仅有正面贴图的转身效果。

### 局限与首次运行

距离很远、只露出很小部分的人可能漏检。对单张素材采用二维关节投影。被手臂挡住的躯干通过同区域纹理补全，侧身及背面仍受素材原视角限制。大块遮挡后面的纹理和线条根据可见背景推测，阴影和复杂遮挡仍可能留下痕迹。LaMa 首次使用会下载约 196 MiB 的 TorchScript 权重，程序会按 [IOPaint 上游校验值](https://github.com/Sanster/IOPaint/blob/main/iopaint/model/lama.py) 核验。也可以把上游权重放到 `models/big-lama.pt`。

```bash
uv pip install --python .venv/bin/python httpx
.venv/bin/python -m unittest discover -s tests -v
```
