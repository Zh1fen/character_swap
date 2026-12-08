# 角色迁移

上传一张单人全身照，在原位置放入另一个角色。可以选择「跟随原图姿态」或「保留素材姿态」。页面还可查看直接覆盖结果、人体关节和补洞区域。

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

## 素材和示例

- 把自定义角色图片放到 [roles/](roles/README.md)，再点「刷新素材目录」。推荐四肢分开的全身透明 PNG。程序会尝试自动找关节，也可通过同名 JSON 给卡通人物指定坐标。
- 页面内置机器人、宇航员，以及海边战士式和河边树式两张[真实照片](assets/README.md)。选择照片、角色和姿态后，点击「替换人物」。选择「保留素材姿态」时，已有透明通道的图片可以直接等比放置，无需角色关节标注。

## 如何处理

1. [MediaPipe Pose](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) 检出关节。用关键点构造提示框，交给 [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) 提取原人物轮廓。
2. 「跟随原图姿态」沿目标骨架摆放内置角色，普通图片用关节约束连续变形并保护五官。「保留素材姿态」按原人物的位置、可见高度和脚底做等比缩放及平移，保留素材形状。
3. 原人物掩码覆盖的区域视为未知，避免用旧衣服当参考。默认用 [LaMa](https://github.com/advimman/lama) 补全背景，在新角色仍露出原位置的地方回写。相同照片换角色时复用补好的背景。设置里可以切回 OpenCV Telea 做对照。

当前实现更适合单人正面或侧前方照片。单张素材图在姿势差异很大时只能部分跟随。大块遮挡后面的纹理和线条是根据可见背景推测出来的，阴影和复杂遮挡仍可能留下痕迹。LaMa 首次使用会下载约 196 MiB 的 TorchScript 权重，程序会按 [IOPaint 上游校验值](https://github.com/Sanster/IOPaint/blob/main/iopaint/model/lama.py) 核验。也可以把上游权重放到 `models/big-lama.pt`。

```bash
.venv/bin/python -m unittest discover -s tests -v
```
