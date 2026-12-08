# 角色迁移

上传一张单人全身照，让另一种角色跟着原人物的姿态站进原场景。界面并排展示直接覆盖和背景修补后的结果，也能查看人体轮廓、关节和需要修补的像素。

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
- 页面内置机器人、宇航员，以及海边战士式和河边树式两张[真实照片](assets/README.md)。点击照片示例，再点「替换人物」。

## 如何处理

1. [MediaPipe Pose](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) 检出关节。用关键点构造提示框，交给 [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) 提取原人物轮廓。
2. 内置角色的身体部件沿目标骨架摆放。单张图片素材先整体定位，再用关节约束连续变形，同时保护五官区域。换角色时，可复用同一张照片的骨架和掩码。
3. 原人物掩码覆盖的区域视为未知，避免直接用旧衣服颜色补洞。OpenCV Telea 生成背景候选，程序只在新角色仍露出原位置的地方回写，然后做 Alpha 合成。直接覆盖模式采用同一张角色图层，方便核对背景修补的影响。

当前实现更适合单人正面或侧前方照片。交叉手臂、被挡住的肢体和复杂背景会影响轮廓及修补质量。单张角色图采用有限幅度的二维形变以保留原造型，原人物和素材姿势差异大时只能部分跟随。纹理或线条被大面积遮住时，Telea 可能产生拉伸和断线。

```bash
.venv/bin/python -m unittest discover -s tests -v
```
