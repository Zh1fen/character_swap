# 奶娃动作迁移技术自学手册

[交互版](../export/Study.html) 和 [打印版](../export/Study.pdf) 共用三份正文。notes.txt 讲基础和人体感知，synthesis.txt 讲角色渲染和两段样片，practice.txt 讲工程、复现实验和答辩。每页第一行依次为章节、标题、对应演示页和源码符号，用竖线分隔。正文用 === 分页。修改内容后单独构建手册，不会改动 Show.html。

在包含版本 0c2ae69 的完整 Git 仓库中安装 Playwright 与 Chromium。在仓库根目录执行以下命令。

```bash
python -m pip install playwright
python -m playwright install chromium
python presentation/study/build.py
```

脚本从固定版本查找函数行号，使用演示的本地媒体，内嵌数据和图片，离线测试两个交互控件和页脚间距。建议使用 Noto Sans CJK SC。字体不同会影响分页。若要切换代码版本，需一起复查正文阈值和样片结果。

## 数字来源

- [样片来源与帧号约定](../README.md)。坤舞与闪身步的分析取自原始片段，不从压缩后的左右对照视频反推。工作尺寸均为 640 × 480，SAM 3 Tracker，手册中的帧号从 1 开始。
- 复算时在 scripts/render_showcase.py 的 make_comparison 中，完成 people 列表后调用 complete(people)。结果是调整奶娃比例之前的稳定姿态。samples.json 的 step 每行依次是躯干长度、左右踝横坐标差的绝对值、髋中心 x、髋中心 y，单位为像素，保留两位小数。第 03 页的面积为第 27 帧 person.mask.sum()。第 12 页的地面取所有掩码最下方 y 值的第 90 百分位，三帧窗口使用下标 117、118、119。不同设备和权重可能产生小幅偏差。
- samples.json 的 mesh 是用以下教学输入计算的顶点，不是人工描画的示意线，也不是舞者的真实肘部标注。

```python
import numpy as np
from core.skinning import limb_mesh

joints = np.array([[40, 55], [252, 55], [421, 144]])
vertices = limb_mesh(joints, np.array([29, 22, 16]), False).vertices
print(vertices.round(2).tolist())
```

- 75 帧方向实验和四段 331 帧统计见 [早期样片口径](../README.md#早期样片和实验口径)。30 帧性能表见 [项目 README](../../README.md#30-帧性能对照)。手册保留历史测量，没有把它们当成新模型的跑分。
