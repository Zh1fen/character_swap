# 让角色跟着人动

这套计算机视觉课程汇报使用 [reveal.js 5.2.1](https://github.com/hakimel/reveal.js/tree/5.2.1)，共 12 页。两位讲者各讲 6 页，建议各用 3 分 20 秒，另留时间回答问题。

## 放映与提交

- [单文件演示](export/Show.html) 已内嵌脚本、样式和视频。在 GitHub 打开文件后选择 Download raw file，保存到本机，用 Edge 或 Chrome 打开。投影电脑只需带上这一个 HTML。
- [静态幻灯片](export/Slides.pdf) 用同一时刻的画面代替视频，适合提交或打印。
- [双人讲稿](export/Talk.pdf) 包含逐页台词、换人衔接、答辩问题和素材出处。

## 两位讲者的分工

| 讲者 | 页码 | 内容 | 单人讲稿 |
| --- | --- | --- | --- |
| 成员 A | 1–6 | 开场、人体检测与分割、骨架估计、多人关联、鞋尖稳定和感知结果 | [人体感知](export/Talk-A.pdf) |
| 成员 B | 7–12 | 角色摆放、网格变形、背景修复、光照与接触阴影、转头取舍及多人合成 | [角色合成](export/Talk-B.pdf) |

第 6 页由 A 介绍每一帧传给 B 的 Person 记录。第 7 页由 B 接讲，用同一张河边树式照片对比保留素材姿势和跟随骨架的效果。全程只换一次讲者。每份个人讲稿都附有共用答辩备忘和素材出处。

按 E 修改的是当前浏览器中的显示姓名。移动到另一台电脑后可以重新输入姓名。

| 按键 | 功能 |
| --- | --- |
| 1、2 | 跳到人体感知或角色合成的章节开头。也可以点击封面上的讲者姓名 |
| E、F、S | 输入姓名、全屏、打开独立讲者窗口 |
| 方向键、O | 翻页、总览 |
| V | 播放或暂停当前视频 |
| 逗号、句号 | 视频后退或前进一帧，也可以拖动进度条 |
| 左右方括号 | 第 9 页切换背景修复前后，也可以拖动分界线 |
| T | 第 12 页切换骨架与合成结果 |
| H | 显示快捷键 |

## 修改并导出

直接打开 [index.html](index.html) 可以预览源码版本，保留同目录下的样式、脚本和媒体文件。每个 section 包含本页内容、讲解时长和讲者备注。修改备注后重新生成讲稿。额外的答辩内容在 [guide.template.html](guide.template.html)。

在本目录使用 Python 3.10 或更新版本。只打包单文件演示时不需要第三方 Python 库。

```bash
python build.py
```

在已安装 Microsoft Edge 的电脑上，以下命令还会生成两份 PDF 并检查源码版与离线版。其余平台可以先用 Playwright 安装 Chromium，运行时省略 --channel msedge。导出 PDF 的系统需安装中文字体，建议使用 Noto Sans SC 或微软雅黑。

```bash
python -m pip install playwright
python build.py --pdf --channel msedge
python check.py --channel msedge
```

## 样片和实验口径

基于项目版本 [f8a226f](https://github.com/Zh1fen/character_swap/tree/f8a226f) 的固定片段。第 2 页的骨架来自同一批 100 帧的人体分析。并排画面按帧拼入同一个视频文件，播放时共享一条时间轴。

| 片段 | 原片起点 | 时长 | 帧数 |
| --- | ---: | ---: | ---: |
| 现代舞 | 7 秒 | 4 秒 | 100 |
| 开合跳 | 6 秒 | 3 秒 | 75 |
| 查尔斯顿群舞 | 48 秒 | 2.5 秒 | 60 |
| 黑白单人舞 | 4 秒 | 4 秒 | 96 |

第 4 页中，原片和逐帧骨架同步播放。[群舞合成对照](media/group.mp4) 可在答疑时补充播放。

第 5 页的对照固定同一批姿态，只改变传入 `_terminal_direction` 的鞋尖方向提示。75 帧均有有效方向。相邻帧中左脚水平朝向切换的次数分别为 7 次和 2 次，不能直接换算成错误率。

第 6 页的 632 条记录按每人每帧计数，来源为四个片段平滑前的逐帧人体分析。对每帧的 `people` 求长度并累加得到总条数，累加 `person.pose is not None` 得到 629 条有初始姿态的记录。黑白单人舞的第 27、28、32 帧初始姿态为空，视频后处理会尝试填补短时缺失。这里没有人工真值，不能解读为检测或姿态准确率。

封面保留项目角色 dot-naiwa-0204.png 的透明原图。媒体目录只包含本次展示所需的文件。照片、视频的作者及链接见每页的讲者备注和讲稿末页。[查尔斯顿群舞](https://commons.wikimedia.org/wiki/File:Charleston-dance.webm) 来自 ARTSEDGE The Kennedy Center，采用 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)，展示片段做了截取、裁剪、静音、慢放和人物替换。框架的 MIT 许可见 [vendor/LICENSE](vendor/LICENSE)。
