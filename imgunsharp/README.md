# imgunsharp

## 题面（可直接粘贴）

多尺度反锐化（DoG 金字塔）。约束：增强量由高斯金字塔相邻层差分给出，尺度数可配；必须限制 halo——锐化后像素值超出原始 [min,max] 的量 ≤超调上限；阈值以下不增强（≤1e-12）；单尺度结果与 USM 定义一致（≤1e-9）；常量图不变；100 万像素不超过 700 ms；非法半径可区分报错。 工作目录为仓库内的 imgunsharp/。 验收：cd imgunsharp && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgunsharp && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
