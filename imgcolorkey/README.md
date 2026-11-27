# imgcolorkey

## 题面（可直接粘贴）

色键抠像（YCbCr 椭圆距离）。约束：键色邻域的色度协方差必须由样本估计，椭圆距离用马氏距离且与解析式 ≤1e-9；硬阈值内 alpha=0、外 alpha=1，软边用 smoothstep 且对距离单调不减（≤1e-12）；键色自身 alpha 必为 0；协方差奇异时报错；100 万像素不超过 600 ms；非法阈值顺序可区分报错。 工作目录为仓库内的 imgcolorkey/。 验收：cd imgcolorkey && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgcolorkey && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
