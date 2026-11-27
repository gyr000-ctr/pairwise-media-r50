# imghisteq

## 题面（可直接粘贴）

分块直方图均衡（CLAHE 式）。约束：全局 CDF 单调（≤1e-12）；必须实现分块 CDF 并在块边界双线性融合，融合后相邻像素差有上界（无接缝）；必须支持直方图匹配到目标分布，匹配后 CDF 与目标逆差 ≤1e-6；常量图不变（≤1e-12）；100 万像素不超过 600 ms；非法块数可区分报错。 工作目录为仓库内的 imghisteq/。 验收：cd imghisteq && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imghisteq && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
