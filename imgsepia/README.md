# imgsepia

## 题面（可直接粘贴）

棕褐变换与矩阵分解。约束：矩阵逐通道与解析式 ≤1e-12；强度 0 恒等、1 完全着色（≤1e-12）；必须对矩阵做 SVD 并报告条件数，与解析值 ≤1e-9；强度必须在 Lab 空间线性插值而非直接插值矩阵；可逆且往返 ≤1e-9；输出钳制到 [0,1]；100 万像素不超过 500 ms；非法强度可区分报错。 工作目录为仓库内的 imgsepia/。 验收：cd imgsepia && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgsepia && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
