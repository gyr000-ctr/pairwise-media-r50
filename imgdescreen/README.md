# imgdescreen

## 题面（可直接粘贴）

去网纹（频域陷波）。约束：必须实现可分离 DFT，与朴素二维 DFT 对照 ≤1e-9；陷波后目标频率能量下降 ≥10 dB 而通带频率能量变化 ≤1 dB；陷波半径可配且不越界；往返变换误差 ≤1e-9；100 万像素不超过 900 ms；非法频率可区分报错。 工作目录为仓库内的 imgdescreen/。 验收：cd imgdescreen && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgdescreen && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
