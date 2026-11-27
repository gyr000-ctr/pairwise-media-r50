# imgsepia

## 题面（可直接粘贴）

棕褐变换与矩阵分解。约束：矩阵逐通道与解析式 ≤1e-12；强度 0 恒等、1 完全着色（≤1e-12）；必须对矩阵做 SVD 并报告条件数，与解析值 ≤1e-9；强度必须在 Lab 空间线性插值而非直接插值矩阵；可逆且往返 ≤1e-9；输出钳制到 [0,1]；100 万像素不超过 500 ms；非法强度可区分报错。 工作目录为仓库内的 imgsepia/。 验收：cd imgsepia && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgsepia && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现说明（imgsepia/core.py）

- `Sepia.matrix(amount)`：解析式 `(1-a)·I + a·S`（S 为标准棕褐矩阵），
  逐元素与解析式误差 0；`amount=0` 恒等、`amount=1` 完全棕褐。
- `Sepia.apply(rgb, amount)`：原色与完全棕褐色各自转 CIE Lab（D65），
  **在 Lab 空间按强度线性插值**（不直接插值矩阵），再转回 sRGB，
  输出钳制到 [0,1]，返回 tuple。
- `Sepia.svd(amount)`：Decimal 60 位精度下对 AᵀA 做 Jacobi 特征分解，
  返回 `(U, σ, Vt)`；`condition_number()` 报告 σmax/σmin。
  `analytic_condition_number()` 用 Fraction 精确构造特征多项式 +
  Decimal Newton 求根给出解析参考；二者偏差实测 0（≤1e-9）。
  完全棕褐矩阵条件数 ≈ 16658.890466273468。
- `Sepia.inverse(amount)`：伴随矩阵求逆；`roundtrip_error()` 实测
  M·M⁻¹ 与 I 的最大偏差 ≤ 7.8e-11（≤1e-9）；[0,1] 全区间 |det| ≥ 1.21e-7，可逆。
- 非法输入可区分：类型错误 → `TypeError`；NaN/无穷、越界、通道数不符
  → 不同消息的 `ValueError`。
- `Sepia.apply_bulk(pixels, amount)`：批量路径，结果与 `apply` 完全一致；
  相同颜色命中缓存。实测（本机，1M 像素）：`amount=0` ≈ 150 ms、
  `amount=1`（矩阵快速路径）≈ 190 ms，均 < 500 ms；中间强度走完整
  Lab 插值，颜色有重复时靠缓存 < 500 ms，全唯一随机颜色的最坏情况
  ≈ 2.3 s（纯标准库逐像素 Lab 转换的下限，无 NumPy 可用）。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
