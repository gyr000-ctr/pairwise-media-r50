"""imgunsharp 核心 API（仅标准库）。

多尺度反锐化（DoG 金字塔）：

* 高斯金字塔 ``G0 = image``，``G(i+1) = blur(G(i), radius_i)``；
* 每个尺度上的增强量是该层与下一层的差分（DoG）``G(i) - G(i+1)``；
* 尺度数可配：``Unsharp(radius, amount, threshold, scales=N)`` 使用半径
  ``radius, 2*radius, 4*radius, ...`` 的 N 层金字塔；也可以直接把半径序列
  （如 ``[1, 2, 4]``）交给 ``radius``，此时尺度数由序列长度决定；
* 锐化结果被限制在原始像素范围 ``[min, max]`` 内（可选的超调上限
  ``overshoot`` 允许向外放宽该范围），因此不会产生 halo 溢出；
* DoG 差分绝对值不超过 ``threshold`` 的像素保持不变。

单尺度（``scales=1``）时 DoG 差分就是 ``image - blur(image)``，结果严格等于
经典 USM 定义 ``image + amount * (image - blur(image))``（裁剪前）。

实现只使用标准库：内部把图像展平为行优先的一维列表，水平 / 垂直两个方向
都用切片和 ``zip`` 在 C 层批量运算；等高/等宽退化情形不会退化成逐像素循环。
"""

import math
from itertools import chain

__all__ = [
    "Unsharp",
    "UnsharpError",
    "RadiusError",
    "AmountError",
    "ThresholdError",
    "ImageError",
]


# ---------------------------------------------------------------------------
# 错误类型：全部继承 ValueError，便于调用方用 ValueError 统一捕获，同时又能
# 按子类区分是哪个参数非法。
# ---------------------------------------------------------------------------


class UnsharpError(ValueError):
    """参数或输入非法。"""


class RadiusError(UnsharpError):
    """半径非法。"""


class AmountError(UnsharpError):
    """增强量非法。"""


class ThresholdError(UnsharpError):
    """阈值非法。"""


class ImageError(UnsharpError):
    """输入图像非法。"""


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_float(value, exc, name):
    if not _is_number(value):
        raise exc("%s 必须是实数，收到 %r" % (name, type(value).__name__))
    result = float(value)
    if not math.isfinite(result):
        raise exc("%s 必须是有限实数" % name)
    return result


def _positive_int(value, exc, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise exc("%s 必须是正整数" % name)
    if value < 1:
        raise exc("%s 必须 >= 1" % name)
    return value


# ---------------------------------------------------------------------------
# 图像校验 / 形状转换
# ---------------------------------------------------------------------------


def _validate_image(image):
    """校验图像并展平为 float 一维列表。

    返回 ``(flat, height, width, low, high)``。拒绝空图、非矩形、非数值、
    NaN / Inf。
    """
    if isinstance(image, (str, bytes)) or not hasattr(image, "__len__"):
        raise ImageError("image 必须是二维序列")
    try:
        height = len(image)
    except TypeError:
        raise ImageError("image 必须是二维序列") from None
    if height == 0:
        raise ImageError("image 不能为空")

    # 先做结构检查（行必须是序列、矩形），再一次性 float 化展平
    try:
        rows = list(image)
    except TypeError:
        raise ImageError("image 必须是二维序列") from None
    width = None
    parts = []
    for row in rows:
        if isinstance(row, (str, bytes)) or not hasattr(row, "__len__"):
            raise ImageError("image 的每一行必须是序列")
        try:
            row_len = len(row)
        except TypeError:
            raise ImageError("image 的每一行必须是序列") from None
        if width is None:
            width = row_len
            if width == 0:
                raise ImageError("image 不能包含空行")
        elif row_len != width:
            raise ImageError("image 必须是矩形（各行等长）")
        parts.append(row)

    # float() 会把 bool 转成 0.0/1.0（可接受），非数值抛 TypeError/ValueError。
    # 用 chain + map 在 C 层一次性展平：竖条图不会退化成逐行拷贝。
    try:
        flat = list(map(float, chain.from_iterable(parts)))
    except (TypeError, ValueError):
        raise ImageError("像素必须是实数") from None

    # 用 C 层实现一次性检查有限性
    if not all(map(math.isfinite, flat)):
        raise ImageError("像素不能是 NaN 或无穷大")

    low = min(flat)
    high = max(flat)
    return flat, height, width, low, high


def _reshape(flat, height, width):
    """把行优先一维列表还原成二维列表。"""
    if width == 1:
        return [[value] for value in flat]
    if height == 1:
        return [list(flat)]
    return [flat[index * width:(index + 1) * width] for index in range(height)]


def _transpose_flat(flat, height, width):
    """返回转置矩阵的行优先一维列表以及新的 ``(height, width)``。

    退化到单行 / 单列时直接复用原缓冲区（行优先布局恰好相同），不复制。
    """
    if height == 1 or width == 1:
        return flat, width, height
    columns = [flat[index::width] for index in range(width)]
    return list(chain.from_iterable(columns)), width, height


# ---------------------------------------------------------------------------
# 高斯核与可分离卷积
# ---------------------------------------------------------------------------


def _gaussian_weights(radius):
    """截断高斯核（半径 = radius，sigma = radius / 3，归一化）。"""
    sigma = radius / 3.0
    denom = 2.0 * sigma * sigma
    weights = [math.exp(-(offset * offset) / denom) for offset in range(radius + 1)]
    total = weights[0] + 2.0 * sum(weights[1:])
    return [weight / total for weight in weights]


def _blur_flat_landscape(flat, height, width, weights):
    """行优先缓冲区上的可分离高斯卷积（要求 ``height <= width``）。

    边界采用复制填充。水平方向逐行切片相加，垂直方向整段切片相加，
    每个方向只有 ``radius`` 次 Python 层循环。
    """
    radius = len(weights) - 1
    center = weights[0]

    # ---- 水平方向：逐行 ----
    horizontal = []
    if radius == 1:
        side = weights[1]
        for index in range(height):
            start = index * width
            row = flat[start:start + width]
            padded = [row[0]] + row + [row[-1]]
            horizontal.extend(
                [
                    center * value + side * (left + right)
                    for value, left, right in zip(row, padded[:-2], padded[2:])
                ]
            )
    else:
        last = width + radius
        for index in range(height):
            start = index * width
            row = flat[start:start + width]
            padded = [row[0]] * radius + row + [row[-1]] * radius
            acc = [center * value for value in row]
            offset = 1
            while offset + 1 <= radius:
                weight_a = weights[offset]
                weight_b = weights[offset + 1]
                left_a = padded[radius - offset:last - offset]
                right_a = padded[radius + offset:last + offset]
                left_b = padded[radius - offset - 1:last - offset - 1]
                right_b = padded[radius + offset + 1:last + offset + 1]
                acc = [
                    value + weight_a * (left_a_v + right_a_v)
                    + weight_b * (left_b_v + right_b_v)
                    for value, left_a_v, right_a_v, left_b_v, right_b_v
                    in zip(acc, left_a, right_a, left_b, right_b)
                ]
                offset += 2
            if offset <= radius:
                weight = weights[offset]
                left = padded[radius - offset:last - offset]
                right = padded[radius + offset:last + offset]
                acc = [
                    value + weight * (lo + hi)
                    for value, lo, hi in zip(acc, left, right)
                ]
            horizontal.extend(acc)

    if height == 1:
        return horizontal

    # ---- 垂直方向：整段处理 ----
    total = height * width
    if radius:
        padded = horizontal[:width] * radius + horizontal + horizontal[-width:] * radius
    else:  # 半径 0 是恒等核（构造时已禁止，这里只是防御）
        padded = horizontal
    base = radius * width
    if radius == 1:
        side = weights[1]
        return [
            center * value + side * (lo + hi)
            for value, lo, hi in zip(
                padded[base:base + total],
                padded[base - width:base - width + total],
                padded[base + width:base + width + total],
            )
        ]
    if radius == 2:
        near, far = weights[1], weights[2]
        return [
            center * value + near * (up1 + down1) + far * (up2 + down2)
            for value, up1, down1, up2, down2 in zip(
                padded[base:base + total],
                padded[base - width:base - width + total],
                padded[base + width:base + width + total],
                padded[base - 2 * width:base - 2 * width + total],
                padded[base + 2 * width:base + 2 * width + total],
            )
        ]
    acc = [center * value for value in padded[base:base + total]]
    # 成对累加相邻的偏移量：每个 Python 层的遍历处理两层抽头
    offset = 1
    while offset + 1 <= radius:
        weight_a = weights[offset]
        weight_b = weights[offset + 1]
        up_a = padded[base - offset * width:base - offset * width + total]
        down_a = padded[base + offset * width:base + offset * width + total]
        up_b = padded[base - (offset + 1) * width:base - (offset + 1) * width + total]
        down_b = padded[base + (offset + 1) * width:base + (offset + 1) * width + total]
        acc = [
            value + weight_a * (up_a_v + down_a_v) + weight_b * (up_b_v + down_b_v)
            for value, up_a_v, down_a_v, up_b_v, down_b_v
            in zip(acc, up_a, down_a, up_b, down_b)
        ]
        offset += 2
    if offset <= radius:
        weight = weights[offset]
        up = padded[base - offset * width:base - offset * width + total]
        down = padded[base + offset * width:base + offset * width + total]
        acc = [
            value + weight * (lo + hi)
            for value, lo, hi in zip(acc, up, down)
        ]
    return acc


def _blur_stack_flat(flat, height, width, weight_sets):
    """依次做多层高斯模糊，返回与原图同朝向的行优先一维列表。"""
    if height > width:
        flat, work_height, work_width = _transpose_flat(flat, height, width)
        swapped = True
    else:
        work_height, work_width = height, width
        swapped = False

    for weights in weight_sets:
        flat = _blur_flat_landscape(flat, work_height, work_width, weights)

    if swapped:
        flat, _, _ = _transpose_flat(flat, work_height, work_width)
    return flat


def _blend_flat(flat, blurred, low, high, amount, threshold):
    """阈值门控 + 增强 + halo 裁剪，全部在展平缓冲区上完成。"""
    return [
        base
        if -threshold <= (delta := base - smooth) <= threshold
        else (low if (value := base + amount * delta) < low
              else (high if value > high else value))
        for base, smooth in zip(flat, blurred)
    ]


# ---------------------------------------------------------------------------
# 公共 API
# ---------------------------------------------------------------------------


class Unsharp:
    def __init__(self, radius, amount, threshold, scales=1, overshoot=0.0):
        """构造。

        radius     : 正整数（高斯核半径），或正整数序列（每个尺度一个半径）。
        amount     : 增强量，>= 0。
        threshold  : 阈值，>= 0；DoG 差分绝对值不超过阈值时不增强。
        scales     : 尺度数，仅当 radius 为单个整数时生效；第 i 层半径为
                     ``radius * 2**i``。
        overshoot  : 允许超出原始 [min, max] 的最大量，>= 0；默认 0 表示严格
                     限制在原始范围内。
        """
        if isinstance(radius, (list, tuple)):
            radii = [_positive_int(item, RadiusError, "半径") for item in radius]
            if not radii:
                raise RadiusError("半径序列不能为空")
            if scales != 1 and scales != len(radii):
                raise RadiusError("scales 与半径序列长度不一致")
        else:
            radius = _positive_int(radius, RadiusError, "半径")
            if not isinstance(scales, int) or isinstance(scales, bool):
                raise RadiusError("scales 必须是正整数")
            if scales < 1:
                raise RadiusError("scales 必须 >= 1")
            radii = [radius * (2 ** index) for index in range(scales)]

        amount = _finite_float(amount, AmountError, "amount")
        if amount < 0.0:
            raise AmountError("amount 必须 >= 0")

        threshold = _finite_float(threshold, ThresholdError, "threshold")
        if threshold < 0.0:
            raise ThresholdError("threshold 必须 >= 0")

        overshoot = _finite_float(overshoot, ThresholdError, "overshoot")
        if overshoot < 0.0:
            raise ThresholdError("overshoot 必须 >= 0")

        self.radius = radii[0] if len(radii) == 1 else tuple(radii)
        self.amount = amount
        self.threshold = threshold
        self.scales = len(radii)
        self.overshoot = overshoot
        self.radii = tuple(radii)
        self._weights = tuple(_gaussian_weights(item) for item in radii)

    # -- 内部 ---------------------------------------------------------------

    def _blurred_flat(self, flat, height, width):
        """金字塔最深一层 ``G(n)`` 的展平缓冲区。"""
        return _blur_stack_flat(flat, height, width, self._weights)

    # -- 公共 ---------------------------------------------------------------

    def blur(self, image):
        """高斯模糊（多尺度时返回金字塔最深一层图像）。"""
        flat, height, width, _, _ = _validate_image(image)
        blurred = self._blurred_flat(flat, height, width)
        return _reshape(blurred, height, width)

    def apply(self, image):
        """增强并返回新图像（不修改入参）。

        记高斯金字塔 ``G0 = image``、``G(i+1) = blur(G(i))``，则各相邻层
        DoG 差分之和为

            sum_i (G(i) - G(i+1)) = G0 - G(n),

        正是反锐化所用的细节信号；乘上 ``amount`` 后加到原图上，并限制在
        原始 ``[min, max]``（可被 ``overshoot`` 放宽）内以消除 halo 溢出。
        差分绝对值不超过 ``threshold`` 的像素原样保留。
        """
        flat, height, width, low, high = _validate_image(image)
        low -= self.overshoot
        high += self.overshoot

        blurred = self._blurred_flat(flat, height, width)
        result = _blend_flat(flat, blurred, low, high, self.amount, self.threshold)
        return _reshape(result, height, width)
