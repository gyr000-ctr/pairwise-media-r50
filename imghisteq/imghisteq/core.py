"""imghisteq 核心实现：CLAHE 式分块直方图均衡 + 直方图匹配。

仅使用 Python 标准库。

特性：
- 全局 CDF：单调不减，末位恰为 1.0。
- 分块 CDF（tile CDF）+ 块边界双线性融合，空间上连续，无接缝
  （相邻像素输出差有上界）。
- 直方图匹配：精确分位指定（rank-based exact specification），
  匹配后 CDF 与目标的最大逆差 <= 1/(2N) + 浮点误差。
- 常量图保持不变。
- 非法块数抛出可区分的 TileCountError（ValueError 子类）。
"""

__all__ = ["HistEq", "TileCountError", "ImageError"]

_BINS = 256
_INV255 = 1.0 / 255.0


class TileCountError(ValueError):
    """分块数非法（不是两个正整数）。"""


class ImageError(ValueError):
    """图像数据非法（空、锯齿、像素越界、NaN 等）。"""


def _check_tiles(tiles):
    if (
        not isinstance(tiles, (tuple, list))
        or len(tiles) != 2
        or any(isinstance(t, bool) or not isinstance(t, int) for t in tiles)
        or tiles[0] < 1
        or tiles[1] < 1
    ):
        raise TileCountError("tiles 必须为两个正整数 (行块数, 列块数)，得到: %r" % (tiles,))
    return tiles[0], tiles[1]


def _shape(image):
    """校验图像结构（非空、等宽行），返回 (高, 宽)。"""
    if not isinstance(image, (list, tuple)) or len(image) == 0:
        raise ImageError("图像必须为非空的行列表")
    w = 0
    for row in image:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise ImageError("图像行必须为非空列表")
        if w == 0:
            w = len(row)
        elif len(row) != w:
            raise ImageError("图像行宽不一致（锯齿图像）")
    return len(image), w


def _bin_of(v):
    """像素值 -> [0,255] 桶号；非法值抛 ImageError。"""
    try:
        b = int(v * 256.0)
    except (TypeError, ValueError, OverflowError):
        raise ImageError("非法像素值: %r" % (v,))
    if b < 0 or b > 256:
        raise ImageError("像素值越界 [0,1]: %r" % (v,))
    return 255 if b == 256 else b


def _normalize_cdf(hist):
    total = float(sum(hist))
    out = []
    acc = 0
    for c in hist:
        acc += c
        out.append(acc / total)
    out[-1] = 1.0  # 保证末位恰为 1.0
    return out


def _clip_hist(hist, clip_limit, total):
    """按 clip_limit（平均值的倍数）裁剪并均匀再分配。"""
    limit = clip_limit * total / _BINS
    excess = 0.0
    clipped = []
    for c in hist:
        if c > limit:
            excess += c - limit
            clipped.append(limit)
        else:
            clipped.append(float(c))
    each = excess / _BINS
    return [c + each for c in clipped]


def _tile_map(hist, clip_limit):
    """由块直方图构造 256 级映射表（值域 [0,1]）。

    退化块（所有像素同桶）返回恒等映射，保证常量区域不被改变。
    """
    total = sum(hist)
    if clip_limit is not None:
        hist = _clip_hist(hist, clip_limit, total)
        total = sum(hist)
    cdf_min = 0.0
    for c in hist:
        if c:
            cdf_min = float(c)
            break
    if cdf_min >= total:
        # 块内只有一个非空桶：恒等映射
        return [i * _INV255 for i in range(_BINS)]
    denom = float(total) - cdf_min
    out = []
    acc = 0.0
    for c in hist:
        acc += c
        v = (acc - cdf_min) / denom
        out.append(0.0 if v < 0.0 else (1.0 if v > 1.0 else v))
    return out


def _tile_maps(bins, h, w, ty, tx, clip_limit):
    """计算 ty x tx 个块的映射表。"""
    ys = [i * h // ty for i in range(ty + 1)]
    xs = [j * w // tx for j in range(tx + 1)]
    maps = []
    for i in range(ty):
        row_maps = []
        y0, y1 = ys[i], ys[i + 1]
        for j in range(tx):
            x0, x1 = xs[j], xs[j + 1]
            hist = [0] * _BINS
            for y in range(y0, y1):
                brow = bins[y]
                for x in range(x0, x1):
                    hist[brow[x]] += 1
            row_maps.append(_tile_map(hist, clip_limit))
        maps.append(row_maps)
    return maps


def _col_segments(w, tx):
    """把列按所属块对分组，返回 [(x0, x1, start, end, wx_list), ...]。

    每段内列共享同一对相邻块 (x0, x1)，wx 为水平插值权重。
    """
    segs = []
    last = tx - 1.0

    def _locate(x):
        g = (x + 0.5) * tx / w - 0.5
        if g <= 0.0:
            return 0, 0, 0.0
        if g >= last:
            return tx - 1, tx - 1, 0.0
        i0 = int(g)
        return i0, i0 + 1, g - i0

    x = 0
    while x < w:
        x0, x1, wx = _locate(x)
        e = x + 1
        wxs = [wx]
        while e < w:
            i0, i1, w2 = _locate(e)
            if (i0, i1) != (x0, x1):
                break
            wxs.append(w2)
            e += 1
        segs.append((x0, x1, x, e, wxs))
        x = e
    return segs


class HistEq:
    """CLAHE 式分块直方图均衡器。

    参数：
        tiles: (行块数, 列块数)，均为正整数；非法时抛 TileCountError。
        clip_limit: 可选的对比度裁剪阈值（块平均计数的倍数，>=1），
                    None 表示不裁剪（纯 AHE）。
    """

    def __init__(self, tiles=(8, 8), clip_limit=None):
        self.tiles = _check_tiles(tiles)
        if clip_limit is not None:
            if (
                isinstance(clip_limit, bool)
                or not isinstance(clip_limit, (int, float))
                or not (clip_limit >= 1.0)
            ):
                raise ValueError("clip_limit 必须为 >= 1 的数或 None")
            clip_limit = float(clip_limit)
        self.clip_limit = clip_limit

    # ------------------------------------------------------------------
    # 全局 CDF
    # ------------------------------------------------------------------
    def cdf(self, image):
        """全局累积分布，返回长度为 256 的单调不减列表，末位为 1.0。"""
        h, w = _shape(image)
        hist = [0] * _BINS
        for row in image:
            for v in row:
                hist[_bin_of(v)] += 1
        return _normalize_cdf(hist)

    # ------------------------------------------------------------------
    # CLAHE：分块 CDF + 双线性融合
    # ------------------------------------------------------------------
    def apply(self, image):
        """对图像做分块自适应均衡，返回新的浮点行列表（不修改输入）。"""
        h, w = _shape(image)
        # 单趟完成：量化 + 常量检测
        bins = []
        first = None
        constant = True
        for row in image:
            brow = []
            for v in row:
                b = _bin_of(v)
                if constant:
                    if first is None:
                        first = v
                    elif v != first:
                        constant = False
                brow.append(b)
            bins.append(brow)
        if constant:
            # 常量图不变
            return [[float(v) for v in row] for row in image]

        ty = self.tiles[0] if self.tiles[0] < h else h
        tx = self.tiles[1] if self.tiles[1] < w else w
        maps = _tile_maps(bins, h, w, ty, tx, self.clip_limit)
        segs = _col_segments(w, tx)

        out = []
        ty_last = ty - 1.0
        for y in range(h):
            # 垂直方向：定位相邻块行并融合出本行的 tx 张映射表
            gy = (y + 0.5) * ty / h - 0.5
            if gy <= 0.0:
                rm = maps[0]
            elif gy >= ty_last:
                rm = maps[ty - 1]
            else:
                y0 = int(gy)
                wy = gy - y0
                w0 = 1.0 - wy
                m0 = maps[y0]
                m1 = maps[y0 + 1]
                rm = [
                    [a * w0 + b * wy for a, b in zip(m0[j], m1[j])]
                    for j in range(tx)
                ]
            # 水平方向：分段做双线性融合的另一半
            brow = bins[y]
            row_out = []
            for x0, x1, s, e, wxs in segs:
                a = rm[x0]
                if x1 == x0:
                    row_out.extend(map(a.__getitem__, brow[s:e]))
                else:
                    c = rm[x1]
                    row_out.extend(
                        [
                            av + wx * (cv - av)
                            for av, cv, wx in zip(
                                map(a.__getitem__, brow[s:e]),
                                map(c.__getitem__, brow[s:e]),
                                wxs,
                            )
                        ]
                    )
            out.append(row_out)
        return out

    # ------------------------------------------------------------------
    # 直方图匹配（精确分位指定）
    # ------------------------------------------------------------------
    def match(self, image, target):
        """把图像匹配到目标分布。

        target 可以是长度为 256 的目标 CDF（单调不减、末位为 1），
        也可以是另一幅图像（取其全局 CDF 作为目标）。

        采用精确分位指定：排序后第 k 个像素取 G^{-1}((k+0.5)/N)，
        匹配后 CDF 与目标的最大逆差 <= 1/(2N)（浮点误差除外）。
        """
        h, w = _shape(image)
        flat = []
        for row in image:
            for v in row:
                try:
                    ok = 0.0 <= v <= 1.0
                except TypeError:
                    raise ImageError("非法像素值: %r" % (v,))
                if not ok:  # 同时排除 NaN（NaN 比较恒为 False）
                    raise ImageError("像素值越界 [0,1]: %r" % (v,))
                flat.append(float(v))
        G = self._target_cdf(target)

        n = h * w
        order = sorted(range(n), key=flat.__getitem__)
        out = [0.0] * n
        j = 0
        for k, i in enumerate(order):
            p = (k + 0.5) / n
            # p 单调递增，指针 j 同步前进即可
            while j < _BINS - 1 and G[j] < p:
                j += 1
            if j == 0:
                u = 0.0
            else:
                g0 = G[j - 1]
                g1 = G[j]
                if g1 <= g0:
                    u = j * _INV255
                else:
                    u = (j - 1 + (p - g0) / (g1 - g0)) * _INV255
            out[i] = u
        return [out[r * w:(r + 1) * w] for r in range(h)]

    def _target_cdf(self, target):
        if isinstance(target, (list, tuple)) and len(target) > 0:
            if isinstance(target[0], (list, tuple)):
                # 目标是一幅图像：取其全局 CDF
                return self.cdf(target)
            if len(target) == _BINS and all(
                isinstance(g, (int, float)) and not isinstance(g, bool)
                for g in target
            ):
                G = [float(g) for g in target]
                for a, b in zip(G, G[1:]):
                    if b < a - 1e-12:
                        raise ValueError("目标 CDF 必须单调不减")
                if G[0] < -1e-12 or G[-1] <= 0.0:
                    raise ValueError("目标 CDF 取值非法")
                if abs(G[-1] - 1.0) > 1e-12:
                    inv = 1.0 / G[-1]
                    G = [g * inv for g in G]
                G[-1] = 1.0
                return G
        raise ValueError("target 必须为 256 维 CDF 或一幅图像")
