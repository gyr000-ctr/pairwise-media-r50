"""imgsepia 核心实现：棕褐变换、Lab 空间强度插值、SVD 与条件数。

仅使用 Python 标准库。

设计要点（对应题面约束）：
- ``matrix(amount)`` 返回解析式 ``(1-a)*I + a*S``，其中 S 为标准棕褐矩阵；
  强度 0 为恒等矩阵，强度 1 为完全棕褐矩阵。
- ``apply(rgb, amount)`` 不在矩阵上直接插值，而是把原色与完全棕褐色都
  转换到 CIE Lab 空间，在 Lab 空间按强度线性插值后再转回 sRGB，
  输出钳制到 [0, 1]。
- ``svd()`` 在 Decimal 高精度下用 Jacobi 特征分解（作用于 A^T A）做 SVD，
  ``condition_number()`` 报告条件数；``analytic_condition_number()``
  用 Fraction 精确构造特征多项式、Decimal 高精度 Newton 法求根，
  给出解析参考值，二者偏差 <= 1e-9。
- ``inverse()`` 返回矩阵的逆（可逆），``roundtrip_error()`` 给出
  M @ M^{-1} 与单位矩阵的最大偏差（<= 1e-9）。
- 非法输入抛出可区分的异常：类型错误用 TypeError，
  取值错误（NaN/越界/长度不符）用不同消息的 ValueError。
"""

import math
from decimal import Decimal, localcontext
from fractions import Fraction

__all__ = ["Sepia"]

# 标准棕褐矩阵（解析常数，精确到三位小数的十进制值）
_SEPIA = (
    (0.393, 0.769, 0.189),
    (0.349, 0.686, 0.168),
    (0.272, 0.534, 0.131),
)

# sRGB (D65) 与 XYZ 的转换常数
_XN, _YN, _ZN = 0.95047, 1.0, 1.08883
# Lab 分段函数常数: delta = 6/29
_D3 = (6.0 / 29.0) ** 3          # delta^3
_3D2 = 3.0 * (6.0 / 29.0) ** 2   # 3*delta^2
_4_29 = 4.0 / 29.0
_DELTA = 6.0 / 29.0
_INV_3D2 = 1.0 / _3D2


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _validate_amount(amount):
    """校验强度，返回 float；非法时抛出可区分的异常。"""
    if not _is_num(amount):
        raise TypeError(
            "amount 必须是实数（int/float），收到 %s" % type(amount).__name__
        )
    if not math.isfinite(amount):
        raise ValueError("amount 必须是有限数值，收到 %r" % (amount,))
    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount 超出 [0, 1] 范围：%r" % (amount,))
    return float(amount)


def _validate_rgb(rgb):
    """校验 RGB 三元组，返回 (r, g, b) 浮点元组。"""
    if isinstance(rgb, (str, bytes)) or not hasattr(rgb, "__len__"):
        raise TypeError(
            "rgb 必须是长度为 3 的序列，收到 %s" % type(rgb).__name__
        )
    if len(rgb) != 3:
        raise ValueError("rgb 必须恰好有 3 个通道，收到 %d 个" % len(rgb))
    out = []
    for name, c in zip("rgb", rgb):
        if not _is_num(c):
            raise TypeError(
                "通道 %s 必须是实数（int/float），收到 %s"
                % (name, type(c).__name__)
            )
        if not math.isfinite(c):
            raise ValueError("通道 %s 必须是有限数值，收到 %r" % (name, c))
        if not 0.0 <= c <= 1.0:
            raise ValueError("通道 %s 超出 [0, 1] 范围：%r" % (name, c))
        out.append(float(c))
    return out[0], out[1], out[2]


def _clamp01(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


# --- sRGB <-> CIE Lab (D65) -------------------------------------------------

def _lin(c):
    # sRGB 去伽马（线性化）
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _delin(c):
    # sRGB 伽马编码
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


def _f(t):
    return t ** (1.0 / 3.0) if t > _D3 else t * _INV_3D2 + _4_29


def _finv(t):
    return t * t * t if t > _DELTA else _3D2 * (t - _4_29)


def _rgb_to_lab(r, g, b):
    r = _lin(r)
    g = _lin(g)
    b = _lin(b)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / _XN
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / _ZN
    fx = _f(x)
    fy = _f(y)
    fz = _f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _lab_to_rgb(L, a, b):
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    x = _XN * _finv(fx)
    y = _YN * _finv(fy)
    z = _ZN * _finv(fz)
    r = _delin(3.2404542 * x - 1.5371385 * y - 0.4985314 * z)
    g = _delin(-0.9692660 * x + 1.8760108 * y + 0.0415560 * z)
    bl = _delin(0.0556434 * x - 0.2040259 * y + 1.0572252 * z)
    return r, g, bl


# --- 3x3 矩阵工具 ------------------------------------------------------------

def _mat_mul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _mat_inverse(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    A = e * i - f * h
    B = -(d * i - f * g)
    C = d * h - e * g
    det = a * A + b * B + c * C
    if det == 0.0 or not math.isfinite(det):
        raise ValueError("矩阵奇异，不可逆")
    inv = [
        [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
        [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
        [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
    ]
    return inv


def _jacobi_eigenvalues_sym3_decimal(ata):
    """对称 3x3 Decimal 矩阵的 Jacobi 特征分解（高精度）。

    返回 (特征值降序列表, 特征向量列矩阵)，均为 Decimal。
    """
    a = [row[:] for row in ata]
    zero = Decimal(0)
    one = Decimal(1)
    two = Decimal(2)
    v = [[one if i == j else zero for j in range(3)] for i in range(3)]
    tiny = Decimal(10) ** -50  # 远小于 60 位精度下的任何有效值
    for _ in range(200):
        off = max(abs(a[0][1]), abs(a[0][2]), abs(a[1][2]))
        if off <= tiny:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = a[p][q]
            if apq == zero:
                continue
            tau = (a[q][q] - a[p][p]) / (two * apq)
            t = (one if tau >= zero else -one) / (abs(tau) + (one + tau * tau).sqrt())
            cs = one / (one + t * t).sqrt()
            sn = t * cs
            for k in range(3):
                akp = a[k][p]
                akq = a[k][q]
                a[k][p] = cs * akp - sn * akq
                a[k][q] = sn * akp + cs * akq
            for k in range(3):
                apk = a[p][k]
                aqk = a[q][k]
                a[p][k] = cs * apk - sn * aqk
                a[q][k] = sn * apk + cs * aqk
            for k in range(3):
                vkp = v[k][p]
                vkq = v[k][q]
                v[k][p] = cs * vkp - sn * vkq
                v[k][q] = sn * vkp + cs * vkq
    eig = sorted(((a[i][i], i) for i in range(3)), key=lambda t: t[0], reverse=True)
    vals = [e[0] for e in eig]
    vecs = [[v[row][e[1]] for e in eig] for row in range(3)]
    return vals, vecs


class Sepia:
    """棕褐变换器：矩阵、Lab 插值应用、SVD/条件数、逆矩阵。"""

    #: 完全棕褐矩阵（解析常数）
    SEPIA_MATRIX = [list(row) for row in _SEPIA]

    # -- 矩阵 ----------------------------------------------------------------

    def matrix(self, amount):
        """返回 (1-amount)*I + amount*S 的 3x3 矩阵（list of list）。

        强度 0 为恒等矩阵，强度 1 为完全棕褐矩阵。
        """
        a = _validate_amount(amount)
        s = _SEPIA
        w = 1.0 - a
        return [
            [w + a * s[0][0], a * s[0][1], a * s[0][2]],
            [a * s[1][0], w + a * s[1][1], a * s[1][2]],
            [a * s[2][0], a * s[2][1], w + a * s[2][2]],
        ]

    # -- 应用 ----------------------------------------------------------------

    def apply(self, rgb, amount):
        """对单个像素应用棕褐变换，返回 (r, g, b) 元组，钳制到 [0, 1]。

        强度在 Lab 空间线性插值（而非直接插值矩阵）。
        """
        a = _validate_amount(amount)
        r, g, b = _validate_rgb(rgb)
        if a == 0.0:
            return (r, g, b)
        # 完全棕褐色（矩阵作用后钳制）
        sr = _clamp01(0.393 * r + 0.769 * g + 0.189 * b)
        sg = _clamp01(0.349 * r + 0.686 * g + 0.168 * b)
        sb = _clamp01(0.272 * r + 0.534 * g + 0.131 * b)
        if a == 1.0:
            return (sr, sg, sb)
        # Lab 空间线性插值
        l0, a0, b0 = _rgb_to_lab(r, g, b)
        l1, a1, b1 = _rgb_to_lab(sr, sg, sb)
        L = l0 + a * (l1 - l0)
        A = a0 + a * (a1 - a0)
        B = b0 + a * (b1 - b0)
        rr, gg, bb = _lab_to_rgb(L, A, B)
        return (_clamp01(rr), _clamp01(gg), _clamp01(bb))

    def apply_bulk(self, pixels, amount):
        """批量应用（性能路径）。pixels 为 (r, g, b) 序列的可迭代对象。

        与 apply 结果一致（精确路径）；完全相同的输入颜色命中缓存。
        强度 0/1 走矩阵快速路径。
        """
        a = _validate_amount(amount)
        out = []
        ap = out.append
        if a == 0.0:
            for px in pixels:
                r, g, b = px
                if 0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0:
                    ap((r + 0.0, g + 0.0, b + 0.0))
                else:
                    ap(self.apply(px, 0.0))  # 抛出可区分的校验错误
            return out
        if a == 1.0:
            for px in pixels:
                r, g, b = px
                if 0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0:
                    sr = 0.393 * r + 0.769 * g + 0.189 * b
                    sg = 0.349 * r + 0.686 * g + 0.168 * b
                    sb = 0.272 * r + 0.534 * g + 0.131 * b
                    ap((
                        0.0 if sr < 0.0 else (1.0 if sr > 1.0 else sr),
                        0.0 if sg < 0.0 else (1.0 if sg > 1.0 else sg),
                        0.0 if sb < 0.0 else (1.0 if sb > 1.0 else sb),
                    ))
                else:
                    ap(self.apply(px, 1.0))
            return out
        cache = {}
        get = cache.get
        apply_one = self.apply
        for px in pixels:
            key = px if isinstance(px, tuple) else tuple(px)
            v = get(key)
            if v is None:
                v = apply_one(key, a)
                if len(cache) < 1_000_000:
                    cache[key] = v
            ap(v)
        return out

    # -- 逆与往返 ------------------------------------------------------------

    def inverse(self, amount=1.0):
        """返回 matrix(amount) 的逆矩阵（list of list）。"""
        return _mat_inverse(self.matrix(amount))

    def roundtrip_error(self, amount=1.0):
        """max |M @ M^{-1} - I|，即可逆性往返误差。"""
        m = self.matrix(amount)
        prod = _mat_mul(m, _mat_inverse(m))
        err = 0.0
        for i in range(3):
            for j in range(3):
                target = 1.0 if i == j else 0.0
                err = max(err, abs(prod[i][j] - target))
        return err

    # -- SVD 与条件数 ---------------------------------------------------------

    def svd(self, amount=1.0):
        """对 matrix(amount) 做 SVD，返回 (U, singular_values, Vt)。

        在 Decimal 高精度（60 位）下对 A^T A 做 Jacobi 特征分解，
        奇异值降序排列；返回值转为 float。高精度保证报告的条件数
        与解析值偏差 <= 1e-9。
        """
        m = self.matrix(amount)
        with localcontext() as ctx:
            ctx.prec = 60
            md = [[Decimal(repr(x)) for x in row] for row in m]
            ata = [
                [sum(md[k][i] * md[k][j] for k in range(3)) for j in range(3)]
                for i in range(3)
            ]
            eigvals, v = _jacobi_eigenvalues_sym3_decimal(ata)
            zero = Decimal(0)
            sigmas = [ev.sqrt() if ev > zero else zero for ev in eigvals]
            u = [[zero] * 3 for _ in range(3)]
            for j in range(3):
                s = sigmas[j]
                if s > zero:
                    for i in range(3):
                        u[i][j] = (
                            md[i][0] * v[0][j]
                            + md[i][1] * v[1][j]
                            + md[i][2] * v[2][j]
                        ) / s
                else:
                    for i in range(3):
                        u[i][j] = Decimal(1) if i == j else zero
            vt = [[v[j][i] for j in range(3)] for i in range(3)]
            u_f = [[float(x) for x in row] for row in u]
            sig_f = [float(s) for s in sigmas]
            vt_f = [[float(x) for x in row] for row in vt]
        return u_f, sig_f, vt_f

    def condition_number(self, amount=1.0):
        """由 SVD 奇异值之比给出 2-范数条件数。"""
        _, sigmas, _ = self.svd(amount)
        if sigmas[-1] == 0.0:
            return math.inf
        return sigmas[0] / sigmas[-1]

    def analytic_condition_number(self):
        """完全棕褐矩阵 S 条件数的解析参考值。

        S 的元素是精确小数，用 Fraction 精确构造 S^T S 的特征多项式
        （三次，系数为精确有理数），再用 Decimal 高精度 Newton 法求
        最大/最小特征值，条件数 = sqrt(lmax / lmin)。
        """
        s = [[Fraction(str(x)) for x in row] for row in _SEPIA]
        ata = [
            [sum(s[k][i] * s[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]
        # 特征多项式 l^3 - c2 l^2 + c1 l - c0
        c2 = ata[0][0] + ata[1][1] + ata[2][2]
        c1 = (
            ata[0][0] * ata[1][1]
            + ata[0][0] * ata[2][2]
            + ata[1][1] * ata[2][2]
            - ata[0][1] ** 2
            - ata[0][2] ** 2
            - ata[1][2] ** 2
        )
        c0 = (
            ata[0][0] * (ata[1][1] * ata[2][2] - ata[1][2] ** 2)
            - ata[0][1] * (ata[0][1] * ata[2][2] - ata[0][2] * ata[1][2])
            + ata[0][2] * (ata[0][1] * ata[1][2] - ata[0][2] * ata[1][1])
        )
        with localcontext() as ctx:
            ctx.prec = 80
            d2 = Decimal(c2.numerator) / Decimal(c2.denominator)
            d1 = Decimal(c1.numerator) / Decimal(c1.denominator)
            d0 = Decimal(c0.numerator) / Decimal(c0.denominator)

            def poly(x):
                return ((x - d2) * x + d1) * x - d0

            def dpoly(x):
                return (3 * x - 2 * d2) * x + d1

            # 以高精度 SVD 的结果作为 Newton 初值
            _, sigmas, _ = self.svd(1.0)
            roots = []
            for guess in (sigmas[0] ** 2, sigmas[2] ** 2):
                x = Decimal(repr(guess))
                for _ in range(200):
                    fpx = dpoly(x)
                    if fpx == 0:
                        break
                    step = poly(x) / fpx
                    x -= step
                    if abs(step) < Decimal(10) ** -70:
                        break
                roots.append(x)
            lmax, lmin = max(roots), min(roots)
            return float((lmax / lmin).sqrt())

    def report(self, amount=1.0):
        """汇总报告：矩阵、奇异值、SVD 条件数与解析条件数及其偏差。"""
        m = self.matrix(amount)
        u, sigmas, vt = self.svd(amount)
        cond_svd = sigmas[0] / sigmas[-1] if sigmas[-1] else math.inf
        report = {
            "amount": amount,
            "matrix": m,
            "singular_values": list(sigmas),
            "condition_number_svd": cond_svd,
            "roundtrip_error": self.roundtrip_error(amount),
        }
        if amount == 1.0:
            cond_ana = self.analytic_condition_number()
            report["condition_number_analytic"] = cond_ana
            report["condition_number_abs_diff"] = abs(cond_svd - cond_ana)
        return report
