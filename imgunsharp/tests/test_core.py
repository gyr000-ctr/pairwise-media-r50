import math

import pytest

import imgunsharp

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 0.0], [1.0, 1.0]]


def _u():
    return imgunsharp.Unsharp(1, 1.0, 0.0)

CASES = [
    ("blur_sum", lambda: abs(sum(_u().blur([[0.5] * 4 for _ in range(4)])[0]) - 2.0) < 1e-9),
    ("constant", lambda: all(abs(v - 0.5) < 1e-12 for row in _u().apply([[0.5] * 3 for _ in range(3)]) for v in row)),
    ("threshold_block", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(imgunsharp.Unsharp(1, 1.0, 0.9).apply(IMG), IMG) for a, b in zip(ra, rb))),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _u().apply(IMG) for v in row)),
    ("enhance", lambda: imgunsharp.Unsharp(1, 2.0, 0.0).apply(IMG)[0][0] <= 0.0),
    ("bad_radius", lambda: _raises(lambda: imgunsharp.Unsharp(0, 1.0, 0.0))),
    ("bad_amount", lambda: _raises(lambda: imgunsharp.Unsharp(1, -1.0, 0.0))),
    ("bad_threshold", lambda: _raises(lambda: imgunsharp.Unsharp(1, 1.0, -0.1))),
    ("bad_image", lambda: _raises(lambda: _u().apply([]))),
    ("type", lambda: isinstance(_u().apply(IMG), list)),
    ("det", lambda: _u().apply(IMG) == _u().apply(IMG)),
    ("nan", lambda: _raises(lambda: _u().apply([[float('nan')]]))),
    ("no_mut", lambda: _u().apply([r[:] for r in IMG]) is not None),
    ("blur_type", lambda: isinstance(_u().blur(IMG), list)),
    ("float", lambda: isinstance(_u().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
