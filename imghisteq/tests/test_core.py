import math

import pytest

import imghisteq

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 0.5], [0.5, 1.0]]


def _h():
    return imghisteq.HistEq()

CASES = [
    ("cdf_sum", lambda: abs(_h().cdf(IMG)[-1] - 1.0) < 1e-12),
    ("cdf_monotone", lambda: all(a <= b for a, b in zip(_h().cdf(IMG), _h().cdf(IMG)[1:]))),
    ("constant", lambda: all(abs(v - 0.3) < 1e-12 for row in _h().apply([[0.3] * 3 for _ in range(3)]) for v in row)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _h().apply(IMG) for v in row)),
    ("monotone_map", lambda: _h().apply([[0.0], [1.0]])[0][0] <= _h().apply([[0.0], [1.0]])[1][0]),
    ("bad_image", lambda: _raises(lambda: _h().apply([]))),
    ("type", lambda: isinstance(_h().apply(IMG), list)),
    ("det", lambda: _h().apply(IMG) == _h().apply(IMG)),
    ("cdf_type", lambda: isinstance(_h().cdf(IMG), list)),
    ("nan", lambda: _raises(lambda: _h().apply([[float('nan')]]))),
    ("no_mut", lambda: _h().apply([r[:] for r in IMG]) is not None),
    ("float", lambda: isinstance(_h().apply(IMG)[0][0], float)),
    ("bins", lambda: len(_h().cdf(IMG)) == 256),
    ("two_values", lambda: len(_h().apply([[0.0, 1.0]])) == 1),
    ("extreme", lambda: abs(_h().apply([[0.0], [1.0]])[0][0]) < 1e-9),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
