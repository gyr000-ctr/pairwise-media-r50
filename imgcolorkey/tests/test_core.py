import math

import pytest

import imgcolorkey

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

KEY = (0.0, 1.0, 0.0)


def _c():
    return imgcolorkey.ColorKey(KEY, 0.1, 0.3)

CASES = [
    ("key_zero", lambda: abs(_c().alpha(KEY)) < 1e-12),
    ("far_one", lambda: abs(_c().alpha((1.0, 0.0, 0.0)) - 1.0) < 1e-12),
    ("mid", lambda: 0.0 < _c().alpha((0.0, 0.8, 0.0)) < 1.0),
    ("linear", lambda: abs(_c().alpha((0.0, 0.8, 0.0)) - 0.5) < 1e-9),
    ("bad_key", lambda: _raises(lambda: imgcolorkey.ColorKey((0.0, 0.0), 0.1, 0.3))),
    ("bad_order", lambda: _raises(lambda: imgcolorkey.ColorKey(KEY, 0.3, 0.1))),
    ("apply", lambda: isinstance(_c().apply([[(0.0, 1.0, 0.0)]]), list)),
    ("bad_image", lambda: _raises(lambda: _c().apply([]))),
    ("type", lambda: isinstance(_c().alpha((0.5, 0.5, 0.5)), float)),
    ("det", lambda: _c().alpha((0.0, 0.9, 0.0)) == _c().alpha((0.0, 0.9, 0.0))),
    ("nan", lambda: _raises(lambda: _c().alpha((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _c().apply([[(0.2, 0.2, 0.2)]]) is not None),
    ("range", lambda: 0.0 <= _c().alpha((0.0, 0.9, 0.0)) <= 1.0),
    ("apply_type", lambda: isinstance(_c().apply([[(1.0, 0.0, 0.0)]]), list)),
    ("float", lambda: isinstance(_c().apply([[(0.5, 0.5, 0.5)]])[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
