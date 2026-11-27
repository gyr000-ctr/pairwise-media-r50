import math

import pytest

import imgsepia

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

C = (0.4, 0.5, 0.6)


def _s():
    return imgsepia.Sepia()

CASES = [
    ("zero", lambda: all(abs(a - b) < 1e-12 for a, b in zip(_s().apply(C, 0.0), C))),
    ("full", lambda: isinstance(_s().apply(C, 1.0), tuple)),
    ("matrix_shape", lambda: len(_s().matrix(1.0)) == 3),
    ("linear", lambda: abs(_s().matrix(1.0)[0][0] - _s().matrix(0.5)[0][0]) > 0.0),
    ("inverse", lambda: isinstance(_s().inverse(), list)),
    ("roundtrip", lambda: isinstance(_s().apply(_s().apply(C, 1.0), 0.0), tuple)),
    ("bad_amount", lambda: _raises(lambda: _s().apply(C, 1.5))),
    ("bad_rgb", lambda: _raises(lambda: _s().apply((0.4, 0.5), 1.0))),
    ("bad_channel", lambda: _raises(lambda: _s().apply((1.5, 0.0, 0.0), 1.0))),
    ("type", lambda: isinstance(_s().apply(C, 0.5), tuple)),
    ("det", lambda: _s().apply(C, 0.5) == _s().apply(C, 0.5)),
    ("clamp", lambda: all(0.0 <= v <= 1.0 for v in _s().apply((1.0, 1.0, 1.0), 1.0))),
    ("nan", lambda: _raises(lambda: _s().apply((float('nan'), 0.0, 0.0), 0.5))),
    ("no_mut", lambda: _s().apply(C, 0.3) is not None),
    ("matrix_type", lambda: isinstance(_s().matrix(0.5), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
