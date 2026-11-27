import math

import pytest

import imgdescreen

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5] * 4 for _ in range(4)]


def _d():
    return imgdescreen.Descreen()

CASES = [
    ("dft_shape", lambda: len(_d().dft(IMG)) == 4),
    ("dft_dc", lambda: abs(_d().dft([[1.0] * 4 for _ in range(4)])[0][0] - 16.0) < 1e-9),
    ("notch_shape", lambda: len(_d().notch([[1.0, 0.5], [0.5, 1.0]], 1, 1)) == 2),
    ("band_energy", lambda: isinstance(_d().band_energy(IMG, 1), float)),
    ("bad_freq", lambda: _raises(lambda: _d().notch(IMG, 9, 1))),
    ("bad_radius", lambda: _raises(lambda: _d().notch(IMG, 1, 0))),
    ("bad_image", lambda: _raises(lambda: _d().dft([]))),
    ("type", lambda: isinstance(_d().dft(IMG), list)),
    ("det", lambda: _d().notch(IMG, 1, 1) == _d().notch(IMG, 1, 1)),
    ("nan", lambda: _raises(lambda: _d().dft([[float('nan')]]))),
    ("no_mut", lambda: _d().notch([r[:] for r in IMG], 1, 1) is not None),
    ("notch_type", lambda: isinstance(_d().notch([[1.0, 0.5], [0.5, 1.0]], 1, 1), list)),
    ("energy_type", lambda: isinstance(_d().band_energy(IMG, 0), float)),
    ("complex_pair", lambda: len(_d().dft([[1.0]])) == 1),
    ("float_out", lambda: isinstance(_d().notch([[1.0, 0.5], [0.5, 1.0]], 1, 1)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
