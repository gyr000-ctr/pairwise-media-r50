"""imgdescreen 核心 API（初始未实现，仅标准库）。"""


class Descreen:
    def dft(self, image):
        """正变换"""
        raise NotImplementedError

    def notch(self, image, freq, radius):
        """陷波"""
        raise NotImplementedError

    def band_energy(self, image, freq):
        """频带能量"""
        raise NotImplementedError
