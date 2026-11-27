"""imgsepia 核心 API（初始未实现，仅标准库）。"""


class Sepia:
    def matrix(self, amount):
        """矩阵"""
        raise NotImplementedError

    def apply(self, rgb, amount):
        """应用"""
        raise NotImplementedError
