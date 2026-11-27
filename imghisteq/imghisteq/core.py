"""imghisteq 核心 API（初始未实现，仅标准库）。"""


class HistEq:
    def cdf(self, image):
        """累积分布"""
        raise NotImplementedError

    def apply(self, image):
        """均衡"""
        raise NotImplementedError
