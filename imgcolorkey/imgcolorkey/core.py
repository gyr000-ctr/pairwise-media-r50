"""imgcolorkey 核心 API（初始未实现，仅标准库）。"""


class ColorKey:
    def __init__(self, key, inner, outer):
        """构造"""
        raise NotImplementedError

    def alpha(self, rgb):
        """透明度"""
        raise NotImplementedError

    def apply(self, image):
        """整图"""
        raise NotImplementedError
