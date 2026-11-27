"""imgunsharp 核心 API（初始未实现，仅标准库）。"""


class Unsharp:
    def __init__(self, radius, amount, threshold):
        """构造"""
        raise NotImplementedError

    def blur(self, image):
        """高斯模糊"""
        raise NotImplementedError

    def apply(self, image):
        """增强"""
        raise NotImplementedError
