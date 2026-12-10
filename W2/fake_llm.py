class Oracle:
    """完美模型：在资料里找到含答案的那块，照着答、正确引用。"""
    def __init__(self, blocks: list[dict], target: str):
        self.blocks = blocks
        self.target = target

    def chat(self, messages) -> str:
        for i, b in enumerate(self.blocks, start=1):
            if self.target in b["text"]:
                return f"{self.target} [资料 {i}]"
        return "资料中没有提到"


class Lazy:
    """摆烂模型：永远拒答。"""
    def chat(self, messages) -> str:
        return "资料中没有提到这个问题。"


class Liar:
    """造假模型：格式对、数字编。"""
    def chat(self, messages) -> str:
        return "根据[资料 1]，该数值为 7.77 亿元。"


class Half:
    """糊弄模型：从资料里抄一句开头，但没有答案。"""
    def __init__(self, blocks: list[dict], target: str):
        self.blocks = blocks
        self.target = target

    def chat(self, messages) -> str:
        for i, b in enumerate(self.blocks, start=1):
            if self.target not in b["text"]:
                return b["text"][:30] + f" [资料 {i}]"
        return "资料中没有提到"
