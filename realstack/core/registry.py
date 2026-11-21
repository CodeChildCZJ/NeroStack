"""名字 -> 工厂 的注册表。

对标: LeRobot draccus ChoiceRegistry (register_subclass / get_choice_class)。
差异: 独立轻量实现, 无 draccus 依赖; 未知名/重名都抛 ConfigError 并列出已知项。
"""
from typing import Any, Callable

from .errors import ConfigError


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str):
        def deco(obj):
            if name in self._items:
                raise ConfigError(f"duplicate {self.kind} '{name}'")
            self._items[name] = obj
            return obj
        return deco

    def create(self, name: str, /, **kw):
        if name not in self._items:
            raise ConfigError(f"unknown {self.kind} '{name}', known: {sorted(self._items)}")
        return self._items[name](**kw)
