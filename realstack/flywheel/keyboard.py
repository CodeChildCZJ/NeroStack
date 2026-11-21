"""键盘干预源: 控制台非阻塞读键 → InterventionEvent, 与可视化窗口解耦。

对标: LeRobot record 的 pynput keyboard listener (每拍取走已按下的键) + 旧 client_b 的按键干预。
差异: 不依赖 pynput/OpenCV 窗口焦点 (旧实现要 viz 窗口在前台才收键), 直接读控制台 stdin:
Windows 用 msvcrt.kbhit/getwch, Linux 用 termios cbreak + select (close 时恢复终端);
stdin 非 TTY 或初始化失败 → 打印一次警告, 之后永远返回空 (不让干预源拖垮上机)。
"""
from __future__ import annotations

import copy
import sys
from typing import Protocol

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.events import InterventionEvent


class KeyReader(Protocol):
    def read_available(self) -> list[str]: ...


class ConsoleKeyReader:
    """非阻塞读控制台按键; 不可用时降级为永远空。"""

    def __init__(self):
        # 懒初始化: 构造不碰终端, 首次 read_available 才进 cbreak, 避免构造后、try/finally 之前出异常残留 cbreak
        self.ok = False
        self._started = False
        self._closed = False  # close() 之后 read_available 永远 [] (不再进 cbreak)
        self._fd = None
        self._old = None
        self._win = sys.platform == "win32"

    def _start(self) -> None:
        self._started = True
        try:
            if not sys.stdin or not sys.stdin.isatty():
                raise OSError("stdin 不是 TTY")
            if self._win:
                import msvcrt  # noqa: F401
            else:
                import atexit
                import termios
                import tty
                self._fd = sys.stdin.fileno()
                self._old = termios.tcgetattr(self._fd)
                atexit.register(self.close)
                tty.setcbreak(self._fd)
            self.ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[keyboard] 警告: 键盘干预不可用 ({e}); 按键将被忽略", file=sys.stderr)

    def read_available(self) -> list[str]:
        if self._closed:
            return []
        if not self._started:
            self._start()
        if not self.ok:
            return []
        keys: list[str] = []
        try:
            if self._win:
                import msvcrt
                while msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):  # 功能键/方向键前缀: 吞掉后一个码
                        if msvcrt.kbhit():
                            msvcrt.getwch()
                        continue
                    keys.append(ch)
            else:
                import os
                import select
                while select.select([self._fd], [], [], 0)[0]:
                    data = os.read(self._fd, 64)
                    if not data:
                        break
                    keys.extend(data.decode("utf-8", "ignore"))
        except Exception as e:  # noqa: BLE001
            print(f"[keyboard] 警告: 读键失败 ({e}); 停用键盘干预", file=sys.stderr)
            self.ok = False
        return keys

    def close(self) -> None:
        """幂等; 恢复终端 (先丢弃未读输入)。之后 read_available() 返回 [] 且不再进 cbreak。"""
        self._started = True
        self._closed = True
        old, self._old = self._old, None
        if old is not None and self._fd is not None:
            try:
                import termios
                termios.tcflush(self._fd, termios.TCIFLUSH)
                termios.tcsetattr(self._fd, termios.TCSADRAIN, old)
            except Exception as e:  # noqa: BLE001
                print(f"[keyboard] 警告: 恢复终端失败 ({e}); 请手动运行 `stty sane`", file=sys.stderr)
        self.ok = False


class KeyboardInterventionSource:
    def __init__(self, keymap: dict[str, tuple[str, dict]], reader: KeyReader | None = None,
                 clock: Clock | None = None):
        self.keymap = keymap
        self.reader = reader if reader is not None else ConsoleKeyReader()
        self.clock = clock or MonotonicClock()

    def poll(self) -> list[InterventionEvent]:
        t = self.clock.now()
        out = []
        for key in self.reader.read_available():
            hit = self.keymap.get(key)
            if hit is None:
                out.append(InterventionEvent(t=t, key=key, action="unmapped"))
            else:
                out.append(InterventionEvent(t=t, key=key, action=hit[0], data=copy.deepcopy(dict(hit[1]))))
        return out

    def close(self) -> None:
        c = getattr(self.reader, "close", None)
        if c:
            c()
