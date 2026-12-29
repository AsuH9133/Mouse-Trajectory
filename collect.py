"""Windows 鼠标轨迹采集器（零第三方依赖，仅标准库 + ctypes）。

用法：
    python collect.py                          # 默认写入 data/data.jsonl
    python collect.py --out 自定义路径.jsonl

运行后正常移动鼠标即可；按 Enter 停止。输出 JSONL，每行一个采样点：
    {"t": 1234.567, "x": 820, "y": 417, "event": "move", "sid": 3, "screen": [1920, 1080]}

只记录坐标、时间戳与按键事件，不录屏、不采集窗口标题或输入内容。
"""
import argparse
from collections import deque
import ctypes
import json
import os
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))

WH_MOUSE_LL = 14
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_RBUTTONDOWN = 0x0204
WM_RBUTTONUP = 0x0205
WM_QUIT = 0x0012
EVENT_NAMES = {
    WM_MOUSEMOVE: "move",
    WM_LBUTTONDOWN: "down",
    WM_LBUTTONUP: "up",
    WM_RBUTTONDOWN: "rdown",
    WM_RBUTTONUP: "rup",
}

# 使用 ctypes 原生类型，避免不同 Python 版本 wintypes 别名差异（如 3.14 移除 LPCWSTR）
DWORD = ctypes.c_ulong
LONG = ctypes.c_long
UINT = ctypes.c_uint
BOOL = ctypes.c_int
HANDLE = ctypes.c_void_p
WPARAM = ctypes.c_size_t
LPARAM = ctypes.c_ssize_t
LRESULT = ctypes.c_ssize_t


class POINT(ctypes.Structure):
    _fields_ = [("x", LONG), ("y", LONG)]


class MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", POINT),
        ("mouseData", DWORD),
        ("dwFlags", DWORD),
        ("time", DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", HANDLE),
        ("message", UINT),
        ("wParam", WPARAM),
        ("lParam", LPARAM),
        ("time", DWORD),
        ("pt", POINT),
    ]


user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, WPARAM, LPARAM)

user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, HANDLE, DWORD]
user32.SetWindowsHookExW.restype = HANDLE
user32.CallNextHookEx.argtypes = [HANDLE, ctypes.c_int, WPARAM, LPARAM]
user32.CallNextHookEx.restype = LRESULT
user32.UnhookWindowsHookEx.argtypes = [HANDLE]
user32.UnhookWindowsHookEx.restype = BOOL
user32.GetMessageW.argtypes = [ctypes.POINTER(MSG), HANDLE, UINT, UINT]
user32.GetMessageW.restype = BOOL
user32.PostThreadMessageW.argtypes = [DWORD, UINT, WPARAM, LPARAM]
user32.PostThreadMessageW.restype = BOOL
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int

kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
kernel32.GetModuleHandleW.restype = HANDLE
kernel32.GetCurrentThreadId.argtypes = []
kernel32.GetCurrentThreadId.restype = DWORD

_hook_handle = None
_hook_thread_id = None
_hook_ready = threading.Event()
_hook_error = None
_origin_x = 0
_origin_y = 0
_events = deque()
MAX_EVENTS = 200000


def _hook_proc(code, wparam, lparam):
    """先调用 CallNextHookEx 放行系统输入，再轻量入队，避免拖慢鼠标。"""
    ret = user32.CallNextHookEx(_hook_handle, code, wparam, lparam)
    if code >= 0 and wparam in EVENT_NAMES:
        info = ctypes.cast(lparam, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
        if len(_events) < MAX_EVENTS:
            _events.append((time.perf_counter() * 1000.0,
                            info.pt.x - _origin_x, info.pt.y - _origin_y, EVENT_NAMES[wparam]))
    return ret


def _hook_loop():
    """在专属线程内安装钩子并运行消息循环，保证回调被即时泵出。"""
    global _hook_handle, _hook_error, _hook_thread_id
    callback = HOOKPROC(_hook_proc)
    _hook_thread_id = kernel32.GetCurrentThreadId()
    h = user32.SetWindowsHookExW(WH_MOUSE_LL, callback, kernel32.GetModuleHandleW(None), 0)
    if not h:
        _hook_error = ctypes.get_last_error()
        _hook_ready.set()
        return
    _hook_handle = h
    _hook_ready.set()
    msg = MSG()
    while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
        pass
    user32.UnhookWindowsHookEx(_hook_handle)
    _hook_handle = None


def _writer(out_path, gap_ms, min_points, screen, stop_event, split_by_click=False):
    """按静止间隔（或点击按下）切分 stroke，过滤抖动段，写入 JSONL。"""
    sid = 0
    last_t = None
    buffer = []
    kept = 0

    def flush():
        nonlocal sid, kept
        if len(buffer) >= min_points:
            for bt, bx, by, be in buffer:
                f.write(json.dumps(
                    {"t": round(bt, 3), "x": bx, "y": by,
                     "event": be, "sid": sid, "screen": list(screen)},
                    ensure_ascii=False,
                ) + "\n")
            kept += 1
        sid += 1
        buffer.clear()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        while not stop_event.is_set() or _events:
            try:
                t, x, y, event = _events.popleft()
            except IndexError:
                time.sleep(0.002)
                continue
            move = event == "move"
            if move:
                if last_t is not None and (t - last_t) > gap_ms:
                    flush()
                buffer.append((t, x, y, event))
            elif split_by_click and event in ("down", "rdown"):
                # 按下瞬间即一次瞄准移动的精确终点，补入后落盘
                buffer.append((t, x, y, "move"))
                flush()
            elif split_by_click:
                # 抬起后开启新的一段，丢弃按键残留抖动
                buffer.clear()
                sid += 1
            else:
                flush()
            last_t = t
        flush()
    return kept


def main():
    global _hook_thread_id, _hook_error, _origin_x, _origin_y
    parser = argparse.ArgumentParser(description="采集本机鼠标移动轨迹")
    parser.add_argument("--out", default=os.path.join(_HERE, "data", "data.jsonl"),
                        help="输出 JSONL 路径（默认写入 data/ 目录）")
    parser.add_argument("--gap", type=float, default=400.0, help="静止超过该毫秒数视为一次新移动")
    parser.add_argument("--min-points", type=int, default=8, help="丢弃点数不足的抖动段")
    parser.add_argument("--split-by-click", action="store_true",
                        help="以鼠标按下作为一次瞄准移动的终点分段（推荐，Fitts 目标更准）")
    args = parser.parse_args()

    if sys.platform != "win32":
        raise SystemExit("该采集器使用 Win32 低级鼠标钩子，仅支持 Windows。")

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # SM_XVIRTUALSCREEN / SM_YVIRTUALSCREEN / SM_CXVIRTUALSCREEN / SM_CYVIRTUALSCREEN
    _origin_x, _origin_y = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
    screen = (user32.GetSystemMetrics(78), user32.GetSystemMetrics(79))

    _hook_error = None
    _hook_ready.clear()
    hook_thread = threading.Thread(target=_hook_loop, daemon=True)
    hook_thread.start()
    if not _hook_ready.wait(timeout=5):
        raise OSError("初始化鼠标钩子超时")
    if _hook_error:
        raise OSError("安装鼠标钩子失败，错误码 %d" % _hook_error)

    stop_event = threading.Event()
    writer_thread = threading.Thread(
        target=_writer,
        args=(out_path, args.gap, args.min_points, screen, stop_event, args.split_by_click),
        daemon=True,
    )
    writer_thread.start()

    print("采集已启动，屏幕 %dx%d，输出：%s" % (screen[0], screen[1], out_path), flush=True)
    print("请正常操作鼠标（覆盖不同距离、方向和目标大小），按 Enter 停止。", flush=True)
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        if _hook_thread_id:
            user32.PostThreadMessageW(_hook_thread_id, WM_QUIT, 0, 0)
        hook_thread.join(timeout=3)
        stop_event.set()
        writer_thread.join(timeout=5)
        print("采集结束。", flush=True)


if __name__ == "__main__":
    main()
