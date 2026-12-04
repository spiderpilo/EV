import threading

_lock = threading.Lock()
_current = "idle"
_message = ""
_code = ""
_image = ""


def set_state(s: str, message: str = "") -> None:
    global _current, _message
    with _lock:
        _current = s
        _message = message


def get_state() -> tuple[str, str]:
    with _lock:
        return _current, _message


def set_code(code: str) -> None:
    global _code
    with _lock:
        _code = code


def get_code() -> str:
    with _lock:
        return _code


def set_image(path: str) -> None:
    global _image
    with _lock:
        _image = path


def get_image() -> str:
    with _lock:
        return _image
