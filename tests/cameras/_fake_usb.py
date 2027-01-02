"""In-memory mock of ``cv2.VideoCapture`` for deterministic headless USB camera tests."""

import builtins
import collections
from typing import Any

import cv2


class FakeVideoCapture:
    """In-memory mock of ``cv2.VideoCapture`` for deterministic headless testing."""

    def __init__(
        self,
        *,
        opened: bool = True,
        width: int = 320,
        height: int = 240,
        frames: list[tuple[bool, Any]] | None = None,
        reject_props: builtins.set[int] | None = None,
    ) -> None:
        self._opened = opened
        self.released = False
        self.frames: collections.deque[tuple[bool, Any]] = collections.deque(frames or [])
        self.reject_props: builtins.set[int] = reject_props or set()
        self.props: dict[int, float] = {
            cv2.CAP_PROP_FRAME_WIDTH: float(width),
            cv2.CAP_PROP_FRAME_HEIGHT: float(height),
            cv2.CAP_PROP_EXPOSURE: -6.0,
            cv2.CAP_PROP_AUTO_EXPOSURE: 0.75,
            cv2.CAP_PROP_GAIN: 1.0,
        }
        self.set_calls: list[tuple[int, float]] = []

    def isOpened(self) -> bool:  # noqa: N802
        return self._opened and not self.released

    def read(self) -> tuple[bool, Any]:
        if not self.frames:
            return (False, None)
        return self.frames.popleft()

    def get(self, prop_id: int, /) -> float:
        return self.props.get(prop_id, 0.0)

    def set(self, prop_id: int, value: float, /) -> bool:
        self.set_calls.append((prop_id, value))
        if prop_id in self.reject_props:
            return False
        self.props[prop_id] = value
        return True

    def release(self) -> None:
        self.released = True
        self._opened = False
