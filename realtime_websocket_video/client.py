from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import websockets

from protocol import unpack_frame


try:
    import cv2  # type: ignore
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "OpenCV is required. Install deps with:\n"
        "  pip install -r realtime_websocket_video/requirements.txt\n"
        f"Import error: {e}"
    )


def _ensure_ws_url(value: str) -> str:
    if value.startswith(("ws://", "wss://")):
        return value
    return "ws://" + value


async def main() -> None:
    p = argparse.ArgumentParser(description="Realtime video streaming client over WebSocket (JPEG frames).")
    p.add_argument("--url", type=_ensure_ws_url, default="ws://127.0.0.1:8765")
    p.add_argument("--no-display", action="store_true", help="Don't open a window; just decode + print stats.")
    p.add_argument("--window-name", default="realtime_websocket_video")
    p.add_argument("--save-dir", type=str, default=None, help="Optional directory to save received frames as JPG.")
    p.add_argument("--max-frame-bytes", type=int, default=8 * 1024 * 1024)
    p.add_argument("--stats-interval", type=float, default=2.0, help="Seconds between stats prints.")
    args = p.parse_args()

    save_dir: Path | None = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    frames = 0
    last_stats_t = time.perf_counter()
    last_stats_frames = 0
    last_latency_ms: float | None = None

    async with websockets.connect(args.url, max_size=args.max_frame_bytes, ping_interval=20, ping_timeout=20) as ws:
        pending: list[Any] = []

        # Optional hello JSON (or first frame if server streams immediately)
        first = await ws.recv()
        if isinstance(first, str):
            try:
                hello = json.loads(first)
                if isinstance(hello, dict) and hello.get("type") == "hello":
                    print(f"[client] connected; protocol={hello.get('protocol')} jpeg={hello.get('jpeg')}")
            except Exception:
                pass
        else:
            pending.append(first)

        if not args.no_display:
            cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)

        try:
            while True:
                msg = pending.pop(0) if pending else await ws.recv()
                if not isinstance(msg, (bytes, bytearray, memoryview)):
                    continue

                fm = unpack_frame(bytes(msg))
                if fm is None:
                    continue

                arr = np.frombuffer(fm.jpeg_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                frames += 1
                last_latency_ms = (time.time_ns() - fm.sent_time_ns) / 1e6

                if save_dir is not None:
                    out = save_dir / f"frame_{fm.frame_id:010d}.jpg"
                    # Best-effort; avoid blocking too much
                    await asyncio.to_thread(cv2.imwrite, str(out), frame)

                if not args.no_display:
                    cv2.imshow(args.window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):  # q or ESC
                        await ws.close()
                        break

                now = time.perf_counter()
                if (now - last_stats_t) >= args.stats_interval:
                    fps = (frames - last_stats_frames) / max(now - last_stats_t, 1e-9)
                    lat = f"{last_latency_ms:.1f}ms" if last_latency_ms is not None else "n/a"
                    print(f"[client] fps={fps:.1f} total_frames={frames} last_latency={lat}")
                    last_stats_t = now
                    last_stats_frames = frames
        except websockets.ConnectionClosed:
            pass

    if not args.no_display:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # OpenCV can spawn threads; keep things clean on exit.
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    asyncio.run(main())

