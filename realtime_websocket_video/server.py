from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import signal
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import websockets

from protocol import pack_frame


try:
    import cv2  # type: ignore
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "OpenCV is required. Install deps with:\n"
        "  pip install -r realtime_websocket_video/requirements.txt\n"
        f"Import error: {e}"
    )


@dataclass(slots=True, eq=False)
class Client:
    ws: Any
    queue: asyncio.Queue[bytes]


def _parse_source(value: str) -> int | str:
    # "0" -> webcam index 0; "path/to.mp4" -> file path
    if value.lower() == "synthetic":
        return "synthetic"
    if value.isdigit():
        return int(value)
    return value


def _parse_resize(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    try:
        w_str, h_str = value.lower().split("x")
        w, h = int(w_str), int(h_str)
        if w <= 0 or h <= 0:
            raise ValueError
        return (w, h)
    except Exception as e:
        raise argparse.ArgumentTypeError("--resize must look like 1280x720") from e


def _encode_jpeg(frame_bgr: np.ndarray, *, jpeg_quality: int) -> bytes:
    if not (1 <= jpeg_quality <= 100):
        raise ValueError("--jpeg-quality must be in [1, 100]")
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("cv2.imencode(.jpg) failed")
    return buf.tobytes()


async def _client_sender(client: Client) -> None:
    try:
        while True:
            msg = await client.queue.get()
            await client.ws.send(msg)
    except (asyncio.CancelledError, Exception):
        # Connection closed / task cancelled; caller cleans up.
        return


def _broadcast(clients: set[Client], message: bytes) -> None:
    # Per-client small queue to keep things realtime; drop frames if a client can't keep up.
    for client in list(clients):
        try:
            client.queue.put_nowait(message)
        except asyncio.QueueFull:
            # Drop newest frame for this client.
            pass


async def main() -> None:
    p = argparse.ArgumentParser(description="Realtime video streaming server over WebSocket (JPEG frames).")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--source", type=_parse_source, default="0", help='Camera index ("0") or path to video file.')
    p.add_argument("--fps", type=float, default=30.0, help="Target send FPS (best-effort).")
    p.add_argument("--resize", type=str, default=None, help='Optional resize like "1280x720".')
    p.add_argument("--jpeg-quality", type=int, default=80, help="1-100 (higher is better quality, larger payloads).")
    p.add_argument("--max-clients", type=int, default=64)
    p.add_argument("--max-frame-bytes", type=int, default=8 * 1024 * 1024, help="Hard cap per WebSocket message.")
    args = p.parse_args()

    resize = _parse_resize(args.resize)
    target_period = 1.0 / max(args.fps, 0.1)

    cap: Any | None
    if args.source == "synthetic":
        cap = None
    else:
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            raise SystemExit(f"Failed to open source: {args.source!r}")

    clients: set[Client] = set()
    stop_event = asyncio.Event()

    async def handler(ws: Any) -> None:
        if len(clients) >= args.max_clients:
            await ws.close(code=1013, reason="Server overloaded")
            return

        client = Client(ws=ws, queue=asyncio.Queue(maxsize=2))
        clients.add(client)
        sender_task = asyncio.create_task(_client_sender(client))

        # Send a small hello as JSON text message.
        hello = {
            "type": "hello",
            "server_time_ns": time.time_ns(),
            "jpeg": True,
            "protocol": "RV1",
        }
        await ws.send(json.dumps(hello))

        try:
            # Keep connection open; we don't require client messages.
            async for _ in ws:
                pass
        except websockets.ConnectionClosed:
            pass
        finally:
            clients.discard(client)
            sender_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await sender_task

    async def producer() -> None:
        frame_id = 0
        last_send = 0.0
        while not stop_event.is_set():
            # Best-effort pacing.
            now = time.perf_counter()
            dt = now - last_send
            if dt < target_period:
                await asyncio.sleep(target_period - dt)
            last_send = time.perf_counter()

            if args.source == "synthetic":
                # Simple animated test pattern (always available; no camera/video needed).
                w, h = resize if resize is not None else (1280, 720)
                t = time.time()
                frame = np.zeros((h, w, 3), dtype=np.uint8)
                cx = int((w * 0.5) + (w * 0.35) * np.sin(t))
                cy = int((h * 0.5) + (h * 0.35) * np.cos(t * 0.9))
                cv2.circle(frame, (cx, cy), 60, (0, 255, 255), -1)
                cv2.putText(
                    frame,
                    f"synthetic frame_id={frame_id}",
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                ok, frame = await asyncio.to_thread(cap.read)
                if not ok or frame is None:
                    # Loop video files; webcams might transiently fail.
                    if isinstance(args.source, str):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    await asyncio.sleep(0.05)
                    continue

            if resize is not None:
                frame = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)

            jpeg_bytes = await asyncio.to_thread(_encode_jpeg, frame, jpeg_quality=args.jpeg_quality)
            msg = pack_frame(frame_id=frame_id, jpeg_bytes=jpeg_bytes)
            frame_id = (frame_id + 1) & 0xFFFFFFFF

            if len(msg) > args.max_frame_bytes:
                continue
            _broadcast(clients, msg)

    async def shutdown() -> None:
        stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, lambda: asyncio.create_task(shutdown()))

    async with websockets.serve(
        handler,
        args.host,
        args.port,
        max_size=args.max_frame_bytes,
        ping_interval=20,
        ping_timeout=20,
    ):
        prod_task = asyncio.create_task(producer())
        try:
            await stop_event.wait()
        finally:
            prod_task.cancel()
            if cap is not None:
                cap.release()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await prod_task


if __name__ == "__main__":
    asyncio.run(main())

