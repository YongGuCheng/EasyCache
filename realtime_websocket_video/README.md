# Realtime WebSocket Video Streaming (Python)

This is a minimal realtime video streaming demo:

- `server.py`: captures frames (webcam or video file), JPEG-encodes, and broadcasts over WebSocket.
- `client.py`: receives JPEG frames, decodes, and displays (or runs headless and prints FPS/latency).

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r realtime_websocket_video/requirements.txt
```

## Run

### 1) Start the server (webcam index 0)

```bash
python realtime_websocket_video/server.py --host 0.0.0.0 --port 8765 --source 0 --fps 30 --jpeg-quality 80
```

### 2) Start a client (display)

```bash
python realtime_websocket_video/client.py --url ws://127.0.0.1:8765
```

Press `q` (or `ESC`) to quit the client.

### Headless client (no GUI)

```bash
python realtime_websocket_video/client.py --url ws://127.0.0.1:8765 --no-display
```

### Stream a video file instead of webcam

```bash
python realtime_websocket_video/server.py --source /path/to/video.mp4 --fps 30 --resize 1280x720
```

## Notes

- The server uses **per-client queues** and drops frames for slow clients to keep latency low (realtime behavior).
- Frames are sent as a single **binary WebSocket message**: a small fixed header + JPEG bytes (see `protocol.py`).
