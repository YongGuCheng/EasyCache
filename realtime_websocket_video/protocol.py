from __future__ import annotations

import struct
import time
from dataclasses import dataclass


MAGIC = b"RV1"  # Realtime Video v1
MSG_TYPE_FRAME = 1

# 3s: MAGIC, B: msg_type, I: frame_id, Q: sent_time_ns
_FRAME_HEADER = struct.Struct(">3sBIQ")


@dataclass(frozen=True, slots=True)
class FrameMessage:
    frame_id: int
    sent_time_ns: int
    jpeg_bytes: bytes


def pack_frame(*, frame_id: int, jpeg_bytes: bytes, sent_time_ns: int | None = None) -> bytes:
    if sent_time_ns is None:
        sent_time_ns = time.time_ns()
    if not (0 <= frame_id <= 0xFFFFFFFF):
        raise ValueError("frame_id must fit uint32")
    header = _FRAME_HEADER.pack(MAGIC, MSG_TYPE_FRAME, frame_id, sent_time_ns)
    return header + jpeg_bytes


def unpack_frame(message: bytes) -> FrameMessage | None:
    if len(message) < _FRAME_HEADER.size:
        return None
    magic, msg_type, frame_id, sent_time_ns = _FRAME_HEADER.unpack_from(message, 0)
    if magic != MAGIC or msg_type != MSG_TYPE_FRAME:
        return None
    jpeg_bytes = message[_FRAME_HEADER.size :]
    if not jpeg_bytes:
        return None
    return FrameMessage(frame_id=frame_id, sent_time_ns=sent_time_ns, jpeg_bytes=jpeg_bytes)

