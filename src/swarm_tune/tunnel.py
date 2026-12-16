import io
import socket
import struct
import subprocess
import time
from contextlib import contextmanager
import torch


def _send_frame(sock: socket.socket, data: bytes) -> None:
    sock.sendall(struct.pack(">Q", len(data)) + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed while receiving data")
        buf.extend(chunk)
    return bytes(buf)


def _recv_frame(sock: socket.socket) -> bytes:
    (length,) = struct.unpack(">Q", _recv_exact(sock, 8))
    return _recv_exact(sock, length)


def serialize_payload(payload: object) -> bytes:
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def deserialize_payload(data: bytes) -> object:
    buf = io.BytesIO(data)
    return torch.load(buf, map_location="cpu", weights_only=False)


def send_payload(host: str, port: int, payload: object, timeout: float = 30.0) -> object:
    """Connect to coordinator over TCP (or SSH-forwarded localhost) and exchange payload."""
    raw = serialize_payload(payload)
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.create_connection((host, port), timeout=timeout) as sock:
                _send_frame(sock, raw)
                ack = _recv_frame(sock)
                return deserialize_payload(ack)
        except ConnectionRefusedError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.3)


def serve_round(host: str, port: int, expected_workers: int, handler) -> list[object]:
    """Listen for expected_workers connections, pass each payload to handler, and reply."""
    results = []
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(max(1, expected_workers))
        for _ in range(expected_workers):
            conn, _ = srv.accept()
            with conn:
                raw = _recv_frame(conn)
                payload = deserialize_payload(raw)
                reply, item = handler(payload)
                results.append(item)
                _send_frame(conn, serialize_payload(reply))
    return results


@contextmanager
def ssh_tunnel(ssh_target: str, local_port: int, remote_host: str = "127.0.0.1", remote_port: int = 29500):
    """Open an SSH local port-forwarding tunnel (-L) for the duration of the context."""
    cmd = [
        "ssh",
        "-N",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-L", f"{local_port}:{remote_host}:{remote_port}",
        ssh_target,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
