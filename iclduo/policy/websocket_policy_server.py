__all__ = ["WebsocketPolicyServer"]
import asyncio
import http
import logging
from pathlib import Path
import time
import traceback

import websockets.asyncio.server as _server
import websockets.frames

from .msgpack_numpy import Packer, unpackb

logger = logging.getLogger(__name__)


class WebsocketPolicyServer:

    def __init__(
        self,
        policy,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: dict | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._stop_event = asyncio.Event()
        self._policy_lock = asyncio.Lock()
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with _server.serve(
                self._handler,
                self._host,
                self._port,
                compression=None,
                max_size=None,
                process_request=_health_check,
                ping_interval=None,
                ping_timeout=None,
        ) as server:
            await self._stop_event.wait()
            server.close()
            await server.wait_closed()

    async def _handler(self, websocket: _server.ServerConnection):
        logger.info(f"Connection from {websocket.remote_address} opened")
        packer = Packer()

        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None
        while True:
            try:
                start_time = time.monotonic()
                request = unpackb(await websocket.recv())

                if isinstance(request, dict) and "kind" in request:
                    kind = request.get("kind", "infer")
                    payload = request.get("payload")
                else:
                    kind = "infer"
                    payload = request

                if kind == "shutdown":
                    logger.info("Received shutdown request, stopping server.")
                    await websocket.send(
                        packer.pack({
                            "status": "shutting_down",
                        }))
                    self._stop_event.set()
                    break

                if kind == "reset":
                    async with self._policy_lock:
                        await asyncio.to_thread(self._policy.reset)
                    await websocket.send(packer.pack({"status": "reset"}))
                    continue

                if kind == "set_human_demo":
                    try:
                        if not isinstance(payload, dict) or not isinstance(payload.get("human_demo"), str):
                            raise ValueError("set_human_demo requires payload.human_demo as a server-side path")
                        async with self._policy_lock:
                            metadata = await asyncio.to_thread(
                                self._policy.set_human_demo, Path(payload["human_demo"]),
                            )
                        result = {"status": "human_demo_updated", "metadata": metadata}
                    except Exception as error:
                        result = {"status": "error", "error": str(error)}
                    await websocket.send(packer.pack(result))
                    continue

                infer_time = time.monotonic()
                async with self._policy_lock:
                    action = await asyncio.to_thread(self._policy.infer, payload)
                infer_time = time.monotonic() - infer_time

                action["server_timing"] = {
                    "infer_ms": infer_time * 1000,
                }
                if prev_total_time is not None:
                    action["server_timing"][
                        "prev_total_ms"] = prev_total_time * 1000

                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start_time

            except websockets.ConnectionClosed:
                logger.info(
                    f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason=
                    "Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(connection: _server.ServerConnection,
                  request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None
