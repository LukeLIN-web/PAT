"""openpi's websocket protocol, with a time limit on every reply.

  python libero/session.py <port>   # send pi0.5 one empty request, so that it compiles before the episodes start
"""
import sys

import numpy as np
import websockets.sync.client
from openpi_client import msgpack_numpy

REPLY_TIMEOUT_S = 900


class Session:
    def __init__(self, port, open_timeout=120):
        self._ws = websockets.sync.client.connect(f"ws://127.0.0.1:{port}", compression=None, max_size=None, open_timeout=open_timeout)
        self._ws.recv(timeout=open_timeout)   # the server's metadata
        self._packer = msgpack_numpy.Packer()

    def infer(self, request):
        self._ws.send(self._packer.pack(request))
        reply = self._ws.recv(timeout=REPLY_TIMEOUT_S)
        if isinstance(reply, str):
            raise RuntimeError(f"server error:\n{reply}")
        return msgpack_numpy.unpackb(reply)

    def close(self):
        self._ws.close()


if __name__ == "__main__":
    image = np.zeros((224, 224, 3), np.uint8)
    session = Session(int(sys.argv[1]), open_timeout=600)
    session.infer({"observation/image": image, "observation/wrist_image": image, "observation/state": np.zeros(8), "prompt": "warm up",
                   "libero_max_noise_seed": 0})
    session.close()
