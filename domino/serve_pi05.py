"""Serve a DOMINO pi0.5 checkpoint over a websocket; domino/eval.sh starts it from DOMINO's policy/pi05.

  .venv/bin/python <PAT>/domino/serve_pi05.py --checkpoint <dir with params/ and assets/> --port 18032
"""
import argparse
import logging
import pathlib

import websockets.asyncio.server
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import checkpoints
from openpi.training import config as openpi_config

CONFIG = "pi05_aloha_lora_base"


class Server(websocket_policy_server.WebsocketPolicyServer):
    async def run(self):
        # no keepalive pings: a client that is building its scene cannot answer them
        async with websockets.asyncio.server.serve(
                self._handler, self._host, self._port, compression=None, max_size=None,
                process_request=websocket_policy_server._health_check, ping_interval=None) as server:
            await server.serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=pathlib.Path)
    ap.add_argument("--port", required=True, type=int)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    assets = args.checkpoint / "assets"
    asset_id, = (p.name for p in assets.iterdir())
    policy = policy_config.create_trained_policy(
        openpi_config.get_config(CONFIG), args.checkpoint, norm_stats=checkpoints.load_norm_stats(assets, asset_id))
    Server(policy, host="127.0.0.1", port=args.port, metadata={}).serve_forever()


if __name__ == "__main__":
    main()
