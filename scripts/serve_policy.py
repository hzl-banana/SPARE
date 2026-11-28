#!/usr/bin/env python3
"""Serve a SPARE checkpoint over the openpi websocket protocol (openpi_client.websocket_client_policy).

    python scripts/serve_policy.py --checkpoint $SPARE_RUNS/robotwin_s3/checkpoints/30000 --port 8000 [--temperature 0.5]

Request:  {"images": {"cam_high", "cam_left_wrist", "cam_right_wrist": uint8 (3, H, W)}, "state": float32, "prompt": str}
Response: {"actions": (50, 14) RoboTwin joint targets | (50, 12) RoboCasa actions, "policy_timing": {...}}
"""
import argparse
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np


def dummy_request(bench):
    images = {k: np.zeros((3, 224, 224), np.uint8) for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")}
    return dict(images=images, state=np.zeros(14 if bench == "robotwin" else 16, np.float32), prompt="warm up")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--temperature", type=float, default=None,
                        help="initial-noise scale (default: 0.5 on RoboTwin, 1.0 on RoboCasa)")
    parser.add_argument("--norm-stats-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from spare import inference

    policy = inference.load_policy(args.checkpoint, temperature=args.temperature, norm_stats_dir=args.norm_stats_dir, seed=args.seed)
    out = policy.infer(dummy_request(policy.metadata["bench"]))  # compile before accepting clients
    if not np.isfinite(out["actions"]).all():
        raise RuntimeError("Non-finite warm-up actions")
    logging.info("loaded %s: %s, warm-up actions %s", args.checkpoint, policy.metadata, out["actions"].shape)
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
