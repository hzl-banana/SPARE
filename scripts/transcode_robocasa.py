#!/usr/bin/env python3
"""Transcode a RoboCasa365 LeRobot-v3 dataset into the random-access store read by spare.data.robocasa.

    python scripts/transcode_robocasa.py --data <dir with the LeRobot repos> --repo robocasa365-pretrain-atomic --out $ROBOCASA_STORE
    python scripts/transcode_robocasa.py --data ... --repo robocasa365-pretrain-composite --out $ROBOCASA_STORE

Output per repo:
  <out>/<repo>/frames/<cam>/chunk-CCC-file-FFF.bin      concatenated JPEG (quality 92) bytes of every frame of that mp4
  <out>/<repo>/frames/<cam>/chunk-CCC-file-FFF.off.npy  int64 [n_frames + 1] byte offsets
  <out>/<repo>/table.npz                                per global frame index: state[16], action[12], episode index
  <out>/<repo>/episodes.json                            per episode: global start/length, task, language, per-camera position

The manifests in data/manifests reference episodes by (repo_id, episode_index, global_start, cameras), i.e. by this
layout of the official pretrain-human mirrors. `--tasks` (JSON list of task classes) skips the frames of other tasks.
Requires the `robocasa` extra (av, opencv-python, pandas, pyarrow).
"""
import argparse
import glob
import json
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

CAMS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
QUALITY = 92
FPS = 20


def transcode_file(job):
    source, binary, offsets, keep = job
    if Path(offsets).exists():
        return str(binary), int(np.load(offsets).shape[0] - 1)
    mask = None
    if keep is not None:
        mask = np.zeros(max(e for _, e in keep), bool)
        for first, end in keep:
            mask[first:end] = True
    tmp = Path(str(binary) + ".part")
    positions, written = [0], 0
    with av.open(source) as container, open(tmp, "wb") as out:
        container.streams.video[0].thread_type = "AUTO"
        for number, frame in enumerate(container.decode(video=0)):
            if mask is not None and not (number < len(mask) and mask[number]):
                positions.append(written)
                continue
            rgb = frame.to_ndarray(format="rgb24")
            ok, encoded = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
            if not ok:
                raise RuntimeError(f"JPEG encode failed: {source}")
            data = encoded.tobytes()
            out.write(data)
            written += len(data)
            positions.append(written)
    tmp.rename(binary)
    np.save(offsets, np.asarray(positions, np.int64))
    return str(binary), len(positions) - 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--tasks", type=Path, help="JSON list of task classes to keep; other frames are skipped")
    args = parser.parse_args()
    root, out = args.data / args.repo, args.out / args.repo
    episodes = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "meta/episodes/chunk-*/*.parquet")))], ignore_index=True)
    keep_tasks = set(json.loads(args.tasks.read_text())) if args.tasks else None
    selected = episodes if keep_tasks is None else episodes[episodes.source_prefix.str.split("/").str[2].isin(keep_tasks)]
    jobs = []
    for cam in CAMS:
        key = f"videos/observation.images.{cam}"
        pairs = sorted({(int(c), int(f)) for c, f in zip(episodes[f"{key}/chunk_index"], episodes[f"{key}/file_index"])})
        (out / "frames" / cam).mkdir(parents=True, exist_ok=True)
        for chunk, file in pairs:
            stem = out / "frames" / cam / f"chunk-{chunk:03d}-file-{file:03d}"
            sub = selected[(selected[f"{key}/chunk_index"] == chunk) & (selected[f"{key}/file_index"] == file)]
            if keep_tasks is not None and sub.empty:
                continue
            keep = None if keep_tasks is None else [(int(round(float(a) * FPS)), int(round(float(a) * FPS)) + int(n))
                                                    for a, n in zip(sub[f"{key}/from_timestamp"], sub.length)]
            jobs.append((str(root / f"videos/observation.images.{cam}/chunk-{chunk:03d}/file-{file:03d}.mp4"),
                         stem.with_suffix(".bin"), stem.with_suffix(".off.npy"), keep))
    with Pool(args.workers) as pool:
        counts = dict(pool.imap_unordered(transcode_file, jobs))
    print(json.dumps(dict(repo=args.repo, files=len(jobs), frames=sum(counts.values()))), flush=True)
    data = pd.concat([pd.read_parquet(f, columns=["observation.state", "action", "episode_index", "index", "frame_index"])
                      for f in sorted(glob.glob(str(root / "data/chunk-*/*.parquet")))], ignore_index=True).sort_values("index")
    if not (data["index"].to_numpy() == np.arange(len(data))).all():
        raise ValueError("Global frame index is not contiguous")
    np.savez(out / "table.npz", state=np.stack(data["observation.state"].to_numpy()).astype(np.float32),
             action=np.stack(data["action"].to_numpy()).astype(np.float32), episode=data["episode_index"].to_numpy().astype(np.int32))
    rows = []
    for _, e in episodes.iterrows():
        row = dict(episode=int(e.episode_index), start=int(e.dataset_from_index), length=int(e.length), task=e.source_prefix.split("/")[2],
                   source_prefix=e.source_prefix, language=str(e.tasks[0]) if len(e.tasks) else "")
        for cam in CAMS:
            key = f"videos/observation.images.{cam}"
            row[cam] = dict(chunk=int(e[f"{key}/chunk_index"]), file=int(e[f"{key}/file_index"]),
                            first=int(round(float(e[f"{key}/from_timestamp"]) * FPS)))
        rows.append(row)
    (out / "episodes.json").write_text(json.dumps(rows))
    print(json.dumps(dict(repo=args.repo, episodes=len(rows), frames=len(data))), flush=True)


if __name__ == "__main__":
    main()
