"""RoboCasa365 (12-D actions, 16-D state) windows read from a transcoded store (scripts/transcode_robocasa.py).

Camera slots and the state/action reordering follow the official robocasa-benchmark openpi integration.
"""
import bisect
import io
from pathlib import Path
import threading

import einops
import numpy as np
from PIL import Image

from openpi import transforms

# Policy camera slot <- RoboCasa camera.
CAMERAS = {"cam_high": "robot0_agentview_left", "cam_left_wrist": "robot0_eye_in_hand", "cam_right_wrist": "robot0_agentview_right"}
# Dataset layout -> official policy layout.
# state:  base_pos3 base_quat4 eef_pos3 eef_quat4 grip2  ->  eef_pos3 eef_quat4 base_pos3 base_quat4 grip2
# action: base4 mode1 eef_pos3 eef_rot3 grip1            ->  eef_pos3 eef_rot3 grip1 base4 mode1
STATE_PERMUTATION = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
ACTION_PERMUTATION = [5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4]
STATE_DIM, ACTION_DIM = 16, 12


class RobocasaInputs(transforms.DataTransformFn):
    """Camera slots only: state/actions are already in the official policy layout and are used unchanged."""

    def __call__(self, data: dict) -> dict:
        images = {name: einops.rearrange(np.asarray(img), "c h w -> h w c") for name, img in data["images"].items()}
        inputs = {
            "image": {"base_0_rgb": images["cam_high"], "left_wrist_0_rgb": images["cam_left_wrist"],
                      "right_wrist_0_rgb": images["cam_right_wrist"]},
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.True_},
            "state": np.asarray(data["state"], np.float32),
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], np.float32)
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


class RobocasaOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :ACTION_DIM])}


def physical_transforms():
    return transforms.Group(inputs=[RobocasaInputs()], outputs=[RobocasaOutputs()])


class Store:
    """Lazy per-process access to the transcoded JPEG shards and flat state/action tables."""

    def __init__(self, root):
        self.root = Path(root)
        self.tables, self.offsets, self.blobs = {}, {}, {}
        self.lock = threading.Lock()

    def table(self, repo):
        with self.lock:
            if repo not in self.tables:
                with np.load(self.root / repo / "table.npz") as table:
                    self.tables[repo] = (table["state"][:, STATE_PERMUTATION], table["action"][:, ACTION_PERMUTATION])
            return self.tables[repo]

    def frame(self, repo, camera, chunk, file, number):
        key = (repo, camera, chunk, file)
        with self.lock:
            if key not in self.blobs:
                stem = self.root / repo / "frames" / camera / f"chunk-{chunk:03d}-file-{file:03d}"
                self.offsets[key] = np.load(f"{stem}.off.npy")
                self.blobs[key] = np.memmap(f"{stem}.bin", dtype=np.uint8, mode="r")
            offsets, blob = self.offsets[key], self.blobs[key]
        begin, end = offsets[number], offsets[number + 1]
        if end <= begin:
            raise ValueError(f"Frame was not transcoded: {key} {number}")
        with Image.open(io.BytesIO(blob[begin:end].tobytes())) as image:
            return np.asarray(image.convert("RGB")).transpose(2, 0, 1)


class RawWindows:
    def __init__(self, rows, horizon, store_root):
        self.spans = rows
        self.horizon = horizon
        self.store = Store(store_root)
        self.prefix = np.cumsum([r["stop_start_frame"] - r["first_start_frame"] for r in self.spans]).tolist()
        if not self.prefix or any(r["split"] != "train" or r["stop_start_frame"] <= r["first_start_frame"] for r in self.spans):
            raise ValueError("Require nonempty, train-only complete windows")
        if any(r["stop_start_frame"] + horizon - 1 > r["frames"] for r in self.spans):
            raise ValueError("Window exceeds its episode; padding is forbidden")

    def __len__(self):
        return self.prefix[-1]

    def sample_metadata(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        pos = bisect.bisect_right(self.prefix, index)
        offset = self.prefix[pos - 1] if pos else 0
        return {**self.spans[pos], "start_frame": self.spans[pos]["first_start_frame"] + index - offset}

    def __getitem__(self, index):
        row = self.sample_metadata(index)
        start = row["start_frame"]
        state, action = self.store.table(row["repo_id"])
        first = row["global_start"] + start
        actions = np.asarray(action[first:first + self.horizon], np.float32)
        images = {}
        for name, camera in CAMERAS.items():
            info = row["cameras"][camera]
            images[name] = self.store.frame(row["repo_id"], camera, info["chunk"], info["file"], info["first"] + start)
        if actions.shape != (self.horizon, ACTION_DIM) or not np.isfinite(actions).all():
            raise ValueError("Invalid physical action chunk")
        return dict(images=images, state=np.asarray(state[first], np.float32), actions=actions, prompt=row["instruction"])
