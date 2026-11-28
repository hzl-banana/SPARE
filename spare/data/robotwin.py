"""RoboTwin 2.0 (aloha-agilex, 14-D joint actions) windows read from the official HDF5 demonstrations."""
import bisect
import io
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from openpi import transforms
from openpi.policies import aloha_policy

CAMERAS = {"cam_high": "head_camera", "cam_left_wrist": "left_camera", "cam_right_wrist": "right_camera"}
JOINT_MASK = transforms.make_bool_mask(6, -1, 6, -1)  # joints as deltas, grippers absolute


def physical_transforms():
    return transforms.Group(inputs=[aloha_policy.AlohaInputs(adapt_to_pi=True), transforms.DeltaActions(JOINT_MASK)],
                            outputs=[transforms.AbsoluteActions(JOINT_MASK), aloha_policy.AlohaOutputs(adapt_to_pi=True)])


class RawWindows:
    """Index space: the concatenated window starts of every manifest row. A row's `hdf5_path` is relative to the
    RoboTwin 2.0 data root (<task>/aloha-agilex_clean_50/data/episode<i>.hdf5); `hdf5_bytes` pins the file size."""

    def __init__(self, rows, horizon, data_root, verify_sizes=True):
        self.spans = rows
        self.horizon = horizon
        self.root = Path(data_root)
        self.prefix = np.cumsum([r["stop_start_frame"] - r["first_start_frame"] for r in self.spans]).tolist()
        if not self.prefix or any(r["split"] != "train" or r["stop_start_frame"] <= r["first_start_frame"] for r in self.spans):
            raise ValueError("Require nonempty, train-only complete windows")
        for row in self.spans:
            if row["stop_start_frame"] + horizon - 1 > row["frames"]:
                raise ValueError("Window exceeds its episode; padding is forbidden")
            if verify_sizes:
                path = self.root / row["hdf5_path"]
                if not path.is_file():
                    raise FileNotFoundError(f"Missing RoboTwin demonstration {path}")
                if path.stat().st_size != row["hdf5_bytes"]:
                    raise ValueError(f"RoboTwin demonstration {path} differs from the manifest ({row['hdf5_bytes']} bytes)")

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
        with h5py.File(self.root / row["hdf5_path"], "r") as source:
            actions = np.asarray(source["joint_action/vector"][start:start + self.horizon], np.float32)
            images = {}
            for camera, key in CAMERAS.items():
                encoded = source[f"observation/{key}/rgb"][start].tobytes()
                with Image.open(io.BytesIO(encoded)) as image:
                    images[camera] = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
        if actions.shape != (self.horizon, 14) or not np.isfinite(actions).all():
            raise ValueError("Invalid physical action chunk")
        return dict(images=images, state=actions[0].copy(), actions=actions, prompt=row["instruction"])
