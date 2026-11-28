"""Deterministic batch samplers. Every batch is a pure function of (seed, absolute batch index): resuming at batch n
reproduces the uninterrupted stream exactly, on any number of hosts.

Manifest rows describe one demonstration each: `task_label`, `repo_id`, `episode_index`, `source_cohort` (1 = a task of
an earlier stage, 0 = a task of the current stage), `is_replay` (== source_cohort == 1) and the range of valid H-step
window starts [first_start_frame, stop_start_frame). The dataset index space concatenates the windows of all rows.
"""
from collections import defaultdict
import hashlib
import random

PRODUCTION_BATCH = 128


def _window(rng, spans):
    choice = rng.randrange(sum(count for _, count in spans))
    for offset, count in spans:
        if choice < count:
            return offset + choice
        choice -= count
    raise AssertionError("Invalid window selection")


class StageOneSampler:
    """Stage 1 (no replay): task-balanced batches. Every task gets batch // T samples, the remainder rotating over tasks
    every 8 batches; within a task an episode is drawn uniformly, then a window uniformly within it."""

    def __init__(self, rows, *, seed, manifest_sha256, batch_size, protocol):
        self.seed, self.manifest_sha256, self.protocol = int(seed), manifest_sha256, protocol
        self.global_batch_size = batch_size
        self.old_count = 0
        self.tasks = defaultdict(lambda: defaultdict(list))
        offset = 0
        for row in rows:
            if row["source_cohort"] != 1 or not row["is_replay"]:
                raise ValueError("Stage-1 manifests hold earlier-cohort rows only")
            count = row["stop_start_frame"] - row["first_start_frame"]
            self.tasks[row["task_label"]][row["repo_id"], row["episode_index"]].append((offset, count))
            offset += count
        self.task_keys = sorted(self.tasks)
        self.episode_keys = {task: sorted(self.tasks[task]) for task in self.task_keys}
        self.total_windows = offset

    def _rng(self, cursor, stream):
        if int(cursor) < 0:
            raise ValueError("Negative sampler cursor")
        raw = f"moe_old_balanced_v1/{self.seed}/{int(cursor)}/{stream}".encode()
        return random.Random(int.from_bytes(hashlib.sha256(raw).digest(), "big"))

    def batch(self, cursor):
        count = len(self.task_keys)
        start = cursor // 8 % count
        priority = self.task_keys[start:] + self.task_keys[:start]
        quotas = {task: self.global_batch_size // count + int(i < self.global_batch_size % count)
                  for i, task in enumerate(priority)}
        selected = []
        for task in self.task_keys:
            rng = self._rng(cursor, task)
            episodes = self.episode_keys[task]
            for _ in range(quotas[task]):
                episode = episodes[rng.randrange(len(episodes))]
                selected.append((_window(rng, self.tasks[task][episode]), task))
        self._rng(cursor, "shuffle").shuffle(selected)
        return dict(indices=[x[0] for x in selected], is_replay=[False] * len(selected))

    def sampling_state_dict(self, next_batch):
        return dict(protocol=self.protocol, next_batch=int(next_batch), seed=self.seed,
                    global_batch_size=self.global_batch_size, task_keys=self.task_keys, manifest_sha256=self.manifest_sha256)

    def validate_resume_state(self, state):
        if state != self.sampling_state_dict(state["next_batch"]) or state["next_batch"] < 0:
            raise ValueError("Stage-1 sampler resume identity differs")
        return state["next_batch"]


class ReplaySampler:
    """Later stages: `old_count` replay samples per batch (default batch // 8) and the rest from the current stage.

    New samples: an episode uniformly over all current-stage episodes, then a window. Replay samples: tasks in a
    priority order rotating every 8 batches (round robin), then an episode and a window of that task.
    """

    protocol = "lifelong_rotating_replay_v1"

    def __init__(self, rows, *, seed, manifest_sha256, batch_size, replay_per_batch=None):
        if type(batch_size) is not int or batch_size < PRODUCTION_BATCH or batch_size % PRODUCTION_BATCH:
            raise ValueError("Global batch must be a positive multiple of 128")
        self.global_batch_size = batch_size
        if batch_size != PRODUCTION_BATCH:
            self.protocol = f"lifelong_rotating_replay_bs{batch_size}_v1"
        self.seed, self.condition, self.manifest_sha256 = int(seed), "replay", manifest_sha256
        self.new_episodes, self.old_tasks = defaultdict(list), defaultdict(lambda: defaultdict(list))
        offset = 0
        for row in rows:
            count = int(row["stop_start_frame"]) - int(row["first_start_frame"])
            if count <= 0:
                raise ValueError("Empty span")
            cohort = int(row["source_cohort"])
            if cohort not in (0, 1) or bool(row["is_replay"]) != (cohort == 1):
                raise ValueError("Inconsistent cohort metadata")
            episode = (str(row["repo_id"]), int(row["episode_index"]))
            if cohort == 0:
                self.new_episodes[episode].append((offset, count))
            else:
                self.old_tasks[str(row["task_label"])][episode].append((offset, count))
            offset += count
        self.total_windows = offset
        self.new_keys = sorted(self.new_episodes)
        self.task_keys = sorted(self.old_tasks)
        self.old_episode_keys = {t: sorted(self.old_tasks[t]) for t in self.task_keys}
        if not self.new_keys or not self.task_keys:
            raise ValueError("A replay stage needs current-stage episodes and earlier-stage tasks")
        old = batch_size // 8 if replay_per_batch is None else int(replay_per_batch) * batch_size // PRODUCTION_BATCH
        if not 0 < old < batch_size:
            raise ValueError(f"Replay quota {old} must be in (0, {batch_size})")
        self.old_count, self.new_count = old, batch_size - old
        self.old_per_task = old // len(self.task_keys)

    def _rng(self, batch_index, stream):
        if int(batch_index) < 0:
            raise ValueError("Negative batch cursor")
        digest = hashlib.sha256(f"{self.protocol}/{self.seed}/{int(batch_index)}/{stream}".encode()).digest()
        return random.Random(int.from_bytes(digest, "big"))

    def batch(self, batch_index):
        new_rng, old_rng = self._rng(batch_index, "hang"), self._rng(batch_index, "old")
        selection = []
        for _ in range(self.new_count):
            episode = self.new_keys[new_rng.randrange(len(self.new_keys))]
            selection.append((_window(new_rng, self.new_episodes[episode]), 0))
        start = int(batch_index) // 8 % len(self.task_keys)
        priority = self.task_keys[start:] + self.task_keys[:start]
        for i in range(self.old_count):
            task = priority[i % len(priority)]
            keys = self.old_episode_keys[task]
            episode = keys[old_rng.randrange(len(keys))]
            selection.append((_window(old_rng, self.old_tasks[task][episode]), 1))
        self._rng(batch_index, "global_shuffle/" + self.condition).shuffle(selection)
        return dict(indices=[index for index, _ in selection], is_replay=[cohort == 1 for _, cohort in selection])

    def sampling_state_dict(self, next_batch):
        return {"protocol": self.protocol, "condition": self.condition, "seed": self.seed, "next_batch": int(next_batch),
                "global_batch_size": self.global_batch_size, "hang_per_batch": self.new_count,
                "old_per_batch": self.old_count, "old_per_task_per_batch": self.old_per_task,
                "retained_task_groups": self.task_keys, "manifest_sha256": self.manifest_sha256,
                "rng": "python_random_mt19937_seeded_sha256_per_absolute_batch_stream"}

    def validate_resume_state(self, state):
        expected = self.sampling_state_dict(state["next_batch"])
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"Replay sampler resume mismatch: {key}")
        if state["next_batch"] < 0:
            raise ValueError("Negative resumed cursor")
        return int(state["next_batch"])
