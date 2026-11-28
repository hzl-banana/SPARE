"""Small multi-host helpers."""
import os

import jax
from jax.experimental import multihost_utils as mh
import numpy as np


def init_distributed():
    """One JAX process per node: WORLD_SIZE nodes, this node's RANK, coordinator MASTER_ADDR:MASTER_PORT."""
    count = int(os.environ.get("WORLD_SIZE", "1"))
    if count > 1:
        jax.distributed.initialize(coordinator_address=f"{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
                                   num_processes=count, process_id=int(os.environ["RANK"]))


def scalar(value):
    return int(np.asarray(value.addressable_data(0) if isinstance(value, jax.Array) else value))


def host(value):
    return jax.tree.map(lambda a: np.asarray(a.addressable_data(0) if isinstance(a, jax.Array) else a), value)


def barrier(name):
    if jax.process_count() > 1:
        mh.sync_global_devices(name)


def gather(tree):
    return jax.tree.map(lambda x: np.asarray(mh.process_allgather(x, tiled=True)), tree)


def broadcast(value):
    return mh.broadcast_one_to_all(value)
