"""CPU-only readiness checks for the two Newton projection benchmarks."""

from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy  # Load before torch on Windows.
import torch.distributed as dist
import torch.multiprocessing as mp

from benchmark_regbn_shards import prepare_collective, run, verify_inputs
from probe_regbn_distributed import SharedGroup


def _worker(rank, url):
    with ExitStack() as stack:
        if isinstance(url, tuple):
            # The Windows torch build advertises Gloo but lacks a socket backend.
            group = SharedGroup(rank, *url)
            def reduce(value, op):
                assert op == dist.ReduceOp.MAX
                group.reduce(value, max)
            stack.enter_context(patch.object(dist, "all_reduce", reduce))
            stack.enter_context(patch.object(dist, "get_rank", return_value=rank))
        else:
            dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url,
                                    timeout=timedelta(seconds=30))
            stack.callback(dist.destroy_process_group)
        with prepare_collective("healthy input", "cpu"):
            pass
        for failed_rank in (0, 1):
            expected = ("fixture error" if rank == failed_rank else
                        "Another rank failed during verification")
            with unittest.TestCase().assertRaisesRegex(RuntimeError, expected):
                with prepare_collective("verification", "cpu"):
                    if rank == failed_rank:
                        raise RuntimeError("fixture error")


class ShardStartupTests(unittest.TestCase):
    def test_reject_mixed_roots_before_opening_cache(self):
        with patch.object(run, "__file__", str(run.ROOT / "alias/execution/arcc/selective_correction/run.py")):
            with self.assertRaisesRegex(RuntimeError, "physical ARCC_PROJECT_ROOT"):
                verify_inputs(None)

    def test_workers_agree_before_broadcast(self):
        with tempfile.TemporaryDirectory() as folder:
            url = (Path(folder) / "store").as_uri()
            if sys.platform == "win32" or not dist.is_gloo_available():
                ctx = mp.get_context("spawn")
                url = (ctx.RawArray("i", 2), ctx.Barrier(2))
            mp.spawn(_worker, args=(url,), nprocs=2)
