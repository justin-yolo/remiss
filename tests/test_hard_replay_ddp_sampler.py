from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.runtime.hard_replay import (
    MixedReplayBatchSampler,
    ReplayCandidate,
    ReplayIndex,
)


def _candidate(dataset_index: int, *, cap: int = 1) -> ReplayCandidate:
    return ReplayCandidate(
        dataset_index=dataset_index,
        weight=1.0,
        cap=cap,
        active_gt_count=1,
        priority=1.0,
    )


def _replay_index(candidates: list[ReplayCandidate], *, ratio: float = 0.75) -> ReplayIndex:
    return ReplayIndex(
        enabled=True,
        epoch=5,
        requested_ratio=ratio,
        image_candidates=candidates,
        active_gt_counts={candidate.dataset_index: 1 for candidate in candidates},
        summary={"replay_num_active_gt": len(candidates)},
    )


def _sampler(rank: int, replay_index: ReplayIndex) -> MixedReplayBatchSampler:
    sampler = MixedReplayBatchSampler(
        dataset_size=16,
        batch_size=4,
        shuffle=False,
        max_replays_per_batch=2,
        replacement=True,
        seed=123,
        rank=rank,
        world_size=2,
    )
    sampler.set_replay_index(replay_index, epoch=5)
    return sampler


def test_distributed_replay_count_sync_does_not_all_reduce_cpu_tensor(monkeypatch):
    class _FakeDeviceTensor:
        def __init__(self, value: int, device: torch.device) -> None:
            self._value = int(value)
            self.device = device

        def item(self) -> int:
            return self._value

        def cpu(self):
            return self

    real_tensor = torch.tensor

    def fake_tensor(data, *args, **kwargs):
        if (
            data == [6]
            and kwargs.get("dtype") is torch.long
            and kwargs.get("device") is not None
        ):
            return _FakeDeviceTensor(6, torch.device(kwargs["device"]))
        return real_tensor(data, *args, **kwargs)

    def fake_all_reduce(tensor, op=None):
        if torch.device(tensor.device).type == "cpu":
            raise RuntimeError("No backend type associated with device type cpu")

    monkeypatch.setattr(torch, "tensor", fake_tensor)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    sampler = _sampler(0, _replay_index([_candidate(index, cap=1) for index in range(6)]))

    list(sampler)


def test_distributed_replay_count_sync_equalizes_rank_batch_counts(monkeypatch):
    calls = []

    def fake_all_reduce(tensor, op=None):
        assert op is dist.ReduceOp.MIN
        calls.append(int(tensor.item()))
        tensor.fill_(0)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    rank0 = _sampler(0, _replay_index([_candidate(index, cap=1) for index in range(6)]))
    rank1 = _sampler(1, _replay_index([]))

    rank0_batches = list(rank0)
    rank1_batches = list(rank1)

    assert calls == [6, 0]
    assert len(rank0_batches) == len(rank1_batches) == 2
    assert rank0.last_summary["replay_budget_actual"] == 0
    assert rank1.last_summary["replay_budget_actual"] == 0


def test_replay_count_positions_are_rank_independent():
    rank0 = _sampler(0, _replay_index([_candidate(index, cap=4) for index in range(8)]))
    rank1 = _sampler(1, _replay_index([_candidate(index, cap=4) for index in range(8)]))

    rank0_counts = rank0._build_replay_counts(total_replays=6, num_batches=5, seed_offset=31)
    rank1_counts = rank1._build_replay_counts(total_replays=6, num_batches=5, seed_offset=31)

    assert rank0_counts == rank1_counts
    assert sum(rank0_counts) == 6


def test_len_matches_iter_count_across_ranks(monkeypatch):
    # rank0: 6 candidates (cap=1), rank1: 0 candidates — asymmetric.
    # The MIN collective should equalise batch counts across both ranks.
    # We emulate the MIN by writing the known minimum (0) into the tensor.
    def fake_all_reduce(tensor, op=None):
        assert op is dist.ReduceOp.MIN
        tensor.fill_(0)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    rank0 = _sampler(0, _replay_index([_candidate(index, cap=1) for index in range(6)]))
    rank1 = _sampler(1, _replay_index([]))

    rank0_batches = list(rank0)
    rank1_batches = list(rank1)

    # len() must equal the actual number of batches yielded by __iter__ on each rank.
    assert len(rank0) == len(rank0_batches)
    assert len(rank1) == len(rank1_batches)

    # After MIN sync both ranks must produce the same number of batches.
    assert len(rank0_batches) == len(rank1_batches)


def test_sync_happens_in_set_replay_index_not_iter(monkeypatch):
    # The all_reduce collective must fire exactly once — inside set_replay_index —
    # and must NOT be called again when __iter__ is consumed.
    all_reduce_calls = []

    def fake_all_reduce(tensor, op=None):
        assert op is dist.ReduceOp.MIN
        all_reduce_calls.append(int(tensor.item()))
        tensor.fill_(0)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    sampler = _sampler(0, _replay_index([_candidate(index, cap=1) for index in range(6)]))

    # set_replay_index (called inside _sampler) should have triggered exactly one collective.
    assert len(all_reduce_calls) == 1

    # Iterating must not trigger any additional collective.
    list(sampler)
    assert len(all_reduce_calls) == 1


def test_base_only_yields_no_replays_no_collective(monkeypatch):
    # When base_only is True the sampler must yield only plain integer base batches
    # (no HardReplaySampleRef entries) and must not call any collective.
    all_reduce_calls = []

    def fake_all_reduce(tensor, op=None):
        all_reduce_calls.append(int(tensor.item()))
        tensor.fill_(0)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    import math

    candidates = [_candidate(index, cap=1) for index in range(6)]
    replay_idx = _replay_index(candidates)

    # set_replay_index fires the collective; clear the count before testing __iter__.
    sampler = _sampler(0, replay_idx)
    all_reduce_calls.clear()

    sampler.set_base_only(True)

    batches = list(sampler)

    # No additional collective must fire during iteration.
    assert all_reduce_calls == []

    # Every element in every batch must be a plain int (no HardReplaySampleRef).
    from scripts.runtime.hard_replay import HardReplaySampleRef
    for batch in batches:
        for item in batch:
            assert not isinstance(item, HardReplaySampleRef), (
                f"base_only sampler yielded a HardReplaySampleRef: {item}"
            )

    # Batch count must match ceil(rank_base_samples / batch_size).
    rank_base = sampler._rank_base_sample_count()
    expected_batches = math.ceil(rank_base / sampler.batch_size)
    assert len(batches) == expected_batches
