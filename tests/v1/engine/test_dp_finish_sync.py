# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

from vllm.config import ParallelConfig
from vllm.v1.engine.core import DPEngineCoreProc


def _make_dp_engine(finish_sync_interval: int) -> DPEngineCoreProc:
    engine = DPEngineCoreProc.__new__(DPEngineCoreProc)
    engine.step_counter = 0
    engine.finish_sync_interval = finish_sync_interval
    engine.dp_group = object()
    engine.pending_pause = False
    engine.ignore_start_dp_wave = False
    return engine


def test_dp_finish_sync_respects_interval() -> None:
    engine = _make_dp_engine(finish_sync_interval=3)

    with patch.object(
        ParallelConfig,
        "sync_dp_state",
        return_value=(False, False),
    ) as sync_dp_state:
        assert engine._has_global_unfinished_reqs(False) is True
        assert engine._has_global_unfinished_reqs(False) is True
        sync_dp_state.assert_not_called()

        assert engine._has_global_unfinished_reqs(False) is False
        sync_dp_state.assert_called_once_with(
            engine.dp_group,
            has_unfinished=False,
            pending_pause=False,
        )


def test_dp_finish_sync_interval_one_checks_every_step() -> None:
    engine = _make_dp_engine(finish_sync_interval=1)

    with patch.object(
        ParallelConfig,
        "sync_dp_state",
        return_value=(True, False),
    ) as sync_dp_state:
        assert engine._has_global_unfinished_reqs(True) is True
        assert engine._has_global_unfinished_reqs(False) is True
        assert sync_dp_state.call_count == 2
