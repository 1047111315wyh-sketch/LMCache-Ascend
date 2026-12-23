# SPDX-License-Identifier: Apache-2.0

# Standard
from unittest.mock import Mock, patch

# Third Party
import pytest
import torch

# First Party
from lmcache_ascend.v1.npu_hole_connector import VLLMBufferLayerwiseNPUHoleConnector


@pytest.mark.parametrize("cache_positions", [True, False])
def test_hole_waits_for_position_init_before_first_load(cache_positions):
    connector = VLLMBufferLayerwiseNPUHoleConnector.__new__(
        VLLMBufferLayerwiseNPUHoleConnector
    )
    connector.kv_device = torch.device("cpu")
    connector._prepare_transfer_context = Mock(return_value=torch.arange(8))
    connector._allocate_gpu_buffers = Mock(return_value=(Mock(), Mock()))
    connector._buffer_flush_events = {}
    connector._buffer_load_events = {}
    connector._buffer_rope_events = {}
    connector._buffer_scatter_events = {}
    connector._emit_hole_reuse_timer = Mock()
    connector._hole_skip_gap_zeroing_enabled = False
    connector.cache_positions = cache_positions
    connector.fused_rotary_emb = Mock()
    connector.num_layers = 2
    connector.load_stream = Mock()
    producer = Mock()
    calls = Mock()

    module = "lmcache_ascend.v1.npu_hole_connector"
    with (
        patch(f"{module}.trace_flow_enabled", return_value=False),
        patch.object(torch.cuda, "current_stream", return_value=producer),
        patch.object(torch, "arange", wraps=torch.arange) as arange,
        patch.object(torch, "zeros", wraps=torch.zeros) as zeros,
    ):
        calls.attach_mock(arange, "new_positions")
        calls.attach_mock(zeros, "old_positions")
        calls.attach_mock(connector.load_stream.wait_stream, "wait")
        transfer = connector.batched_to_gpu([0, 5], [3, 8], prefix_end=8)
        # The first yield hands control back to the caller for layer 0.
        next(transfer)
        transfer.close()

    if cache_positions:
        assert [c[0] for c in calls.mock_calls] == [
            "new_positions",
            "old_positions",
            "wait",
        ]
        connector.load_stream.wait_stream.assert_called_once_with(producer)
    else:
        assert not calls.mock_calls
