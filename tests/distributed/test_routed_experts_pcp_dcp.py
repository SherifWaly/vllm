# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Combined context parallelism through the full sparse-MLA generator."""

import json
import time

import numpy as np
import pytest

from tests.models.deepseek_v32.test_shardq_sequence_parallel import (
    shardq_checkpoint as shardq_checkpoint,
)
from vllm import SamplingParams, TokensPrompt
from vllm.config import KVTransferConfig
from vllm.platforms import current_platform
from vllm.v1.simple_kv_offload.metrics import MetricName


def _metrics(llm):
    wanted = (
        "vllm:prefix_cache_hits",
        "vllm:external_prefix_cache_hits",
        MetricName.LOAD_BLOCKS.removesuffix("_total"),
        MetricName.PENDING_STORE_BLOCKS,
    )
    return {
        name: sum(m.value for m in llm.get_metrics() if m.name == name)
        for name in wanted
    }


def _run(vllm_runner, checkpoint, pcp, dcp):
    rng = np.random.default_rng(0)
    prompts = [
        TokensPrompt(prompt_token_ids=rng.integers(2, 1024, n).tolist())
        for n in (1025, 33)
    ]
    params = SamplingParams(
        temperature=0, max_tokens=4, ignore_eos=True, detokenize=False
    )
    with vllm_runner(
        checkpoint,
        tensor_parallel_size=1,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=dcp,
        dcp_comm_backend="ag_rs",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=pcp == 1,
        compilation_config=(
            {
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 2, 4, 8],
            }
            if pcp == 2
            else None
        ),
        enable_chunked_prefill=True,
        max_model_len=1536,
        max_num_batched_tokens=256,
        max_num_seqs=8,
        enable_prefix_caching=True,
        block_size=64,
        kv_cache_dtype="fp8_ds_mla",
        attention_config={"backend": "FLASHMLA_SPARSE"},
        kernel_config={
            "enable_jit_warmup": False,
            "enable_flashinfer_autotune": False,
        },
        gpu_memory_utilization=0.1,
        num_gpu_blocks_override=32,
        enable_return_routed_experts=True,
        aux_output_config={"max_bytes": 2 << 20},
        disable_log_stats=False,
        kv_transfer_config=KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"cpu_bytes_to_use": 256 << 20},
        ),
    ) as runner:
        llm = runner.get_llm()
        cfg = llm.llm_engine.vllm_config
        par = cfg.parallel_config
        assert par.prefill_context_parallel_size == pcp
        assert par.decode_context_parallel_size == dcp
        assert par.tensor_parallel_size == 1
        assert par.data_parallel_size == 1
        assert cfg.attention_config.backend.name == "FLASHMLA_SPARSE"
        assert cfg.cache_config.cache_dtype == "fp8_ds_mla"
        if pcp == 2:
            assert cfg.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"

        def generate(requests):
            outputs = llm.generate(requests, params, use_tqdm=False)
            rows = []
            for req, result in zip(requests, outputs, strict=True):
                completion = result.outputs[0]
                experts = completion.routed_experts
                assert experts is not None
                assert experts.shape == (len(req["prompt_token_ids"]) + 3, 2, 2)
                assert experts.dtype == np.uint8
                assert experts.max() < 4
                assert not experts[:, 0].any()
                rows.append(
                    (experts, list(completion.token_ids), result.num_cached_tokens or 0)
                )
            return rows

        cold = generate(prompts)
        assert all(cached == 0 for _, _, cached in cold)
        before = _metrics(llm)
        ((gpu_rows, _, gpu_tokens),) = generate(prompts[:1])
        after = _metrics(llm)
        assert (
            gpu_tokens > 0
            and after["vllm:prefix_cache_hits"] > before["vllm:prefix_cache_hits"]
        )
        assert (
            after["vllm:external_prefix_cache_hits"]
            == before["vllm:external_prefix_cache_hits"]
        )
        np.testing.assert_array_equal(gpu_rows[:gpu_tokens], cold[0][0][:gpu_tokens])

        filler = [
            TokensPrompt(prompt_token_ids=rng.integers(2, 1024, 1024).tolist())
            for _ in range(8)
        ]
        llm.generate(
            filler,
            SamplingParams(max_tokens=1, detokenize=False),
            use_tqdm=False,
        )
        deadline = time.monotonic() + 30
        while _metrics(llm)[MetricName.PENDING_STORE_BLOCKS]:
            assert time.monotonic() < deadline
            llm.generate(
                [TokensPrompt(prompt_token_ids=[1000])], params, use_tqdm=False
            )
        before = _metrics(llm)
        ((cpu_rows, _, cached),) = generate(prompts[:1])
        after = _metrics(llm)
        load_blocks = MetricName.LOAD_BLOCKS.removesuffix("_total")
        assert after[load_blocks] > before[load_blocks], (before, after)
        assert (
            after["vllm:external_prefix_cache_hits"]
            > before["vllm:external_prefix_cache_hits"]
        )
        assert cached > 0
        np.testing.assert_array_equal(cpu_rows[:cached], cold[0][0][:cached])
        print(
            "COMBINED_CACHE "
            + json.dumps(
                {
                    "tp": 1,
                    "pcp": pcp,
                    "dcp": dcp,
                    "gpu_hit_tokens": gpu_tokens,
                    "cpu_hit_tokens": after["vllm:external_prefix_cache_hits"]
                    - before["vllm:external_prefix_cache_hits"],
                    "cpu_blocks_loaded": after[load_blocks] - before[load_blocks],
                    "cached_routing_rows_exact": True,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return cold


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and current_platform.device_count() >= 2
    ),
    reason="Requires two Blackwell GPUs for the tested FlashMLA path.",
)
def test_routed_experts_combined_pcp_dcp(vllm_runner, shardq_checkpoint, monkeypatch):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    combined = _run(vllm_runner, shardq_checkpoint, pcp=2, dcp=2)
    baseline = _run(vllm_runner, shardq_checkpoint, pcp=1, dcp=1)
    overlaps = []
    for n, (left, _, _), (right, _, _) in zip(
        (1025, 33), combined, baseline, strict=True
    ):
        left, right = left[:n, 1:], right[:n, 1:]
        overlap = (left[..., :, None] == right[..., None, :]).any(axis=-1).mean()
        overlaps.append(float(overlap))
        assert overlap >= 0.90, overlaps
    print("COMBINED_PROMPT_EXPERT_OVERLAP", overlaps, flush=True)
