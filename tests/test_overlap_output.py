from contextlib import nullcontext
from types import SimpleNamespace

import torch
from minisgl.core import Req, SamplingParams
from minisgl.scheduler import Scheduler


def test_host_emits_final_token_when_gpu_has_already_reached_stop():
    req = Req(
        input_ids=torch.tensor([15, 16], dtype=torch.int32),
        table_idx=0,
        cached_len=0,
        output_len=4,
        uid=1,
        sampling_params=SamplingParams(max_tokens=4, ignore_eos=True),
        cache_handle=None,
    )
    req.device_len = req.max_device_len
    req.append_host(torch.tensor([21, 22], dtype=torch.int32))
    replies = []
    freed = []
    scheduler = SimpleNamespace(
        cache_manager=SimpleNamespace(lazy_free_region=nullcontext),
        finished_reqs=set(),
        spec=None,
        decode_manager=SimpleNamespace(remove_req=lambda req: None),
        _free_req_resources=freed.append,
        send_result=replies.extend,
    )
    batch = SimpleNamespace(reqs=[req], is_prefill=False)
    for token_id in (23, 24):
        copy_done = SimpleNamespace(synchronize=lambda: None)
        data = (SimpleNamespace(batch=batch), (None, torch.tensor([token_id]), copy_done))
        Scheduler._process_last_data(scheduler, data)
    assert [(reply.next_token, reply.finished) for reply in replies] == [(23, False), (24, True)]
    assert freed == [req]
