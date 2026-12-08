import sqlite3

from benchmarks.nsys_decode import attribute


def test_kernel_correlation_preserves_rank_and_decode_scope(tmp_path):
    path = tmp_path / "trace.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE StringIds (id INTEGER, value TEXT);
            CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, globalTid INTEGER, text TEXT, textId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER, nameId INTEGER
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER, end INTEGER, globalPid INTEGER,
                correlationId INTEGER, shortName INTEGER, demangledName INTEGER, deviceId INTEGER
            );
            INSERT INTO StringIds VALUES
                (1, 'cudaLaunchKernel'), (2, 'ncclAllReduce'), (3, 'gemm'), (4, 'minisgl:decode');
            INSERT INTO NVTX_EVENTS VALUES
                (0, 30, 16777217, NULL, 4),
                (0, 30, 33554433, 'minisgl:prefill', NULL);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (10, 12, 16777217, 1, 1), (10, 12, 33554433, 1, 1);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (13, 80, 16777216, 1, 2, NULL, 0), (13, 99, 33554432, 1, 3, NULL, 1);
        """)
    stats, names = attribute(path)
    assert stats["decode_cuda_kernels"] == 1
    assert stats["kernel_family_pct"] == {"nccl": 100.0}
    assert stats["decode_host_launch_api_ms_sum_per_rank"] == 2 / 1e6
    assert names == {(0, "nccl", "ncclAllReduce"): 67}
