import msgspec
import pytest

from sglang.benchmark.goodput import calculate_goodput
from sglang.benchmark.traffic_requests import RequestFuncOutput
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_identical_attainment_can_hide_different_slo_overlaps():
    def response(ttft_ms, latency_ms, tokens):
        return RequestFuncOutput(
            success=True,
            ttft=ttft_ms / 1000,
            latency=latency_ms / 1000,
            output_len=tokens,
        )

    # Reverse the SLO order to check that keys follow the same metric order.
    slos = {"e2el": 300, "tpot": 50, "ttft": 100}
    passed = response(60, 180, 4)
    a = [passed, response(120, 240, 3), response(80, 320, 7)]
    b = [passed, response(120, 320, 6), response(60, 240, 4)]
    for outputs, expected in (
        (a, {"ttft+tpot": 1, "e2el": 1}),
        (b, {"ttft+e2el": 1, "tpot": 1}),
    ):
        metrics = calculate_goodput(outputs, slos, dur_s=1)
        assert metrics.request_goodput == 1
        assert metrics.slo_attainment == 1 / 3
        assert metrics.slo_attainment_by_metric == dict.fromkeys(slos, 2 / 3)
        assert msgspec.structs.asdict(metrics)["slo_violation_counts"] == expected


def test_failed_requests_are_misses_without_latency_violations():
    single = RequestFuncOutput(success=True, ttft=0.1, latency=0.1, output_len=1)
    outputs = [single, RequestFuncOutput(success=False)]
    metrics = calculate_goodput(outputs, {"ttft": 100, "tpot": 1}, dur_s=1)
    assert metrics.failed_requests == 1
    assert metrics.slo_violation_counts == {}
    assert metrics.slo_attainment == 0.5
    assert metrics.slo_attainment_by_metric == {"ttft": 0.5, "tpot": 0.5}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
