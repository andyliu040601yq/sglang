"""Goodput for the serving benchmark: the requests that met every given latency SLO."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import msgspec

from sglang.benchmark.result_table import print_rows, print_section

if TYPE_CHECKING:
    from sglang.benchmark.traffic_requests import RequestFuncOutput

GOODPUT_SLO_METRICS = ("ttft", "tpot", "e2el")


class GoodputMetrics(msgspec.Struct, frozen=True):
    """Field names are the keys written to the benchmark result file."""

    goodput_slos_ms: dict[str, float]
    request_goodput: float  # good requests per second
    slo_attainment: float  # good requests / requests sent
    slo_attainment_by_metric: dict[str, float]
    slo_violation_counts: dict[str, int] = msgspec.field(default_factory=dict)
    failed_requests: int = 0


def calculate_goodput(
    outputs: list[RequestFuncOutput], goodput_slos: dict[str, float], dur_s: float
) -> GoodputMetrics:
    num_good = 0
    num_met = dict.fromkeys(goodput_slos, 0)
    violations = Counter()
    failed_requests = 0
    # Keep combination keys stable across CLI argument orders.
    objectives = sorted(goodput_slos, key=GOODPUT_SLO_METRICS.index)
    for output in outputs:
        if not output.success:
            failed_requests += 1
            continue
        # A single-token response has no inter-token interval; its TPOT counts as 0.
        tpot = 0.0
        if output.output_len > 1:
            tpot = (output.latency - output.ttft) / (output.output_len - 1)
        observed_ms = {
            "ttft": output.ttft * 1000,
            "tpot": tpot * 1000,
            "e2el": output.latency * 1000,
        }
        missed = []
        for name in objectives:
            if observed_ms[name] <= goodput_slos[name]:
                num_met[name] += 1
            else:
                missed.append(name)
        if missed:
            violations["+".join(missed)] += 1
        else:
            num_good += 1
    return GoodputMetrics(
        goodput_slos_ms=goodput_slos,
        slo_violation_counts=dict(sorted(violations.items())),
        failed_requests=failed_requests,
        request_goodput=num_good / dur_s,
        slo_attainment=num_good / len(outputs),
        slo_attainment_by_metric={
            name: count / len(outputs) for name, count in num_met.items()
        },
    )


def print_goodput(goodput: GoodputMetrics) -> None:
    slos = " ".join(f"{name}:{slo:g}" for name, slo in goodput.goodput_slos_ms.items())
    print_section("Goodput")
    print_rows(
        [
            ("SLOs (ms):", slos, ""),
            ("Request goodput (req/s):", goodput.request_goodput, ".2f"),
            ("SLO attainment (%):", goodput.slo_attainment * 100, ".2f"),
        ]
        + [
            (f"{name.upper()} SLO attainment (%):", attainment * 100, ".2f")
            for name, attainment in goodput.slo_attainment_by_metric.items()
        ]
    )
    if goodput.slo_violation_counts or goodput.failed_requests:
        print_section("Goodput misses (requests)")
        print_rows(
            [
                (f"{names.upper()} only:", count, "")
                for names, count in goodput.slo_violation_counts.items()
            ]
            + [("Failed requests:", goodput.failed_requests, "")]
        )
