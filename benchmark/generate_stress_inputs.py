"""
generate_stress_inputs.py — Generate seeded adversarial/stress tokenized inputs to expose
greedy-output mismatches, cache alignment bugs, tie-breaking errors, and chunk
boundary edge cases.

All generated requests conform to the Official Evaluation Envelope in
`problem-statement.md`:
  - Burst: 1-24 requests, prompt_len 1-768, output_tokens 1-64
  - Pressure: 5-24 requests (4 steady streams at t=0 with output_tokens 12-64)
  - Valid Qwen/Qwen2.5-1.5B token IDs (plus optional EOS / repetitive patterns)

Usage:
    python benchmark/generate_stress_inputs.py
    python run_benchmark.py --inputs stress-inputs/seed_42.json --trials 1 --out results/stress_seed_42.json

Each run_benchmark invocation runs baseline, optimized, and ablation against
the same input file. Repeat it for seed_123.json, seed_456.json, seed_789.json,
and seed_2026.json to compare all five independent sets.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
DEFAULT_SEEDS = (42, 123, 456, 789, 2026)


TEXT_CORPUS = [
    # 1. Operational notes & observations (expanded)
    (
        "Read these notes from the materials room and continue the inventory in the same format.\n"
        "A volunteer labels a blue crate with the inspection date and returns the clipboard to the desk.\n"
        "The notebook describes why four measuring cups gave different readings for the same amount of sand.\n"
        "Two rolls of copper wire were moved from shelf C4 to the dry cabinet after minor surface oxidation appeared.\n"
        "Check the digital scale against the 500-gram brass reference weight before logging any afternoon deliveries.\n"
        "Unlabeled sample jars found near the wash sink must be quarantined until the morning supervisor confirms their contents.\n"
    ),
    # 2. Python algorithm: Binary Search (expanded)
    (
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
        "\n"
        "def lower_bound(arr, target):\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n"
    ),
    # 3. Formal mathematics: Inner product spaces (expanded)
    (
        "Theorem 1 (Cauchy-Schwarz Inequality): For all vectors u and v in an inner product space, "
        "|<u, v>|^2 <= <u, u> * <v, v>. Equality holds if and only if u and v are linearly dependent.\n"
        "Proof sketch: If v = 0, both sides equal zero. Otherwise, consider the non-negative scalar "
        "p(t) = <u - t*v, u - t*v> = <u, u> - 2*t*Re(<u, v>) + t^2*<v, v> for real t.\n"
        "Minimizing the quadratic with respect to t yields the discriminant condition |<u, v>|^2 <= <u, u> * <v, v>.\n"
        "Corollary (Triangle Inequality): ||u + v|| <= ||u|| + ||v|| for all vectors u and v.\n"
    ),
    # 4. Technical procedure: Pressure calibration (expanded)
    (
        "Step 1: Open the valve slowly until the pressure gauge stabilizes at 2.4 bar.\n"
        "Step 2: Record the ambient temperature and wait thirty seconds before opening drain B.\n"
        "Step 3: Compare the baseline reading with yesterday's calibration log.\n"
        "Step 4: If the variance exceeds 0.05 bar, isolate the manifold and inspect the O-ring seal for debris.\n"
        "Step 5: Vent the auxiliary line to atmospheric pressure, close the intake lock, and initial the maintenance sheet.\n"
    ),
    # 5. Literary narrative: The observatory (expanded)
    (
        "In a distant valley surrounded by granite ridges, the observatory keeper wound the brass clockwork "
        "every evening before logging cloud cover, barometric drift, and horizon visibility.\n"
        "When the autumn fog settled over the pine canopy, the dome shutter creaked open to reveal a narrow band "
        "of clear zenith above the eastern pass.\n"
        "He penciled the sidereal time into the leather ledger, tapped the mercury barometer twice with his knuckle, "
        "and listened to the faint ticking of the equatorial drive.\n"
    ),
    # 6. Python algorithm: Graph BFS & Shortest Path
    (
        "from collections import deque\n"
        "\n"
        "def shortest_path(graph, start, goal):\n"
        "    if start == goal:\n"
        "        return [start]\n"
        "    queue = deque([[start]])\n"
        "    visited = {start}\n"
        "    while queue:\n"
        "        path = queue.popleft()\n"
        "        node = path[-1]\n"
        "        for neighbor in graph.get(node, []):\n"
        "            if neighbor == goal:\n"
        "                return path + [neighbor]\n"
        "            if neighbor not in visited:\n"
        "                visited.add(neighbor)\n"
        "                queue.append(path + [neighbor])\n"
        "    return None\n"
    ),
    # 7. Python data structure: Simple LRU Cache
    (
        "from collections import OrderedDict\n"
        "\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity: int):\n"
        "        self.capacity = capacity\n"
        "        self.store = OrderedDict()\n"
        "\n"
        "    def get(self, key: str):\n"
        "        if key not in self.store:\n"
        "            return None\n"
        "        self.store.move_to_end(key)\n"
        "        return self.store[key]\n"
        "\n"
        "    def put(self, key: str, value):\n"
        "        if key in self.store:\n"
        "            self.store.move_to_end(key)\n"
        "        self.store[key] = value\n"
        "        if len(self.store) > self.capacity:\n"
        "            self.store.popitem(last=False)\n"
    ),
    # 8. SQL query & schema notes
    (
        "SELECT\n"
        "    d.department_name,\n"
        "    COUNT(e.employee_id) AS headcount,\n"
        "    ROUND(AVG(e.salary), 2) AS avg_salary\n"
        "FROM employees e\n"
        "INNER JOIN departments d ON e.department_id = d.id\n"
        "WHERE e.active = TRUE\n"
        "  AND e.hire_date >= '2022-01-01'\n"
        "GROUP BY d.department_name\n"
        "HAVING COUNT(e.employee_id) >= 5\n"
        "ORDER BY avg_salary DESC;\n"
    ),
    # 9. Formal mathematics: Probability & Bayes' Theorem
    (
        "Theorem 2 (Bayes' Theorem): Let A and B be events with P(B) > 0. Then the conditional probability "
        "of A given B satisfies P(A | B) = P(B | A) * P(A) / P(B).\n"
        "When {A_1, A_2, ..., A_n} forms a partition of the sample space with P(A_i) > 0 for every i, "
        "the Law of Total Probability expands the denominator as P(B) = sum_{i=1}^{n} P(B | A_i) * P(A_i).\n"
        "Example: If a diagnostic test has 98% sensitivity and 95% specificity on a condition with 1% prevalence, "
        "a positive result still implies a posterior probability below 20% because false positives outnumber true positives.\n"
    ),
    # 10. Formal mathematics: Mean Value Theorem & Calculus
    (
        "Theorem 3 (Mean Value Theorem): Suppose f is continuous on the closed interval [a, b] and differentiable "
        "on the open interval (a, b). Then there exists at least one point c in (a, b) such that "
        "f'(c) = (f(b) - f(a)) / (b - a).\n"
        "Geometrically, at least one tangent line to the curve between a and b is parallel to the secant line "
        "connecting (a, f(a)) and (b, f(b)).\n"
        "Consequence: If f'(x) = 0 for all x in (a, b), then f must be constant throughout [a, b].\n"
    ),
    # 11. Technical procedure: Server failover & deployment
    (
        "Step 1: Verify that the standby database replica has zero replication lag using the health dashboard.\n"
        "Step 2: Drain active HTTP connections from node-01 by setting its load balancer weight to zero.\n"
        "Step 3: Promote node-02 to primary and update the internal DNS CNAME record with a 30-second TTL.\n"
        "Step 4: Run the smoke-test suite against the checkout and authentication endpoints.\n"
        "Step 5: Archive the pre-cutover metrics snapshot and notify the on-call channel that failover is complete.\n"
    ),
    # 12. Technical procedure: Laboratory microscope alignment
    (
        "Step 1: Place the calibration slide on the mechanical stage and secure both spring clips.\n"
        "Step 2: Rotate the 10x objective into position and bring the grid lines into rough focus with the coarse knob.\n"
        "Step 3: Close the field diaphragm partially, then adjust the condenser height until the polygon edges are sharp.\n"
        "Step 4: Center the condenser using the two thumbscrews and open the diaphragm just beyond the field of view.\n"
        "Step 5: Switch to the 40x objective and refine contrast using the aperture iris rather than the lamp dimmer.\n"
    ),
    # 13. Scientific exposition: Plate tectonics & subduction
    (
        "Oceanic lithosphere is denser than continental crust because it consists primarily of basalt and gabbro "
        "that cool and thicken as they move away from mid-ocean ridges.\n"
        "When an oceanic plate converges with a lighter continental plate, the denser slab bends downward into "
        "the asthenosphere, forming a deep ocean trench along the boundary.\n"
        "As the subducting plate descends past 100 kilometers, trapped water is driven out of hydrated minerals, "
        "lowering the melting point of the overlying mantle wedge and generating volcanic arcs.\n"
    ),
    # 14. Scientific exposition: Acoustic resonance
    (
        "Acoustic resonance occurs when an external sound wave matches one of the natural vibrational frequencies "
        "of an object or air column.\n"
        "In a cylindrical pipe open at both ends, standing waves form with displacement antinodes near each opening, "
        "producing a harmonic series that includes both even and odd integer multiples of the fundamental frequency.\n"
        "Closing one end forces a displacement node at the barrier, shifting the fundamental pitch down by an octave "
        "and suppressing all even harmonics.\n"
    ),
    # 15. Literary narrative: Coastal lighthouse
    (
        "At low tide the causeway emerged as a glistening spine of wet basalt linking the headland to the lighthouse rock.\n"
        "Gulls wheeled through the salt spray while the ferryman tied the supply sacks tightly inside tarred canvas "
        "so the kerosene tins would not rattle against the flour barrels.\n"
        "Inside the tower, the Fresnel lens caught the last amber slant of afternoon sun and scattered narrow prisms "
        "across the whitewashed stairwell.\n"
    ),
    # 16. Literary narrative: Archival library
    (
        "The municipal archive occupied the basement of an old grain exchange where the stone walls kept the air "
        "cool even in July.\n"
        "Row after row of linen-bound tax rolls, hand-drawn canal surveys, and folded telegrams waited inside "
        "acid-free grey boxes labeled in faded fountain ink.\n"
        "Every time a tram rumbled past on the cobbles above, a fine veil of plaster dust drifted down onto the "
        "reading tables and settled beside the magnifying glasses.\n"
    ),
    # 17. Structured system logs
    (
        "2026-11-14T08:12:03Z INFO  scheduler.worker_4 started job_id=98421 batch_size=256\n"
        "2026-11-14T08:12:04Z WARN  storage.s3_client retry=1 latency_ms=842 bucket=raw-telemetry\n"
        "2026-11-14T08:12:05Z INFO  storage.s3_client recovered latency_ms=114 bytes_read=4194304\n"
        "2026-11-14T08:12:09Z ERROR parser.json_stream malformed_record line=1408 reason=unexpected_eof\n"
        "2026-11-14T08:12:09Z INFO  scheduler.worker_4 completed job_id=98421 processed=255 skipped=1\n"
    ),
    # 18. Dialogue & troubleshooting transcript
    (
        "Engineer: Did the temperature spike happen before or after the firmware patch rolled out?\n"
        "Operator: About twelve minutes after. Sensor bank B climbed from 38C to 47C while bank A stayed flat.\n"
        "Engineer: That rules out the cooling loop. Check whether the fan duty cycle got clamped in the new config.\n"
        "Operator: Good catch—the YAML file has max_rpm set to 1200 instead of 3200 on rack four.\n"
        "Engineer: Roll back rack four first, confirm the drop, and then we will patch the template.\n"
    ),
    # 19. Business / project meeting notes
    (
        "Meeting: Q4 Supply Chain Sync | Date: 2026-11-18 | Attendees: Priya, Marcus, Elena, Tom\n"
        "1. Lead times for aluminum enclosures dropped from 6 weeks to 4 weeks after onboarding the secondary vendor.\n"
        "2. Packaging unit costs rose 4.2% due to corrugated board shortages; Elena will request a bulk-tier quote by Friday.\n"
        "3. Warehouse B reached 89% pallet utilization; Marcus will clear obsolete SKU-402 stock before December 1.\n"
        "Action Item: Tom to circulate the revised safety-stock model before next Tuesday's budget review.\n"
    ),
    # 20. Historical exposition: The mechanical printing press
    (
        "Before movable metal type became widespread in fifteenth-century Europe, reproducing a single scholarly book "
        "required months of manual copying by scribes working in scriptoria.\n"
        "By combining oil-based inks, durable lead-tin-antimony alloys, and a modified wooden screw press, workshops "
        "could print hundreds of uniform sheets in a single day.\n"
        "The sudden drop in book prices accelerated the standardization of spelling, maps, and scientific diagrams "
        "across universities and trade cities.\n"
    ),
]


def _make_prompt(base_ids: list[int], length: int, tail_override: list[int] | None = None) -> list[int]:
    """Repeat/truncate `base_ids` to exact `length`, optionally replacing the tail."""
    assert 1 <= length <= 768
    repeated = (base_ids * ((length + len(base_ids) - 1) // len(base_ids)))[:length]
    if tail_override and length > len(tail_override):
        repeated = repeated[: length - len(tail_override)] + tail_override
    return repeated


def generate_stress_inputs(tokenizer, seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    encoded = [tokenizer.encode(txt, add_special_tokens=False) for txt in TEXT_CORPUS]
    # Rotate topic assignments by seed so each set exercises different prompt
    # content while retaining the same boundary and prefix-sharing patterns.
    rng.shuffle(encoded)
    eos_id = int(tokenizer.eos_token_id)

    # Shared prefix base used to test PrefixCache reuse + near-match divergence.
    shared_base = encoded[rng.randrange(len(encoded))] * 12

    # Near-EOS style prompt to verify generation does NOT stop at EOS.
    eos_prompt = tokenizer.encode("End of document.\n", add_special_tokens=False) + [eos_id]

    # High-entropy random valid token prompt to force diverse logit distributions.
    vocab_limit = min(50000, int(tokenizer.vocab_size))
    random_prompt = [rng.randint(10, vocab_limit - 1) for _ in range(768)]

    # ------------------------------------------------------------------
    # BURST STRESS TRACE (16 requests, >8 queued, mixed lengths & budgets)
    # ------------------------------------------------------------------
    burst_specs = [
        # (id, arrival_ms, prompt_ids, output_tokens)
        ("m_b0_len1", 0, encoded[4][:1], 1),                                      # min len=1, budget=1 (finishes in prefill)
        ("m_b1_256_prefix_src", 0, _make_prompt(shared_base, 256), 24),           # populates 256-tok prefix blocks
        ("m_b2_512_shared", 0, _make_prompt(shared_base, 512), 20),               # shares 256-tok prefix + extends to 512
        ("m_b3_near_match", 0, _make_prompt(shared_base, 257, [99, 101, 103]), 18),  # near match diverging at tail + non-aligned 257
        ("m_b4_eos_probe", 5, eos_prompt[:33], 16),                               # non-aligned 33 + contains EOS token
        ("m_b5_code_129", 12, _make_prompt(encoded[1], 129), 32),                 # 128+1 boundary
        ("m_b6_math_63", 25, _make_prompt(encoded[2], 63), 40),                   # 64-1 boundary
        ("m_b7_max768", 40, _make_prompt(encoded[3], 768), 16),                   # max prompt length 768
        ("m_b8_exact_repeat", 60, _make_prompt(shared_base, 256), 24),            # exact repeat of m_b1
        ("m_b9_random_255", 75, random_prompt[:255], 12),                         # 256-1 random valid IDs (low spec hit)
        ("m_b10_31", 90, _make_prompt(encoded[0], 31), 64),                       # 32-1 boundary, max budget 64
        ("m_b11_65", 110, _make_prompt(encoded[1], 65), 14),                      # 64+1 boundary
        ("m_b12_127", 140, _make_prompt(encoded[2], 127), 22),                    # 128-1 boundary
        ("m_b13_513", 180, _make_prompt(shared_base, 513, [42, 43]), 10),         # 512+1 near-match
        ("m_b14_short_repeat", 220, _make_prompt(shared_base, 128), 28),          # prefix of m_b1
        ("m_b15_tail_budget1", 300, _make_prompt(encoded[4], 199), 1),            # irregular offset + budget 1
    ]

    burst = [
        {
            "request_id": rid,
            "arrival_ms": arrival_ms,
            "prompt_ids": pids,
            "output_tokens": out_toks,
            "steady": False,
        }
        for rid, arrival_ms, pids, out_toks in burst_specs
    ]

    # ------------------------------------------------------------------
    # PRESSURE STRESS TRACE (4 mixed-length steady + 10 delayed prompts)
    # ------------------------------------------------------------------
    pressure_specs = [
        # 4 steady streams with mixed non-aligned lengths & mixed steady budgets (12-64)
        ("m_s0", 0, _make_prompt(encoded[0], 65), 48, True),
        ("m_s1", 0, _make_prompt(encoded[1], 127), 36, True),
        ("m_s2", 0, _make_prompt(shared_base, 193), 64, True),
        ("m_s3", 0, _make_prompt(encoded[2], 257), 28, True),
        # 10 delayed requests (>8 total active+queued) testing shared prefixes, boundaries, and random tokens
        ("m_p0_max768", 0, _make_prompt(shared_base, 768), 16, False),
        ("m_p1_code768", 0, _make_prompt(encoded[1], 768), 12, False),
        ("m_p2_near_match", 15, _make_prompt(shared_base, 511, [77, 88, 99]), 20, False),
        ("m_p3_budget1", 40, _make_prompt(encoded[3], 33), 1, False),
        ("m_p4_eos", 75, _make_prompt(eos_prompt, 129), 18, False),
        ("m_p5_random", 100, random_prompt[:299], 10, False),
        ("m_p6_exact_repeat", 160, _make_prompt(shared_base, 768), 16, False),
        ("m_p7_tiny", 220, encoded[4][:7], 24, False),
        ("m_p8_513", 300, _make_prompt(encoded[2], 513), 8, False),
        ("m_p9_640", 450, _make_prompt(encoded[0], 640), 14, False),
    ]

    pressure = [
        {
            "request_id": rid,
            "arrival_ms": arrival_ms,
            "prompt_ids": pids,
            "output_tokens": out_toks,
            "steady": is_steady,
        }
        for rid, arrival_ms, pids, out_toks, is_steady in pressure_specs
    ]

    result = {"burst": burst, "pressure": pressure}
    # `vocab_size` excludes added tokens (including Qwen's EOS ID); `len`
    # covers the full tokenizer ID range that prompts may legally use.
    validate_stress_inputs(result, vocab_size=len(tokenizer))
    return result


def validate_stress_inputs(inputs: dict[str, list[dict]], vocab_size: int) -> None:
    """Fail early if a generated trace falls outside the official request envelope."""
    expected_workloads = {"burst", "pressure"}
    if set(inputs) != expected_workloads:
        raise ValueError(f"Expected workloads {sorted(expected_workloads)}, got {sorted(inputs)}")

    all_ids: set[str] = set()
    for workload_name, requests in inputs.items():
        minimum = 1 if workload_name == "burst" else 5
        if not minimum <= len(requests) <= 24:
            raise ValueError(f"{workload_name} has {len(requests)} requests; expected {minimum}-24")

        for req in requests:
            request_id = str(req["request_id"])
            if request_id in all_ids:
                raise ValueError(f"Duplicate request_id across workloads: {request_id}")
            all_ids.add(request_id)

            arrival = req["arrival_ms"]
            if isinstance(arrival, bool) or not isinstance(arrival, int) or not 0 <= arrival <= 5000:
                raise ValueError(f"{workload_name}/{request_id} arrival_ms is outside 0-5000")

            prompt_ids = req["prompt_ids"]
            if not 1 <= len(prompt_ids) <= 768:
                raise ValueError(f"{workload_name}/{request_id} prompt length is outside 1-768")
            if any(not isinstance(token_id, int) or not 0 <= token_id < vocab_size for token_id in prompt_ids):
                raise ValueError(f"{workload_name}/{request_id} contains an invalid token ID")

            budget = req["output_tokens"]
            if not 1 <= budget <= 64:
                raise ValueError(f"{workload_name}/{request_id} output_tokens is outside 1-64")

    steady = [req for req in inputs["pressure"] if req.get("steady", False)]
    if len(steady) != 4:
        raise ValueError(f"Pressure must contain exactly four designated steady streams; got {len(steady)}")
    if any(req["arrival_ms"] != 0 or not 12 <= req["output_tokens"] <= 64 for req in steady):
        raise ValueError("All four Pressure steady streams must arrive at 0 with output budgets 12-64")
    delayed = [req for req in inputs["pressure"] if not req.get("steady", False)]
    if not delayed or not any(req["arrival_ms"] == 0 for req in delayed):
        raise ValueError("Pressure must include delayed requests and at least one offset-zero request")


def main() -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("stress-inputs"),
        help="Directory for one JSON input file per seed (default: stress-inputs).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help=f"Random seeds (default: {' '.join(map(str, DEFAULT_SEEDS))}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Deprecated single-seed alias; use --seeds to generate multiple sets.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Deprecated output-file alias; writes one sibling file per seed, e.g. name_seed_42.json.",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    seeds = [args.seed] if args.seed is not None else args.seeds
    for seed in seeds:
        inputs = generate_stress_inputs(tokenizer, seed=seed)
        if args.out is not None:
            out_path = args.out.with_name(f"{args.out.stem}_seed_{seed}{args.out.suffix or '.json'}")
        else:
            out_path = args.out_dir / f"seed_{seed}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
        print(
            f"Generated {out_path} "
            f"(seed={seed}, burst={len(inputs['burst'])} requests, "
            f"pressure={len(inputs['pressure'])} requests)"
        )


if __name__ == "__main__":
    main()
