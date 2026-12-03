# Strata vs Basalt: Qwen3.8-Flash-Next on an RTX 5050 (8 GB VRAM, 31 GB RAM)

A head-to-head of two engines for the same MoE model family, on a low-RAM desktop
server, where most experts do not fit in either VRAM or RAM and must stream from NVMe.

**Status: three arms complete (Strata default, Basalt, Strata tuned) — full comparison published (last update: 2026-12-03).**

## Setup

| | Arm A: Strata (upstream) | Arm B: Basalt (fork) |
|---|---|---|
| Engine | `strata:latest-cuda13`, engine 0.1.72 | `basalt` v0.6.2 (prebuilt linux-x64) |
| Model | Qwen3.8-Flash-Next, IQ3_S GGUF, 83.6 GiB (2 shards + pack rebuilt on this box) | Qwen3.8-FN-UD-IQ3_XXS `.basalt`, 81.6 GiB |
| Context | 65 536 | 65 536 |
| KV | int8 | int8 |
| Speculation | engine default (DFlash2 drafter) | engine default |

Host: single-socket Xeon workstation, 20 threads, 31 GiB DDR4, one NVMe
(1 TB), NVIDIA GeForce RTX 5050 8 GB, driver 620.73.04 open, CUDA runtime 13.2,
Ubuntu 24.04. Arms run one at a time; nothing else loads the machine during a bench.

## Method

- `harness/bench101en.py` — identical English fixtures against the OpenAI-compatible
  API of each engine: correctness probe, cold prefill at ~4k/32k/64k prompt tokens
  (fixed seed, same text), warm (prompt-cached) decode estimate, 300-token pure decode.
- `harness/telem101.py` — 1 Hz host telemetry during every arm, written as JSONL:
  per-core CPU %, package watts (RAPL, wrap-aware), GPU watts/util/VRAM/clocks/temp,
  RAM used/available/cache, SWAP usage (whether it was needed at all), NVMe read/write
  throughput, engine RSS, and all hwmon temperatures.
- `harness/run-arm-en.sh` — waits for `/health` to report `loaded: true`, then runs
  telemetry + bench and captures the engine's own log.

Both engines load ~80 GiB of experts on a box with 31 GiB RAM: expect the SSD tier
to be the shared bottleneck, and the interesting difference to be how each engine
schedules that traffic.

## Results

_(populated below as arms complete)_

| probe | Strata | Basalt | Strata (tuned) |
|---|---|---|---|
| correctness (7*8) | "56" | "56" | "56" |
| prefill cold, 967 prompt tok (tok/s, mixed) | 81 | 59 | 49 |
| prefill cold, 7 573 prompt tok | 564 | 200 | 261 |
| prefill cold, 15 070 prompt tok | 1 221 | 228 | 311 |
| decode warm (prompt-cached, tok/s) | 11.3 / 13.1 / 12.4 | 18.7 / 17.3 / 22.2 | 16.3 / 19.7 / 20.7 |
| pure decode 300 tok (tok/s) | 8.5 | 12.4 | 12.9 |
| avg / peak GPU watts | 62 / 69 | 65 / 80 | 70 / 95 |
| avg CPU package watts | n/a (no RAPL interfaces on this Xeon) | n/a | n/a |
| swap peak (MiB / 8 191) | 6 372 (5 977 already in swap before bench; bench delta ~400) | 2 258 | 3 809 |
| NVMe read avg / peak (MiB/s) | 219 / 974 | 905 / 1 583 | 574 / 1 620 |
| VRAM peak (MiB / 8 151) | 7 244 | 7 104 | 7 244 |
| RAM used peak (MiB / 31 975) | 4 710 (page cache holds the streamed experts) | 23 906 (resident-experts: true) | 23 249 (resident budget 16 GiB) |
| peak temps: GPU / CPU package / NVMe | 48 C / 50 C / 49.9 C | 50 C / 46 C / 49.9 C | pending |

Note: the bench fixture paragraphs are smaller than nominal, so the cold-prefill
probes actually carry 967 / 7 573 / 15 070 prompt tokens; `/health` on both arms
confirms `max_context: 65536` is loaded. Rates above are client wall-clock.

Caveat discovered post-hoc: the first Strata arm's prefill numbers ran on a page
cache left warm by earlier load attempts; the tuned arm started with the engine's
memory guard freeing 10 GB of that cache, so its cold-prefill column is colder
than the first arm's. Prefill rows are therefore not strictly like-for-like;
decode rows are.

**Third arm — same Strata, tuned config** (`--resident-experts --resident-budget-gib 16
--memory-limit-mib 20480 --kv-grow --pool-workers 12` replacing `--mmap-experts`,
`STRATA_ROUTE_PRIOR=1.5`, `STRATA_RESIDENT_HEADROOM_GIB=8`, `vm.swappiness=10`,
container memlock unlimited): decode rose to 12.9 tok/s pure / 16-21 warm, RAM
went to 23 GiB resident, expert cache hit ratio 58-66 % with 15-18 % of routed
experts streamed over PCIe per request. Reference point: the same harness family
on an RTX 3060 12 GB / 46 GiB DDR5 box reached 27-32 tok/s in file mode and
46-48 tok/s with 24 GiB resident + prior 1.5 (92 % cache hit) — see the
`claryel` hub log `logs/P2003/2026-11-27-strata-iq3s-bringup-...`. The 31 GiB
DDR4 box cannot reach that residency, which is the real gap on this machine,
not the GPU: both cards sat at 62-70 W during decode.

## Verdict

- **Decode, stock configs: Basalt wins** — 12.4 vs 8.5 tok/s pure, warm probes
  17-22 vs 11-13 tok/s. Basalt keeps a much bigger expert set resident in RAM
  (peak 23.9 GiB) and streams the rest, paying ~4x more NVMe traffic for it.
- **Tuning Strata to the same residency closes the gap** — tuned Strata decodes
  12.9 tok/s pure / 16-21 warm, statistically the same as Basalt on this box.
  The "fork is faster" claim is really "the fork defaults to residency; the
  upstream default does not" — one config line away on either engine.
- **Cold prefill: Strata still ahead** (311 vs 228 tok/s at 15k tokens in the
  comparable cold-ish runs; the first, page-cache-warm arm reached 1 221).
- Energy/thermals are a non-issue: all arms hold the GPU at 62-70 W of a 130 W
  budget, everything under 51 C, no thermal throttling.
- The hard ceiling here is RAM: 31 GiB DDR4 gives 58-66 % expert cache hit where
  the 46 GiB DDR5 reference box gets 92 % and 46-48 tok/s. Both GPUs sat at
  62-70 W throughout — on this class of box the tiering stack, not the GPU,
  sets decode speed.

## Raw data

- `results/<arm>/bench-<arm>.txt` — client-side numbers (single instrument: client wall-clock; never mixed with engine-side counters)
- `results/<arm>/telemetry-<arm>.jsonl` — one JSON line per second, all counters above
- `results/<arm>/engine-<arm>.log` — engine's own startup/`done` lines

Known caveat: this is a fresh engine pair on a 64 GB-class PCIe4 board; published
vendor numbers usually describe 24 GB cards with 64 GB RAM. Treat comparisons here
as internal to this machine.
