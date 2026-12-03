# Strata vs Basalt: Qwen3.8-Flash-Next on an RTX 5050 (8 GB VRAM, 31 GB RAM)

A head-to-head of two engines for the same MoE model family, on a low-RAM desktop
server, where most experts do not fit in either VRAM or RAM and must stream from NVMe.

**Status: Strata arm complete; Basalt arm running (last update: 2026-12-03).**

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

| probe | Strata | Basalt |
|---|---|---|
| correctness (7*8) | "56" | pending |
| prefill cold, 967 prompt tok (tok/s, mixed) | 81 | pending |
| prefill cold, 7 573 prompt tok | 564 | pending |
| prefill cold, 15 070 prompt tok | 1 221 | pending |
| decode warm (prompt-cached, tok/s) | 12.4 | pending |
| pure decode 300 tok (tok/s) | 8.5 | pending |
| avg / peak GPU watts | 62 / 69 | pending |
| avg CPU package watts | n/a (no RAPL interfaces on this Xeon) | pending |
| swap peak (MiB / 8 191) | 6 372 (5 977 already in swap before bench; bench delta ~400) | pending |
| NVMe read avg / peak (MiB/s) | 219 / 974 | pending |
| VRAM peak (MiB / 8 151) | 7 244 | pending |
| RAM used peak (MiB / 31 975) | 4 710 (page cache holds the streamed experts) | pending |
| peak temps: GPU / CPU package / NVMe | 48 C / 50 C / 49.9 C | pending |

Note: the bench fixture paragraphs are smaller than nominal, so the cold-prefill
probes actually carry 967 / 7 573 / 15 070 prompt tokens; `/health` on both arms
confirms `max_context: 65536` is loaded. Rates above are client wall-clock.

## Raw data

- `results/<arm>/bench-<arm>.txt` — client-side numbers (single instrument: client wall-clock; never mixed with engine-side counters)
- `results/<arm>/telemetry-<arm>.jsonl` — one JSON line per second, all counters above
- `results/<arm>/engine-<arm>.log` — engine's own startup/`done` lines

Known caveat: this is a fresh engine pair on a 64 GB-class PCIe4 board; published
vendor numbers usually describe 24 GB cards with 64 GB RAM. Treat comparisons here
as internal to this machine.
