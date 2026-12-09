# Strata vs Basalt: Qwen3.8-Flash-Next on an RTX 5050 (8 GB VRAM, 31 GB RAM)

A head-to-head of two engines for the same MoE model family, on a low-RAM desktop
server, where most experts do not fit in either VRAM or RAM and must stream from NVMe.

**Status: six arms complete — IQ3_S trio (Strata / Basalt / Strata tuned) and IQ2_XS trio (Strata / Basalt / Strata + tail-skip). Full comparison published (last update: 2026-12-03).**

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

### IQ2_XS round — same box, one quant smaller

The 31 GiB ceiling pointed at the quant: IQ2_XS is 68.0 GiB (Strata GGUF,
same GSQ-RCO build) / 74.4 GiB (Basalt `UD-IQ2_XS.basalt`) instead of ~82-84,
so a far larger share of experts stays resident. Both engines at the same
fixture, KV int8, ctx 65 536; Strata arms keep the tuned residency config and
`STRATA_ROUTE_PRIOR=1.5`; the third arm adds `STRATA_ROUTE_TAIL_SKIP=7`.

| probe | Strata IQ2_XS | Basalt IQ2_XS | Strata IQ2_XS + tail-skip |
|---|---|---|---|
| correctness (7*8) | "56" | "56" | "56" |
| prefill cold, 967 prompt tok (tok/s, mixed) | 101 | 37 | 110 |
| prefill cold, 7 573 prompt tok | 336 | 207 | 361 |
| prefill cold, 15 070 prompt tok | 562 | 228 | 556 |
| decode warm (prompt-cached, tok/s) | 35.2 / 40.8 / 42.8 | 22.1 / 23.4 / 20.8 | 43.1 / 46.4 / 41.5 |
| pure decode 300 tok (tok/s, client wall) | 26.6 | 15.6 | 31.4 |
| expert-cache hit ratio (engine log) | 86.4 % | 12-30 % (SSD tier dominant) | 91-93 % |
| avg / peak GPU watts | 76 / 110 | 65 / 73 | 79 / 108 |
| NVMe read avg / peak (MiB/s) | 623 / 1 476 | 302 / 1 532 | 763 / 1 562 |
| VRAM peak (MiB / 8 151) | 7 544 | 7 108 | 7 542 |
| RAM used peak (MiB / 31 975) | 20 823 | 24 262 | 20 777 |
| swap peak (MiB / 8 191) | 2 998 | 2 197 | 2 976 |
| peak temps GPU / CPU pkg / NVMe | 54.3 C / 40 C / 45.9 C | 49.1 C / 50 C / 45.9 C | 56.3 C / 40 C / 47.9 C |

Engine-side counters (for reference, not comparable to client wall rates):
the tail-skip arm's own `done` lines report 41.9-44.3 tok/s on its 300-token
decode probe, up from 33.9 in the plain IQ2_XS arm and 12.9 on IQ3_S.

### Context depth on the fastest arm (Strata IQ2_XS + tail-skip)

Same box, `--max-context 131072` and `262144` profiles; client wall rates.

| probe | ctx 128k | ctx 256k |
|---|---|---|
| standard 6-probe suite at 128k | prefill 102/567/782, warm 44.4/45.7/41.7, decode 30.3 | — |
| CTX~100k cold prefill | 94.8k tok in 110.3 s (860 tok/s mixed), warm re-read 37.7 tok/s | 94.8k tok in 146.5 s (647 tok/s mixed), warm re-read 29.9 tok/s |
| CTX~200k cold prefill | — | 194.4k tok in 178.6 s (1 088 tok/s mixed), warm re-read 39.7 tok/s |
| needle recall | found at ~92k (1.6 s on prompt-cache hit, see needle file) | **found at 224.7k depth** (84.2 s cold) |
| GPU watts avg/peak at depth | 94 / 121 W | 97 / 114 W |
| VRAM peak / RAM peak / swap peak | 7 644 / 23 450 / 3 462 MiB | 7 668 / 23 102 / 2 977 MiB |
| CTX~40k cold prefill | 36.5k tok in 48.8 s (748 tok/s mixed), warm re-read 35.2 tok/s | — |

Engine note printed at 256k start: "short of GPU memory: more is read from
RAM and the SSD, expect it to be slower (KV window 8192 tokens in VRAM, the
rest read from RAM)" — i.e. the model fits, only the KV cache spills to RAM,
and decode at full depth still runs 30-40 tok/s.

Notes: the 60-token warm probes at depth also spent most of their budget on
reasoning tokens; engine-side `done` rates on the same requests read 44-49
tok/s. One needle pass at 94.8k initially hit the thinking budget and
returned an empty answer field at `max_tokens=40` — re-run at 600 tokens
recalled the number; disclosed in the needle file.

## Verdict

- **The quant lever beats both engines** — moving Strata from IQ3_S to IQ2_XS
  on the same tuned config raised pure decode 12.9 -> 26.6 tok/s, and adding
  `STRATA_ROUTE_TAIL_SKIP=7` raised it to 31.4 (engine-side counters: 42-44).
  IQ2_XS fits 91-93 % of routed experts in the 31 GiB of RAM where IQ3_S
  managed 58-66 %. Basalt's IQ2_XS pack (74.4 GiB) did *not* improve it
  (15.6 tok/s, hit 12-30 %, SSD-tier dominated) — its residency strategy does
  not fit this RAM envelope.
- **Net ranking on this box (decode):** Strata IQ2_XS + tail-skip (31.4) >
  Strata IQ2_XS (26.6) > Basalt IQ2_XS (15.6) > Strata IQ3_S tuned (12.9) ≈
  Basalt IQ3_XXS (12.4) > Strata IQ3_S stock (8.5).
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


## Qwen4-35B-A3B UD-IQ4_XS on this RTX 5050 — Strata q4-lite, 128K (added 2026-12-09)

New model on the same P1001 rig, now with the **RTX 5050 8 GB** back in the slot, compared with the published
Qwen4 arms of the GPU sweep ([gpu-sweep-strata-basalt](https://github.com/ViktorIXAI/gpu-sweep-strata-basalt),
`experiments/qwen4-35b-a3b`: RTX 5060 Ti 8 GB and RTX 3050 8 GB, same box, same file, same harness).
Raw data: `results/qwen4-iq4xs-q4lite-128k/`.

The old local image was used on purpose. No new Strata release and no new model file were downloaded.
There is no Qwen4 5-bit file on this machine; the quant already present, and the one used in the published
Qwen4 arms, is **UD-IQ4_XS**.

RAM on this run is **62 GiB (2x32 GB, dual channel)**. The earlier Qwen3.8 arms in this repository were
measured when the same box had 31 GiB. The published Qwen4 arms on the RTX 5060 Ti and the RTX 3050 were
also on the 64 GB dual-channel configuration.

### Setup

| | |
|---|---|
| Host | P1001 (`192.168.11.89`): ASUS Z10PA-U8, Xeon E5-2660 v3 (10C/20T), 62 GiB RAM (2x32 GB DDR4, 2133 MT/s), Samsung 990 PRO 1 TB, Ubuntu 24.04.4, kernel 6.8.0-151 |
| GPU | NVIDIA GeForce RTX 5050, 8151 MiB, driver 620.73.04, power limit 130 W, **PCIe 3.0 x8** |
| Strata | local image `strata-local:0.2.28-q4` (built 2026-12-05, no pull). Terminal: `strata 0.2.28 (build 0.1.75.0)`. Running shape engine: `/opt/strata/components/shapes/q4_lite/engine/0.1.74-linux-x86_64-cuda-cuda13/strata`, engine **0.1.74**, CUDA 13.0 |
| Not used | the native Strata 0.2.29 / q4-lite 0.1.77 install that was started earlier the same morning and then stopped |
| Model | Qwen4-35B-A3B **UD-IQ4_XS** (Unsloth GGUF): shard 1 20,516,282,464 B, shard 2 11,520,258,240 B (32.0 GB); served as prepared pack `qwen4-iq4-174` + native trunk `q4-iq4-trunk.gguf` (19,922,402,432 B) + PLE from shard 2 |
| Run config | `--max-context 131072 --kv q4_0 --spec 4 --spec-min-p 0.5` (MTP), `--expert-cache auto --prefill auto --prompt-cache-spread --kv-grow --pool-workers 12 --memory-limit-mib 40960 --expert-profile /data/q4-profile.bin`; engine added `--conversation-cache-mib 14592` |
| Served as | `qwen4-35b-a3b-ud-iq4-xs-q4lite`, `/health` max_context 131072, loaded true, no API key, host port 8086, `--offline` |
| GPU expert cache | 2220 experts, 3.52 GiB VRAM; 16.25 GiB experts in RAM |
| Harness | `harness/bench101en.py` short arm, `harness/bench_long.py` depth arm + needle, `harness/telem101.py` 1 Hz. Client wall-clock only in the table |

Server start:

```
docker run -d --name q4bench5050 --gpus all -p 8086:8080 \
  -v /srv/strata-models/models:/models -v /srv/strata-data:/data \
  -v /home/claryel/sweep28/profiles:/prof --entrypoint sleep strata-local:0.2.28-q4 infinity
docker exec -d q4bench5050 bash -c "strata serve --profile /prof/base-128k.json --host 0.0.0.0 --port 8080 --offline"
```

### What is formal

1. **Short arm, formal.** After the first pass, the server process was restarted so the prompt cache was empty.
   One short arm then ran alone, 07:27:08-07:27:47 UTC (31 s). File: `bench-strata-q4lite-rtx5050.txt`,
   copies and logs in `short-clean-rerun/`. The engine log of that rerun shows real prompt reading at 32k
   (7,539 of 7,543) and at 64k (7,518 then 15,036 of 15,040).
2. **Depth arm, formal.** From the single run 07:20:14-07:22:07 UTC: 40k, 100k and needle. The engine log
   shows the 40k prompt being read from the start (7,293 of 36,466 through 36,462). File:
   `bench-strata-q4lite-rtx5050-long.txt`.
3. **Not formal.** The short file from that first pass is kept in `short-first-pass-cache-hit/`. Its 4k and
   32k cold mixed rows (539 and 3296 tok/s) are prompt-cache hits left by an aborted duplicate client and
   are not used below.

The 100k probe reuses the ~30k prefix cached by the 40k probe (engine log: "reading the prompt: 29,976 of 94,753"),
the same way as in the published arms.

### Results (client wall-clock, single instrument)

| probe | **RTX 5050** (this run) | RTX 5060 Ti 8 GB | RTX 3050 8 GB |
|---|---|---|---|
| correctness probe (7*8) | "56", **1.0 s** | "56", 0.8 s | "56", 1.0 s |
| pure DECODE 300 tok | **56.3 tok/s** | 64.1 | 48.8 |
| warm decode 4k / 32k / 64k | **62.8 / 50.1 / 50.6** | 73.5 / 56.1 / 55.3 | 56.0 / 47.9 / 45.5 |
| mixed cold 4k / 32k / 64k (tok/s) | **329 / 1101 / 1383** | 395 / 1488 / 1954 | 292 / 843 / 932 |
| 40k cold (36,466 tok) | **21.6 s (1688 tok/s)** | 13.9 s (2618) | 33.5 s (1090) |
| warm decode @ ~40k | 48.6 | 56.0 | 47.5 |
| 100k cold (94,753 tok) | **45.0 s (2106 tok/s)** | 28.5 s (3329) | 69.4 s (1366) |
| warm decode @ ~95k | **58.9** (57 tok, stop) | 69.5 | 48.2 |
| needle @ ~94.8k | **found "4471", 11.4 s** | found, 7.5 s | found, 17.1 s |

Short-arm rows are the clean rerun. Depth rows are the 07:20 UTC run.
The first short pass, not used for the cold 4k/32k rows, measured decode 56.5 tok/s and warm 64.2 / 48.5 / 49.4,
and cold 64k 1367 tok/s. Decode repeated within 0.2 tok/s.

RTX 5050 relative to the other cards, formal numbers: pure decode 0.88x the 5060 Ti and 1.15x the 3050;
100k context processing 0.63x the 5060 Ti and 1.54x the 3050; needle 1.5x slower than the 5060 Ti and 1.5x faster than the 3050.

llama.cpp was **not** re-run on this RTX 5050. Published llama.cpp on the same IQ4_XS file, on the other cards:
5060 Ti DECODE 32.0, 40k 343 tok/s, 100k 573 tok/s; 3050 DECODE 25.0.

Previous Qwen3.8-Flash-Next record already in this repository, RTX 5050, Strata IQ2_XS + tail-skip:
pure decode **31.4 tok/s**, warm 4k/32k/64k 43.1 / 46.4 / 41.5, 100k cold 860 tok/s.
That earlier arm was on 31 GiB RAM, and it is a different model and quantization, so it is not a like-for-like comparison.
On those published client numbers, Qwen4 decode here is 56.3 / 31.4 = 1.79x, and 100k processing is 2106 / 860 = 2.45x.

Engine-side `done` lines, not mixed into the table:

- clean short rerun: 300-token decode 60.6 tok/s, expert cache hit 81.0 %
- depth run: 300-token decode 61.1 tok/s, hit 81.6 %; warm @95k 66.4 tok/s, hit 85.1 %;
  40k cold prompt hit 47.3 % (+3.8 % routed experts over PCIe); 100k cold 78.7 %

### Telemetry, depth run (106 samples, 1 Hz, 07:20-07:22 UTC)

| | avg | peak |
|---|---|---|
| GPU power (W, limit 130) | 111.1 | 126.4 |
| GPU util (%) | 91.4 | 100 |
| VRAM (MiB / 8151) | 7211 | 7220 |
| SM clock (MHz) | 2913 | 2962 |
| GPU temp (C) | 63.0 | 73.3 |
| CPU all-core (%) | 14.7 | 65.6 |
| RAM used (MiB / 64183) | 24521 | 25201 |
| swap used (MiB) | 1 | 1 |
| NVMe read (MiB/s) | 0.3 | 30 |
| CPU package / NVMe temp (C) | 32.9 / 34.2 | 36 / 37.9 |

### Telemetry, clean short rerun (36 samples, 1 Hz, 07:27:09-07:27:46 UTC)

| | avg | peak |
|---|---|---|
| GPU power (W, limit 130) | 89.7 | 122.5 |
| GPU util (%) | 77.0 | 100 |
| VRAM (MiB / 8151) | 7196 | 7200 |
| SM clock (MHz) | 2879 | 2970 |
| GPU temp (C) | 46.7 | 56.7 |
| CPU all-core (%) | 30.0 | 66.2 |
| RAM used (MiB / 64183) | 24175 | 24492 |
| swap used (MiB) | 1 | 1 |
| NVMe read (MiB/s) | 8.4 | 136.3 |
| CPU package / NVMe temp (C) | 31.6 / 31.6 | 36 / 32.9 |

`strata-host` RSS during the short rerun averaged 22,450 MiB, peak 22,761 MiB.

### Timing

Depth run: server ready, then short arm 25 s and depth arm + needle 80 s, 07:20:14-07:22:07 UTC.
Clean short rerun: restart began 07:26:22 UTC, server ready by 07:26:57 UTC, short arm 07:27:08-07:27:47 UTC (31 s).
Experts loaded 16.25 GiB at 1.55 GiB/s on the restart.

### Verdict

On Qwen4 IQ4_XS, Strata 0.2.28 q4-lite 0.1.74, 128K, the RTX 5050 sits between the two published 8 GB cards:
about 12 % slower decode and about 37 % slower 100k context processing than the RTX 5060 Ti,
about 15 % faster decode and about 54 % faster 100k processing than the RTX 3050.
Needle at ~94.8k was found. 128K context fits on 8 GB. The experts are held in RAM.
