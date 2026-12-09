# Qwen4-35B-A3B UD-IQ4_XS on RTX 5050 8 GB — Strata q4-lite, 128K (2026-12-09)

Formal results for the RTX 5050 currently installed in P1001.

- Short arm, formal, after a server restart that cleared the prompt cache:
  `bench-strata-q4lite-rtx5050.txt` and `short-clean-rerun/`.
- Depth arm and needle, formal, from the single run at 07:20:14-07:22:07 UTC:
  `bench-strata-q4lite-rtx5050-long.txt`.
- First short pass, kept but not used for the cold 4k and 32k rows:
  `short-first-pass-cache-hit/`. An aborted duplicate client had already sent those
  same fixed-seed prompts, so 539 tok/s at 4k and 3296 tok/s at 32k are cache hits.

Engine, model and harness are the ones already on the machine:

- image `strata-local:0.2.28-q4`
- terminal `strata 0.2.28 (build 0.1.75.0)`
- engine `strata-q4-lite` 0.1.74, `linux-x86_64-cuda-cuda13`
- model Qwen4-35B-A3B UD-IQ4_XS, served as `qwen4-35b-a3b-ud-iq4-xs-q4lite`
- context 131072, KV `q4_0`, MTP `--spec 4 --spec-min-p 0.5`
- harness `bench101en.py`, `bench_long.py`, `telem101.py`

No new Strata and no new model were downloaded. There is no Q5 file of this model on the machine.

Server start (offline):

```
docker run -d --name q4bench5050 --gpus all -p 8086:8080 \
  -v /srv/strata-models/models:/models -v /srv/strata-data:/data \
  -v /home/claryel/sweep28/profiles:/prof --entrypoint sleep strata-local:0.2.28-q4 infinity
docker exec -d q4bench5050 bash -c "strata serve --profile /prof/base-128k.json --host 0.0.0.0 --port 8080 --offline"
```

Other files in this folder: `engine-strata-q4lite-rtx5050.log` (depth run and the earlier short pass on the same server),
`telemetry-strata-q4lite-rtx5050.jsonl` (depth run, 106 samples), `profile-base-128k.json`,
`health-strata-q4lite-rtx5050.json`, `models-strata-q4lite-rtx5050.json`, `nvidia-smi.txt`, `marker`, `timings.txt`.

The comparison table and telemetry summary are in the repository README, section
"Qwen4-35B-A3B UD-IQ4_XS on this RTX 5050".
