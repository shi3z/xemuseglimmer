# 1020-turn soaks at 96K and 128K (Round 10, Phase 6)
`agent_bench.py ... 96k|128k soakNN 170 ARMTYPE=DFLASH SESS=104000|134000 CHUNK=512 KV_WIN_SLOTS=auto`, `MUSE_LIST_RETRY=2`, official sampling (T=1.0, top-p 0.95, top-k 64), probabilistic DFlash, prefix cache on, one resident runner per run, 170 episodes x 6 turns, B60 `sycl:1`.
**This is scripted replay** (fixed assistant replies and tool outputs; the model only generates the next JSON tool call each turn), not a model-driven closed loop. Every turn hits the prefix cache of the previous turn.

| | 96K | 128K |
|---|---|---|
| prompt tokens | 95,296-97,651 | 128,043-130,398 |
| turns completed | 1020/1020 | 1020/1020 |
| engine errors / zero-output turns / retries / "not ok" | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| turn latency p50 / p95 / p99 / max | 4.51 / 7.63 / 8.51 / 9.31 s | 5.07 / 9.16 / 9.89 / 11.24 s |
| median per 170-turn block | 4.50 4.61 4.52 4.49 4.50 4.49 | 5.08 5.08 5.16 5.09 5.06 4.97 |
| peak VRAM (constant) | 22,889 MiB | 23,540 MiB |
| finish reasons (length / eos) | 1009 / 11 | 1002 / 18 |

No latency drift and no VRAM growth over 1020 turns at either size. Not covered: model-driven tool calls, fault injection during a soak, contexts above 128K. Raw per-turn data: `soak96.jsonl`, `soak128.jsonl` (text truncated to 120 chars).
