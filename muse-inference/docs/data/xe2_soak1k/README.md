# 1020-turn soak at 60K (Phase 9)
`packaging/xpu/bench/agent_bench.py ... 60k soak1k 170 ARMTYPE=DFLASH SESS=66000 CHUNK=512 KV_WIN_SLOTS=auto`, `MUSE_LIST_RETRY=2`, official sampling, one resident runner, 170 episodes x 6 turns on the 60K reference, 4537 s wall. Scripted replay (not model-driven tool calls; the closed loop is in `../xe2_closed_loop`).
* 1020/1020 turns completed: 0 engine errors, 0 zero-output turns, 0 retries, 0 OOM recoveries; finish reasons 995 length / 25 eos. 3 turns flagged "not ok" by the bench's content check (model produced a non-conforming answer; sampling, not engine).
* Turn latency p50 4.08 s, p95 6.89, p99 7.66, max 8.2 s; per-170-turn-block median 3.97-4.21 s (no drift). Peak VRAM constant 21.44 GiB (21952 MiB) over the whole run. Incremental prefill 0.6 s.
* Not run: 96K/128K soak, soak with model-driven tool calls, soak under fault injection. Figure: `docs/img/xe2_bline/long_running_stability_1020_turns`.
