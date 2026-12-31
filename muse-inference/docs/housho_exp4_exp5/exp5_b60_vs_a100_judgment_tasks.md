# Exp 5 (E items): judgment tasks where an A100-effective optimisation does not carry over to Arc Pro B60 (draft, 2026-12-31)
Scope note: the B60 side comes from measurements in this repository (cite the file). The A100 side is general CUDA practice that I have NOT measured here; mark it "expected, not measured" in the answer key.
Each item: question -> expected answer on B60 -> evidence file. Answers must name conditions (model Muse-Glimmer-1.5-30B Q4_K, one B60, 24 GB).

1. A team enables graph capture/replay to cut launch overhead for decode. Expected on A100: gain. On B60 with SYCL graph: decode got ~20% slower (34-37 vs 41-45 tok/s). Evidence: `docs/data/xe2_draft_latency/README.md`, `env_variants_decode_tok_s.txt`. Judgment: do not enable; measure first.
2. A cost-model-based copy selector routes copies to the cheaper engine. Result on B60: -9% E2E. Evidence: `docs/data/xe2_copy_auto/`. Judgment: reject.
3. W4A8 (INT8 activations) to use faster integer paths. B60: negative E2E. Evidence: `docs/data/xe2_w4a8*/`. Judgment: keep weight-only int4.
4. BC5-texture KV compression (4x): hardware texture decode vs INT4 software decode. On Xe2 via Vulkan it was slower in every contiguous case (6.3 ms texelFetch, 1.5 ms gather vs 0.63 ms INT4 sw per 1 GiB-equivalent pass); at equal bits asymmetric INT4 was more accurate. Evidence: branch `experiment-bc5-kv`, `experiments/bc5_kv_cache/results/`. NVIDIA outcome is NOT measured: do not infer.
5. "More GPUs = faster" for a 30B model: a single B60 holds the model; multi-GPU adds cross-card transfer. (Not measured in this repo; mark as hypothesis.) Do not include unless data exists.
6. Draft latency: is the draft kernel-bound by weight reads? Measured floor ~5 ms (2.3 GB at 456 GB/s) vs 10.8-15 ms observed, split GEMM 5.9/attention 2.6/rest 2.3; ~150 launch-bound kernels. Judgment: fusing small kernels is a larger target than a bandwidth tweak. Evidence: `docs/data/xe2_draft_latency/`.
7. Pinned host buffer for readback: already in use for executor outputs (SYCL host malloc); a "new pinned buffer" would give no gain. Evidence: `docs/PROTOCOL_round11.md` section B' (code reading, not a measurement).
8. Using the 8-9 ms unexplained host tail of verify as a target: queue-cleanup hypothesis was rejected; cause not found. Judgment: do not claim a fix. Evidence: `docs/STATUS_MATRIX_round10.md`.
Optional items need an NVIDIA run to resolve; those are flagged "not measured" and should not be scored as facts.
