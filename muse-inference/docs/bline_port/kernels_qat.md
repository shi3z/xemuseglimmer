# B-Line (Xenithium) Muse QAT / XMX kernels: source investigation

Repo: /home/shi3z/bline_src/b-line, commit ceb4590 (v1.5.5 docs commit). Read-only; nothing built or run.
Paths below are relative to the repo root. "Muse" = Muse-Glimmer-1.5-30B (dense 27.85B, 52 layers, H=6656, I=19968, V=202048), the same model as ours.

## 0. Executive summary

- B-Line's fast Muse path is **W4A8 on the unchanged Meta QAT integers**: s4 weights (x s8 activations) go straight into oneDNN's s8 x s4 matmul, which runs on XMX/DPAS. Group scales are fp16, g256. The weight offset is folded into a second small bf16 matmul (the "QAT correction").
- Activations are quantised to int8 **per 256-k group** (amax/127, round-to-nearest-even). The quantiser is fused into the preceding RMSNorm, gate_apply and swiglu kernels, so there is no standalone quant pass.
- With `XEN_MUSE_QAT_FULL=1` (default on when a `qat/` dir is found) the same oneDNN path serves **every row count, including 1-row decode and 8-16-row verify**. The BF16-derived W4-g32 base copy of the layer matrices is then not loaded. So the overlay replaces the base copy and is not an extra copy.
- Quality is measured, but only on B390 and B70, with the small ten-prompt set (748 rows) in `tools/muse-forward/prompts.tsv`. Against the CPU reference: **KL(ref||test) = 3.36e-3 mean without CORR_FUSE, 3.64e-3 with it, top-1 734/748 and 733/748** (commit 097e379, docs/ptl-b390.md). That is the W4A8 + bf16-correction error against the W4A16 CPU reference on the same Meta integers. This is the closest B-Line number to our KL threshold, but we do not know our threshold in the same units.
- Prefill: ~3,000 tok/s at 4K on 1x B70 TP1 (4K TTFT 1.33 s, commit 097e379), 2,265 tok/s at 45K (third-party, deriknel, issue #57/#71, B70). The only B60 numbers are 4x B60 TP4 (pp4096 2,737 -> 3,700 -> 4,209 tok/s with lanes and wave). There is **no 1x B60 Muse number in the repo**.
- There are no Muse GPU microbenchmarks or unit tests in the repo (only host tests for the loader, the parser and the CPU reference). The raw data for the Muse claims is not committed. `proof/` is Qwen4-35B-A3B on one B70, not Muse.

## 1. build_qat_pack.py and the qat/ overlay

### 1.1 What the script does (`scripts/muse/build_qat_pack.py`, 194 lines)
- Input is Meta's `Muse-Glimmer-1.5-30B-INT4` safetensors. Per matrix it reads `weight_packed` (U8, shape [n][k/2]), `weight_scale` (F16, [n][k/256]) and `weight_offset` (F16, [n][k/256]).
- `blocks_of` (L75-80) is a pure byte permutation of `weight_packed`, with no re-quantisation. It reshapes to (n/16, 16, k/128, 64) and transposes to (k/128, n/16, 64, 16), so each 1 KiB block is `[p][lane]`. Byte p*16+lane holds the two nibbles for k=2p, 2p+1 of column n0+lane, within one 128-k slab. The layout is `[k/128][n/16][64][16]`.
- `write_mat` (L82-90) writes the blocks, then `scale.T` (fp16 [k/256][n]), then `offset.T` (fp16 [k/256][n]).
- `write_gu` (L93-107) concatenates gate and up along n: blocks `[k/128][2I/16][1024]`, scales and offsets `[k/256][2I]`.
- Layer file layout, per layer (`layer-000..051.bin`): q 4096xH, k 256xH, v 256xH, gate 4096xH (the attention output gate, not the MLP gate), o Hx4096, gu (2I x H), down (H x I).
- `head.bin` is lm_head [V=202048][H] in the same tiled layout. `embed.bin` is row-major `[V][H/2]` plus scales and offsets.
- `norms.bin` holds the bf16 norms. `--sha256` only writes SHA256SUMS of the **output** files. The docs (RELEASE-CONDITIONS.md section 3) say a "byte-exact SHA-256 verification against the source tensors" is required, but the script does not do that check.
- The script writes `embed.bin` and `norms.bin`, but **nothing in `src/` reads them** (grep finds only the script). Embedding and norms come from the base W4-g32 / BF16 pack. So the embedding is not on QAT-exact integers in this engine.

### 1.2 Lossless?
- Integers and fp16 scales are preserved exactly. The repack is a byte permutation plus the load-time XOR below. The scale and offset fp16 values are kept as shipped.
- At load, `onednn_qat_g256_repack` (`src/kernels/gemm/onednn_pf.cpp` L582-598) rewrites the data:
  - It repacks the nibbles to oneDNN's `[n][k/2]` s4 with `q ^ 8` (u4 -> s4 = q-8; `repack` L128-158, XOR `0x88888888`). This is exact.
  - It **drops the offset** and instead stores `corr[g][n] = bf16((off + 8) * s)`. This rounds to **bf16**, a ~0.4% relative error on that term. The offset array is not kept.
- Algebra (header onednn_pf.hpp "Muse QAT g256 algebraic-split"): `w = (q+off)*s = (q-8)*s + (off+8)*s`.
  - Main term: `sum_k aq*(q-8)` as an int32 per 256-group, scaled in oneDNN by `sa[row][g]` (fp32, `attr.set_scales(SRC, mask 3, {1,256}, f32)`) and by `s256[g][n]` (fp16, `set_scales(WEIGHTS, 3, {256,1}, f16)`). This is `prim_qat_main`, L519-541.
  - Correction term: a second bf16 matmul `rs[m][ng_pad] x corr[ng_pad][n]` with `append_sum` post-op into the same fp32 output (`prim_qat_corr`, L552-569). `rs` is the **un-quantised** (fp32 sum rounded to bf16) group sum of the activation. `ng_pad = (k/256 + 15) & ~15` for Xe2 DPAS alignment.
  - So the offset path uses bf16 row sums of the true activation. Only the main term sees int8 activation error.
- Honest summary: the integer weights and fp16 scales are lossless. The offset becomes bf16 `(off+8)*s`. The activation is int8 per 256-k group (lossy). Both lossy parts are covered by B-Line's measured KL above.

### 1.3 Activation quantiser (`onednn_qat_g256_quant_rowsum`, L600-655)
- One work-group of 64 per (row, 256-group); each item takes 4 elements.
- `amax` and the row sum come from a group reduce. `sa = amax/127`, `q = rint(x*127/amax)` clamped to [-127, 127].
- It writes `aq[m][k]` (int8), `sa[m*ng + g]` and `rs_bf16[m][ng_pad]`.
- In the Muse engine this is fused into the neighbouring kernels (`src/arch/muse/engine_kernels.cpp`):
  - `gate_apply_unrot128_strided_qat_prequant` (L1192-1259), which fuses the attention output gate, the un-rotate and the quantiser for o_proj.
  - `swiglu_qat_prequant` / `swiglu_qat_prequant_corr` (L1286-1342), which fuse swiglu and the quantiser for down_proj.
  - `muse_pair_post_norm_rmsnorm_qat` (`src/kernels/residual/muse_pair_norm.cpp` L634), which fuses the post-norm, residual, next RMSNorm and the quantiser for qkvg and gu.

### 1.4 The env vars
Policy is in `src/arch/muse/config.cpp::resolve_muse_qat_policy` (L137-181), called at `engine_model.cpp` L1165.

| var | effect |
|---|---|
| `XEN_MUSE_QAT_DIR` | Directory of `layer-000.bin`. Else auto-discovers `<model>/qat`, `<model>/QAT-g256/qat` and `<model>/../QAT-g256/qat`. |
| `XEN_MUSE_QAT=0` | Disables QAT. |
| `XEN_MUSE_QAT_ONEDNN` (default on, `=0` turns it off) | Use the oneDNN s8 x s4 + corr route (`onednn_qat_g256_gemm`). If off, uses the ESIMD `w4a8_qat_pf` fallback (below) with `m.o` offsets kept. |
| `XEN_MUSE_QAT_FULL` (default on, `=0` turns it off) | `qat_used(rows) = qat_on && (qat_full || rows > 32)` (engine_model.cpp L2120). With FULL, **all** row counts including decode use the QAT GEMM. L1196-1201 removes every W4 matrix except `embed` / `lm_head` from the load plan, so the base W4-g32 layer matrices are never uploaded. Without FULL the QAT matrices serve prefill rows > 32 only, and decode keeps the g32 W4A16 base copy (`w4a16_gemm_rows`). |
| `XEN_MUSE_QAT_HEAD` (default on if `head.bin` exists and ONEDNN on) | `lm_head` through the QAT GEMM (`head4`, `load_qat` L1572-1641). It also feeds the drafter's shared head (`--draft-vocab 0`). |
| `XEN_MUSE_QAT_CORR_FUSE=1` (off) | The gate|up correction is added inside the swiglu prequant kernel instead of a second oneDNN pass. It is a numerics switch (KL 1.45e-3 vs main). Wins on B390 (4K TTFT 4.26 -> 3.87 s), loses slightly on B70 (1.33 -> 1.38 s). |
| `XEN_MUSE_PF_BF16=1` | bf16 prefill outputs, TP4 only (`onednn_qat_g256_gemm_b16`). |
| `XEN_MUSE_QAT_DUMP`, `XEN_MUSE_QAT_DEBUG`, `XEN_MUSE_PF_PROF` | Debug / profile (PF_PROF prints qrs / main / corr ms at exit). |

### 1.5 VRAM impact (30B)
- It is not an extra copy under the default policy (FULL on, so layers' base W4 is not loaded).
- Resident per matrix (`load_qat`, `engine_model.cpp` L1360-1643):
  - s4 `[n][k/2]`: 0.5 B/weight
  - fp16 scales `[k/256][n]`: 2 B per 256 weights
  - bf16 corr `[ng_pad][n]`: 2 B per 256 weights
  - Total about 0.5156 B/weight, so ~14.3 GB for the 27.85B parameters (our Q4_K is 0.5625 B/weight, ~15.7 GB). That is a saving of ~1.2-1.4 GB.
- Temporary load buffers (`tmp_w`, `tmp_o`) are freed after load. The fused qkvg matrix is built on the host and stacked ([q|k|v|gate] as one matrix per card).
- Still on the base pack: `embed` (and `lm_head` if HEAD is off). With HEAD on, the base `lm_head` W4 is **also** still in the plan (the filter keeps `key == lm_head`), so it costs an extra ~0.75 GB for the g32 head in addition to the QAT head. The code does not free it.
- Runtime scratch (`scratch_alloc`): `qat_aq` (int8 [rows][maxK]), `qat_sa`, `qat_rs`, and an fp32 `[rows][2I]` gate|up output (rows up to `rows_max <= 2048`). That is about 2048 x 39936 x 4 B ≈ 327 MB for gu_f plus the int8 buffers.
- The oneDNN primitives are cached per `(m,n,k,ldc)` string key in `Dev::prims` (an unbounded map). Each new row count costs tens of ms of JIT, hence `XEN_MUSE_GEMM_GRID`.
- The older non-QAT oneDNN W4A8 route (`onednn_w4a8_pf`, used by qwen/ds paths) repacks per call into scratch slots (`XEN_PF_ONEDNN_SLOTS`, `onednn_pf_keep`). The Muse QAT route does not need this, because it repacks once at load.

## 2. Muse kernels

### 2.1 Operand formats
- **oneDNN route (default)** (`onednn_pf.cpp`):
  - src = s8 `[m][k]` row-major; weights = s4 `{k,n}` tag::ba (`[n][k/2]`); dst = fp32 `[m][n]` with row stride `ldc` (or bf16 with a sum post-op).
  - The primitive uses a 256-k scale for both operands and `attr.set_deterministic(true)`. That was added in commit 23d6386 because oneDNN picked a non-deterministic reduction on B70 (issue #105).
  - The primitives are oneDNN's own (JIT'd) XMX kernels; the tile sizes are not visible in this repo.
  - The XL library is linked to `dnnl` (CMake: `xenithium_kernels_xl`, `find_library(dnnl)`). The comments say oneDNN 3.11; the b70 cookbook says 3.13.
- **ESIMD fallback** `launch_a8_qat<MB=32,NT=2,R=8,KB=2>` (`src/kernels/gemm/w4a16_rows.cpp` L1133-1281), used when `XEN_MUSE_QAT_ONEDNN=0`:
  - It runs `xmx::dpas<8,8,int32,int32,uint8,uint8, argument_type::s4, argument_type::s8>` directly. The weight B operand is **native s4**, with the nibbles converted by `v ^ 0x88888888` (u4 to s4) when staged into SLM. The activation A operand is s8 via `esimd::load_2d`.
  - Work-group of 16 items (`kWg=16`); tile `MB=32` rows x `NT=2` column tiles of 16; `R=8` row groups.
  - SLM is double-buffered, staging NT x 1024 B per 128-k group; one barrier per `KB=2` groups.
  - Per 128-k group the fold is: `acc += float(int32 gs + (8+off)*asum) * (s * sa)`, with `off` and `s` read as fp16 straight from the overlay. Here the offset is applied exactly in fp32 and is not rounded to bf16.
  - The built TU is `xenithium_kernels_xl`, compiled with `-doubleGRF` (256 GRF; the target is `bmg`). CMake comment: the `grf_size<256>` property does not reach ESIMD kernels under AOT.
  - A8 activations are quantised per **128-k** group here (`qat_pf_impl` L1471-1515), not per 256 as on the oneDNN route.
  - This is the closest analogue to the user's own "W4A8 DPAS on Q4_K" experiment.
- **Decode-only base route** (without FULL): `w4a16_gemm_rows` (`w4a16_gemm.cpp`; `gemm_m<1>`, `gemm_m4`, `gemm16`, `gemm32` per the qwen kernel map) is a fused-dequant W4A16 g32 (bf16 activations) from the BF16-derived pack. It is not the QAT integers, and it is a different quantisation from Meta's checkpoint.

### 2.2 Fusion and structure per layer (`engine_model.cpp` run(), roughly L2570-2640 as the wave path shows)
1. Fused post-norm + residual + RMSNorm + int8 prequant produces `aq/sa/rs`.
2. One oneDNN main + corr pair for the stacked qkvg matrix (4 GEMMs become 1; "cuts 4 main+corr calls to 1", `load_qat` L1497).
3. `qk_prep*` (RoPE, qk-norm, KV write) then `gqa_attn_fa_muse` (below).
4. `gate_apply_unrot128_strided_qat_prequant` then the o_proj main + corr.
5. gu main + corr (or CORR_FUSE) into a fp32 (or bf16) [rows][2I] scratch.
6. `swiglu_qat_prequant` then the down main + corr.
- Per linear layer that is 2 oneDNN launches (main and corr) plus the fused element-wise kernels. Decode and verify are captured as SYCL step graphs (`XEN_MUSE_GRAPHS=1`). The oneDNN primitive creation happens outside the graph.
- There is **no separate decode kernel for 1-16 rows**. The same oneDNN s8 x s4 matmul runs with small m. B390 evidence: 129 ms per step against 120 ms for the 13.7 GB weight read (docs/ptl-b390.md), about 93% of bandwidth on that device. There is no equivalent B70 / B60 single-row number in the repo. The "~97% bandwidth" claim in the rc1 notes has no raw data.
- Attention: the `gqa_attn_fa_muse` template (`src/kernels/attention/gqa_fa.cpp` L1294-1420, `muse_fa`) works as follows:
  - head_dim 128, 8 or 16 q heads per kv head, KV bf16 / int8 / int4 (Walsh-Hadamard rotated group-64).
  - One 16-row query block (`QB = 16`) per work-group; K/V staged into SLM as bf16 DPAS operands per 64-token page; online softmax; P.V as bf16 DPAS with hi/lo P (`LO` template argument).
  - Split-K tails via `fa_tail_plan` over all Xe cores (`XEN_MUSE_ATTN_SPLIT`, `XEN_MUSE_LOC_SPLIT`), then a merge kernel.
  - A sliding-window layer uses a KV ring (`ring_pages >= (window+rows-2)/64+2`).
  - `XEN_MUSE_PF_ATTN=i8` (opt-in; int8 KV only; rows > 128) makes q.k run as s8 x s8 DPAS: +3.3% at 12K (PR #99, CHANGES.md L84).
  - `XEN_MUSE_I4_ATTN=1` (int4 KV attention in integer codes, TP4 only).
  - There is no separate "prefill attention" kernel. The same template is used with more rows. The `docs/trained-qsa-xmx-prefill.md` file is the **qwen35 Swift trained-QSA** feature (PR #3 upstream), not Muse. Muse's own sparse attention is `KVQSA-V3` (`src/arch/muse/kvqsa.cpp`, global NoPE layers only, decode and long-context).
- `docs/kernel-map.md` is for **qwen35**, not Muse. It documents the 128-GRF vs 256-GRF split in the kernel library, the `w4a16_gemm_rows` row-count dispatch and oneDNN thresholds (`--prefill-gemm-rows`).

### 2.3 Quality / numerics evidence (all in-repo statements, no raw files)
- Commit 097e379: KL(main || CORR_FUSE) 1.45e-3 mean, 1.6e-2 p99, top-1 739/748; vs the CPU reference KL 3.64e-3 (fuse) and 3.36e-3 (no fuse), top-1 733 / 734 of 748. Ten prompts from `tools/muse-forward/prompts.tsv`; full vocab; teacher forced.
- Commit 23d6386: B70 determinism, 250/250 rows identical across runs once `set_deterministic(true)` is on (it had varied before).
- The weights are the model vendor's own QAT checkpoint. That is likely why a re-quantised path failed (our 20-90x KL) while this one reports ~3e-3 against a W4A16 reference: QAT was trained with group-256 + offset, and the activation int8 per-256 error is small relative to that.
- Our earlier experiment re-quantised Q4_K-dequantised weights to different groups. That is different from this, which keeps the integers unchanged.

## 3. Benchmarks and tests

- Unit tests: `tests/test_muse_host.cpp` (host reference vs `tests/muse_ref.py` golden, QAT policy discovery tests L328-331) and `tests/test_cli_env_host.cpp` (env passthrough). `tests/test_chat_muse.cpp` is the parser.
- **No GPU microbenchmark** for `onednn_qat_g256_*`, `w4a8_qat_pf` or the muse attention exists in `tests/` or `tools/` (`tools/muse-gpu/main.cpp` and `tools/muse-engine/main.cpp` are CLI drivers). `XEN_MUSE_PF_PROF=1` gives per-phase ms from the engine itself.
- KL tooling: `tools/kl/main.cpp` (dump and compare against a server's logprobs) and `tools/muse-forward` (CPU reference, `ref_dump_hf.py`, `llama_dump.cpp`).
- Numbers found (all from prose in docs and commit messages):

| claim | hardware | where | notes |
|---|---|---|---|
| 4K TTFT 1.33 s (about 3,080 tok/s) TP1 | **B70** | commit 097e379 | `bline-server`, 256 out, ABBA. CORR_FUSE gives 1.38 s. |
| 4K TTFT 3.87-4.26 s, 32K 33-36 s, decode 7.4-7.8 tok/s | Arc B390 iGPU (LPDDR5) | docs/ptl-b390.md | Not comparable with B60. |
| 45K prefill 2,265 tok/s | **B70**, third party (`@deriknel`, #57/#71) | docs/muse-gpu-preview.md | No committed log. |
| TP4 pp4096: 2,737 / 3,700 (lanes) / 4,209 (wave) tok/s | **4x B60** behind a Gen4 PCIe switch, TP4 | docs/muse-gpu-preview.md L82 | Lane plus wave overlap of the int8 all-reduce. Not portable to a single card. |
| Spec decode 1x B70: 164.7 med (T=1), 193.9-200 greedy | B70 | RELEASE-NOTES-muse-v1.4.0-rc1.md | Wide tree, DBlaze drafter (custom, not ours). |
| Plain decode, drafter off | B70 | `v1.4.0-preview` "28 tok/s" only | The rc1 notes give no QAT_FULL plain number. |

- **No 1x B60 Muse number anywhere in the repo.** The B60 data is the 4x B60 TP4 row and general (non-Muse) cookbook tables.
- Measurement rules (docs/RELEASE-CONDITIONS.md, docs/bench-guide.md): headlines use model-card sampling (temp 1.0, top_p 0.95, top_k 64, thinking on) and report median and pooled; greedy rows labelled separately; copy lookup off; prefix cache off for cold runs; `FAULT_DELTA = 0` from the kernel log, AER and IPMI before / after. Quality gates: parity vs FP32 / BF16 reference, NIAH, GSM8K. No numeric KL threshold is given for the Muse QAT path. `xenithium-bench` (`tools/bench`) is a client-side OpenAI-API benchmark. It measures decode tok/s as (tokens-1)/time and prefill tok/s as uncached prompt tokens / TTFT.

## 4. Prefill path

- `rows_max = min(2048, prefill_chunk)` (`engine_model.cpp` L926); default chunk 1024 (`serve.cpp` L99), max 2048; the CLI has `--prefill-chunk`. TP4 uses `--prefill-chunk 2048` with lanes.
- Each chunk runs every layer in one pass: the oneDNN QAT main + corr GEMMs at m = chunk rows, int8 prequant fused into the norms and activations, and `gqa_attn_fa_muse` over the KV pool (windowed layers use a ring).
- `XEN_MUSE_GEMM_GRID=1` (opt-in; `engine_model.cpp` L2121-2135): pad `m` up to the next multiple of 64 for m > 32, so prompt lengths do not trigger a JIT of a new oneDNN primitive; pad rows are scratch. TP4 pre-warms the sizes at load. Not a speed-up in itself, only removes first-use stalls (tens of ms per new m).
- TP4-only extras (not portable): `XEN_MUSE_PF_LANES`, `XEN_MUSE_PF_WAVE`, `XEN_MUSE_PF_RS`, `XEN_MUSE_WIRE_I8`, `XEN_MUSE_PARTS`, `XEN_MUSE_CTX_RS`, `XEN_MUSE_PF_BF16`.
- How they reach ~3,000 tok/s at 4K on one B70: int8 DPAS (s8 x s4 on XMX) with the dequant never materialised, and no fp16 weight copy. We cannot confirm the FLOP efficiency from the repo, since the oneDNN kernel is closed to inspection.
- B70 -> B60 scaling (my estimate, not in the repo): B60 has 20 Xe cores against 32, so about 0.6x of the compute. A 3,000 tok/s B70 at 4K would be ~1,800 tok/s at 4K on B60 if the kernel scales with compute. Attention cost at long context will lower both. Our 750 tok/s at 2K is below this.
- Portable to ggml-SYCL: the GEMM route (oneDNN s8 x s4 matmul with scale attributes plus a small bf16 correction matmul), the activation quantiser, and a fused-quant epilogue. The multi-card lane / wave / mailbox machinery, DBlaze drafter, KV int4 and KVQSA are not needed for a single B60.

## 5. Technique table

| technique | source files : functions : lines | how it differs from our engine | porting difficulty | expected effect on a single B60 (conservative) | VRAM delta | quality impact | license notes |
|---|---|---|---|---|---|---|---|
| W4A8 prefill GEMM via oneDNN s8 x s4 matmul with fp16 g256 weight scales and fp32 per-(row,256-k) activation scales | `src/kernels/gemm/onednn_pf.cpp` : `prim_qat_main` L519-541, `onednn_qat_g256_gemm` L657-707; header `include/xenithium/kernels/gemm/onednn_pf.hpp` | Ours dequantises to fp16 and uses oneDNN/oneMKL FP16 GEMM for large N, or fused dequant for N <= 32. Theirs keeps int4 resident, no dequant pass, int8 DPAS. Needs oneDNN >= 3.11 with s4 weights and attr scales on GPU, which we link already. | M (needs a s4 `[n][k/2]` weight layout, activation quantiser, scale tensors). The ggml Q4_K superblock layout must be translated, and the 6-bit sub-scales read as equal. | Prefill speed-up likely; B-Line gets ~3,000 tok/s at 4K on B70 (their number). Our 750 tok/s at 2K could plausibly reach 1.3-2x. A conservative estimate is +30-60%, not their B70-scaled figure. Our own earlier W4A8 DPAS test only gave 1.07-1.54x at N=48..256, so expect the same ceiling at small N. | Nibbles 0.5 B + fp16 scale 2 B/256 + bf16 corr 2 B/256 = 0.5156 B/weight (~14.3 GB), i.e. about 1.3 GB less than Q4_K if it replaces Q4_K. If kept in addition to Q4_K it is +14.3 GB and does not fit in 24 GB with 15.7 GB Q4_K. A full replacement also needs a decode path on the new layout. | Their measured KL vs the CPU reference is 3.4e-3 (B390, 748 rows, 10 prompts). Our past W4A8 attempts (20-90x over threshold) used re-quantised weights; this keeps Meta's integers. Per-256 int8 activation is coarser than per-128 or per-32. You must re-measure against our KL gate. | Apache-2.0, `onednn_pf.cpp` has an nxtlvltech modification notice, original Niluthon Xenithium Apache-2.0; no separate third-party headers. oneDNN is Apache-2.0 / linked as a library. |
| "QAT correction": split `w = (q-8)*s + (off+8)*s` and run `rowsum(A) . corr` as a bf16 matmul with sum post-op | `onednn_pf.cpp` : `onednn_qat_g256_repack` L582-598 (corr = bf16((off+8)*s)), `prim_qat_corr` L552-569, `onednn_qat_g256_quant_rowsum` L600-655 | We handle offset/min inside Q4_K dequant. For an int8-activation path, the offset has to be applied with exact or bf16 row sums of A, not of aq. This is the trick that keeps the s4 operand symmetric. | S-M (needs per-256-group scale+offset, which Q4_K gives as d, dmin and sub-scales; it works only if our 8 sub-scales per superblock are all equal, true for our lossless QAT replication, assumption to verify per tensor). | Part of the above. It costs a second pass over the fp32 output (~10% of B390 prefill; negligible on B70). `XEN_MUSE_QAT_CORR_FUSE` is the cheaper variant. | corr [k/256][n] bf16 is ~0.4% of weight bytes. | bf16 rounding of `(off+8)*s` and of the row sums. B-Line includes this error in the 3.4e-3 KL above. | Same as above. |
| Fused int8 prequant in RMSNorm / gate-apply / swiglu epilogues (no separate quant pass) | `src/arch/muse/engine_kernels.cpp` : `gate_apply_unrot128_strided_qat_prequant` L1192-1259, `swiglu_qat_prequant(_corr)` L1286-1342; `src/kernels/residual/muse_pair_norm.cpp` : `muse_pair_post_norm_rmsnorm_qat` L634 | ggml-SYCL runs norm, act and mul_mat as separate ops. Fusion needs ggml graph rewriting or custom ops. | M-L inside ggml (fusing across ops). A standalone quant kernel is S. | Fusion saves one read and write of the activations per linear layer. Prefill gain is small relative to the GEMM (a few %). Decode: more useful. | Scratch int8 `[rows][maxK]`, scales, rs: tens of MB at 2048 rows. | None beyond the quantiser. | Apache-2.0 (own code; the "Changed in 2026 by nxtlvltech" headers). |
| Decode and verify (1-16 rows) through the same oneDNN s8 x s4 QAT matmul (`XEN_MUSE_QAT_FULL`) | `engine_model.cpp` `qat_used` L2120, `gemm` L2139-2160; plan filter L1196-1201; SYCL step graphs `XEN_MUSE_GRAPHS` | Our decode is fused-dequant Q4_K matvec / mmq (bf16/fp16 activations). Theirs quantises activations to int8 even at m = 1. B390 shows ~93% of bandwidth. No B60/B70 plain-decode raw data in repo. | M (for correctness at m = 1..16 with graphs); L if the quantiser has to be fused as well. | Decode is already bandwidth-bound, ~0 to +10% (weights are about the same size). A bigger win is only for 8-16-row verify (we have 50-65 ms/step); the A8 path could cut the compute, but our own N=48..256 test showed 1.07-1.54x. | none (replaces the base copy) | Same KL as above. Verify rows would carry int8 error also in the target distribution, which matters for lossless speculative decoding: the target model distribution itself changes (documented as lossless relative to this W4A8 target). | Apache-2.0 |
| ESIMD W4A8 DPAS body with native s4 B operand, per-128-k fold with exact offset | `src/kernels/gemm/w4a16_rows.cpp` : `launch_a8_qat` L1133-1275 (`xmx::dpas<8,8,...,s4,s8>` L1203-ish), `a8_shape_qat` L1277, `qat_pf_impl` L1471, `w4a8_qat_pf` L1523; built in the 256-GRF XL library (`src/kernels/CMakeLists.txt`) | A reference for what we tried (W4A8 DPAS on Q4_K). Staging: nibble blocks `[k/128][n/16][1024 B]` copied to SLM, XORed `0x88888888` for s4; tile 32 rows x 32 columns, 16 items, A through `load_2d`, double-buffered SLM, one fold per 128-k. Offset applied exactly in fp32 (no bf16 rounding). | M-L (ESIMD, needs `-doubleGRF` XL library, ggml-SYCL does not use ESIMD today). | Likely the same 1.07-1.54x-class gain as we measured; no B-Line microbenchmark is committed to compare. | Same weights as the oneDNN route plus the offset array (+2 B/256 weights). | No bf16 rounding of offset; otherwise the same. | Apache-2.0 |
| Weights repacked once at load into oneDNN's `[n][k/2]` s4 layout (no per-call repack) | `onednn_pf.cpp` : `repack` L128-158, called from `onednn_qat_g256_repack` L582; `engine_model.cpp` `load_qat` L1360-1643 | Our layout is ggml Q4_K blocks. The oneDNN s4 layout requires a one-time conversion pass (device kernel plus temp buffer, so no 2x peak). | S-M | Required for the above. No effect by itself. | See VRAM above. Temporary `tmp_w` of one matrix is freed. | Lossless on integers. | Apache-2.0 |
| Per-row-count oneDNN primitive cache and `XEN_MUSE_GEMM_GRID` (pad m to a multiple of 64) | `onednn_pf.cpp` `Dev::prims` map; `engine_model.cpp` `gemm_rows` L2129-2133 | We likely build oneDNN primitives per shape too. | S | Removes first-use JIT stalls (tens of ms per new row count). Small effect on steady-state prefill. | Pad rows cost scratch only. | None (pad rows are zeros / scratch) | Apache-2.0 |
| `attr.set_deterministic(true)` on the matmuls | `onednn_pf.cpp` L526, L558, L757 | May matter for our reproducibility (greedy runs differing between launches). | S | None on speed ("TTFT and decode unchanged" on B70). | none | Reproducibility only. | Apache-2.0 |
| Fused-FA attention for Muse (head_dim 128, 16-row Q blocks, 64-token pages, SLM staged K/V, split-K tail, int8 q.k option) | `src/kernels/attention/gqa_fa.cpp` : `muse_fa` L1294-1420, `gqa_attn_fa_muse` L1360 | We run ggml-SYCL flash attention. Theirs is ESIMD with paged KV and a ring for 39 sliding layers. | L (ESIMD paged KV; not a drop-in for ggml). | Matters mainly at long context. At 2K tokens attention is a small share of prefill for a 28B dense model. | n/a | `PF_ATTN=i8` is a numerics switch (KL gate not documented for it); `PF_ATTN=exact` default. | Apache-2.0 |
| TP4 prefill lanes / wave / one-hop int8 all-reduce | `XEN_MUSE_PF_LANES`, `XEN_MUSE_PF_WAVE`, `XEN_MUSE_PF_RS`, `XEN_MUSE_WIRE_I8` (docs/muse-gpu-preview.md L82-90) | Multi-card only. | n/a | None on a single card. | n/a | Logprobs move by up to ~0.04 with 2+ lanes. | Apache-2.0 |

## 6. Licensing

- Repo LICENSE is Apache-2.0. NOTICE: B-Line is a modified fork of Niluthon's Xenithium (Apache-2.0, upstream commit ab8e45b), "Modifications Copyright 2026 nxtlvltech, Apache-2.0". Modified upstream files carry a short notice such as "Changed in 2026 by nxtlvltech" (seen in `onednn_pf.cpp`, `engine_kernels.cpp`). Only `src/arch/muse/kvqsa.cpp` and `.hpp` carry an explicit `SPDX-License-Identifier: Apache-2.0`.
- Muse GPU path (NOTICE last paragraph): "our own work built on the CPU preview". The Muse CPU preview was written against HF transformers (Apache-2.0) and llama.cpp (MIT) with "no code from either included".
- The kernels discussed here (`onednn_pf.cpp`, `w4a16_rows.cpp`, `engine_kernels.cpp`, `muse_pair_norm.cpp`, `gqa_fa.cpp`) have no third-party code headers. The third-party MIT-licensed material is limited to the DeepSeek and IQ tables (`src/kernels/ds41/iq_tables.hpp`, `iqk_body.hpp`, with `ds41/iq_NOTICE.txt`, `moe_NOTICE.txt`), which are not in the Muse path.
- Apache-2.0 allows reuse with attribution; keep the NOTICE text and mark modifications. Model weights (Meta Muse) are Apache-2.0, per NOTICE; the checkpoint is not in the repo. Cited community PR code (@gregnetau, @deriknel, @glorysdj) is merged under the repo license.

## 7. Caveats

- All performance numbers above are from prose in docs and commit messages, and none has committed raw logs.
- I did not run or compile anything, so tile sizes inside oneDNN's JIT kernels and the actual bytes streamed in decode are unverified.
- The 3,000 tok/s at 4K figure is computed from "4K TTFT 1.33 s" (commit 097e379), which is TTFT including the first token, so slightly understates pure prefill speed.
- Whether our Q4_K tensors have 8 equal 6-bit sub-scales per superblock (needed to extract the single g256 scale and offset) has to be checked on our GGUF.
