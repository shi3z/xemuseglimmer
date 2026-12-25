# Port log (B-Line commit ceb45907f3d4f8213049a80be9f55b467f72aee3, Apache-2.0)

| change | B-Line source consulted (file : function) | what is taken | what is ours | licence handling | measured |
|---|---|---|---|---|---|
| W4A8 one-plane direct Q4_K GEMM (`ggml-sycl/w4a8-q4k.cpp`, patches/0016) | `src/kernels/gemm/onednn_pf.cpp` : `onednn_qat_g256_repack` (offset algebra `w=(q-8)s+(off+8)s`), `prim_qat_corr` | the idea that the QAT offset can be applied through per-group activation sums so the int4 operand needs no per-sub-block scale | the whole kernel (ESIMD DPAS with weights as the A operand, planar Q4_K read in place, float offset term), eligibility scan, dispatch, quantiser | no B-Line code copied; algorithm credited here and in the file header; if code is ever copied: keep Apache-2.0 header, LICENSE, NOTICE and a change note | `docs/data/xe2_bline/`, `docs/data/xe2_w4a8_e2e/` |

## Round 6 (this branch, after report #5)
| item | status | evidence |
|---|---|---|
| Layer-aware KV (windowed table, victim eviction) | implemented, opt-in `KV_WIN_SLOTS` | docs/data/xe2_layer_kv (60K 20.66 GiB, 128K 22.21 GiB) |
| Mixed-precision W4A8 (`GGML_SYCL_W4A8_SEL/SELFILE/PROFILE=agent`) | gate,up,down all layers: 1.45x, KL 0.0006 | docs/data/xe2_mixed_precision |
| GEMM dispatch sweep | done (E2E) | docs/data/xe2_gemm_dispatch |
| Copy lookup v2 | implemented; no significant speed-up | docs/data/xe2_copy_lookup |
| Draft latency < 10 ms | NOT met (~12 ms) | docs/data/xe2_draft_latency |
| Agent benchmark | partial (scripted replay, JSON-format success) | docs/data/xe2_agent |
