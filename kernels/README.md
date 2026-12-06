# Experimental Metal 4 / NAX Kernels

This directory holds standalone `mx.fast.metal_kernel` microbenchmarks and prototypes before they are integrated into [`arniwesth/omlx`](https://github.com/arniwesth/omlx) (`custom-m5pro` branch).

See [`../docs/kernel-roadmap.md`](../docs/kernel-roadmap.md) for the active optimization targets:
1. Expert-deduplicated + shared-once MoE verify kernel (`M = 2..16`)
2. 6-bit / 4-bit NAX `skinny_qmm` for `lm_head` & QSA at `M = 2..8`
3. Fused Hyper-Connections V2 extended past `_V2_MAX_ROWS = 6 → 8`
4. M5 Pro 20-core split-K / occupancy autotuning
