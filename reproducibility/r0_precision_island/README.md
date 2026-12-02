# Experimental fp32 precision island for moderngena-base layer 8 — NOT an accepted fix

Attribution: VolMax Studio Lab.

- `fp16_precision_island.py` — the exact module that was tested (byte-identical to the frozen evaluation package; its docstring
  status line "re-gate pending" is historical: the evaluation has since concluded **REJECTED**).
- `r0_affected_sequences.json` — the 4 synthetic 20 bp inputs on which both variants failed the FP32-fidelity acceptance criteria frozen internally before GPU execution (not externally registered).
- `R0_RESULTS_SUMMARY.json` (aggregated metrics of the 1,726-input evaluation) is withheld from public release 0.1.0; see AIRI-Institute/GENA_LM#35 for the public finding.

License: VolMax Studio Lab code in this directory is Apache-2.0 (see LICENSE and NOTICE); package-scoped.

Usage (evaluation only): `import fp16_precision_island as ISL; h = ISL.apply_fp32_island(model, ISL.PRIMARY)` inside
`torch.autocast("cuda", dtype=torch.float16)`; `h.remove()` restores the original forward. Removed every recorded overflow on our
1,726 inputs, but did not preserve FP32 fidelity on 4 of them. For reliable results use FP32.
