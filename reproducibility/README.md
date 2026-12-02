# Reproducibility Guide

This directory contains the **cleared minimal reproduction bundles** for the completed numerical-stability studies (M1 and R0 v2). No model weights, tokenizer files, hidden states, or private logs are included.

## Bundles

1. **[`m1_repro_bundle/`](m1_repro_bundle/)** — Operation-level FP16 autocast overflow confirmation on `AIRI-Institute/moderngena-base` (`7` synthetic A/C/G/T sequences: `6` failing + `1` finite control).
   - Verify integrity: `cd m1_repro_bundle && sha256sum -c SHA256SUMS.txt`
   - Exact T4 GPU run (pinned `transformers==5.20.2`, `tokenizers==0.23.3`, `torch==2.11.0+cu130`):
     ```bash
     python fp16_layer8_confirmation.py --sequences repro_sequences.json --out ./out
     ```
   - Offline CPU dry-run (tiny random-init ModernBERT, zero model downloads):
     ```bash
     python fp16_layer8_confirmation.py --dry-run-tiny --dry-variant mlp_wo --out ./dry_out
     ```
   - *Apache-2.0 §4 Notice:* `fp16_layer8_confirmation.py` is a comment-only distribution copy (AST-identical to the frozen executed script; see `DISTRIBUTION_DIFF.patch`) carrying required Apache-2.0 modification and copyright notices (`NOTICE_THIRD_PARTY.md`, `LICENSE-APACHE-2.0.txt`).

2. **[`r0_precision_island/`](r0_precision_island/)** — Experimental FP32 Precision Island module (`fp16_precision_island.py`, **verdict: `REJECTED`**, provided strictly for reproduction of the negative finding) and the `4` affected `20 bp` synthetic sequences (`r0_affected_sequences.json`). The aggregated evaluation metrics (`R0_RESULTS_SUMMARY.json`) are withheld from release 0.1.0; the finding itself is public in [AIRI-Institute/GENA_LM#35](https://github.com/AIRI-Institute/GENA_LM/issues/35).
   - Verify integrity: `cd r0_precision_island && sha256sum -c SHA256SUMS.txt`

- All executable scripts and synthetic sequence files are byte-identical to the frozen, executed versions (only documentation and Apache-2.0 notices differ).

## Reference Environment Pins
See [`m1_repro_bundle/requirements.txt`](m1_repro_bundle/requirements.txt): `Python 3.13`, `torch==2.11.0+cu130`, `transformers==5.20.2`, `tokenizers==0.23.3`, NVIDIA Tesla T4 (`sm_75`).
