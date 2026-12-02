# Release scope — 0.1.0 (2026-12-02)

Release 0.1.0 publishes only material that contains **no new model-derived empirical results**.

| Material | Status in 0.1.0 |
|---|---|
| Verification methodology | Published |
| Reproduction code (Apache-2.0, two bundles) | Published; executable files byte-identical to the executed versions |
| Synthetic reproduction inputs | Published |
| Offline audit of experimental controls (case study 05, errata, coverage matrix, figure 2) | Published |
| Previously reported FP16 overflow finding | Referenced: [AIRI-Institute/GENA_LM#35](https://github.com/AIRI-Institute/GENA_LM/issues/35) |
| Formal identifiability counterexamples | Withheld pending a rights check; planned for a later release |
| Empirical case studies 01–04 and 06, aggregated metrics, claim–evidence matrix | Withheld pending [GENA_LM#36](https://github.com/AIRI-Institute/GENA_LM/issues/36) |
| Model weights, tokenizer files, hidden states, pooled representations, raw outputs | Never distributed |

## Changes relative to the internal staging version

These changes are documentation only:
- links to withheld files were removed or replaced with a note;
- `r0_precision_island/SHA256SUMS.txt` was regenerated for its README and no longer lists the withheld `R0_RESULTS_SUMMARY.json`;
- an internal distribution-history note was not carried over;
- `CITATION.cff` version and abstract now match this release.

No code, synthetic input, number or verdict was changed.
