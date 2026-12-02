# Genomic Model Assurance — release 0.1.0

**VolMax Studio Lab** · technical verification of machine-learning models.

This repository shows how we verify an ML model before anyone relies on its outputs. Our test subject is AIRI's publicly available genomic foundation model [`AIRI-Institute/moderngena-base`](https://huggingface.co/AIRI-Institute/moderngena-base), pinned at revision `7036ebb6`.

> **Scope of this release.** 0.1.0 is deliberately limited. It contains:
> - our verification methodology;
> - reproduction code we hold the rights to;
> - synthetic reproduction inputs;
> - an offline audit of experimental controls.
>
> New empirical results from the programme are **withheld** until the licence of the model weights is clarified ([GENA_LM#36](https://github.com/AIRI-Institute/GENA_LM/issues/36)). No model weights, tokenizer files or neural representations are distributed. See [RELEASE_SCOPE.md](RELEASE_SCOPE.md).

## What is here

| Item | What it demonstrates |
|---|---|
| [METHODOLOGY.md](METHODOLOGY.md) | The five-stage workflow, run with authoring and verification kept separate (each run by a different AI agent under human ownership): (1) preflight and model integrity; (2) design frozen before execution; (3) adversarial code gate; (4) a single controlled execution; (5) results reconstructed independently. Also the verdict taxonomy, which keeps NOT DEMONSTRATED distinct from NOT IDENTIFIABLE, ABSTAIN and REJECTED. |
| [reproducibility/m1_repro_bundle/](reproducibility/m1_repro_bundle/) | Apache-2.0 bundle that reproduces an **FP16 autocast overflow at the layer-8 MLP output** of `moderngena-base`, on 7 synthetic sequences. The finding is publicly reported to the model authors in [AIRI-Institute/GENA_LM#35](https://github.com/AIRI-Institute/GENA_LM/issues/35). |
| [reproducibility/r0_precision_island/](reproducibility/r0_precision_island/) | A candidate fix (an FP32 "precision island") that we tested and **rejected**: it removed every overflow but failed our fidelity criteria on 4 inputs. It is published as a previously reported negative result with reproduction code. |
| [case-studies/05-experimental-control-integrity/](case-studies/05-experimental-control-integrity/) | *Reproducibility is not correctness.* A frozen design that was byte-reproducible, hash-verified and passed every decode check still had 2,255 semantic control defects. A separate zero-import audit found them, and they were fixed before any GPU run. |
| [errata/S2_ERRATA_SUMMARY.md](errata/S2_ERRATA_SUMMARY.md) | How defects are recorded: rejected versions are preserved, never overwritten. |
| [references/REFERENCES.md](references/REFERENCES.md) | Pinned model, software and data provenance. |

## Quick check

```bash
cd reproducibility/m1_repro_bundle && sha256sum -c SHA256SUMS.txt
python fp16_layer8_confirmation.py --dry-run-tiny --dry-variant mlp_wo --out ./dry_out   # CPU, no downloads
```

The full GPU reproduction needs a Tesla T4 with the pinned stack (see [reproducibility/README.md](reproducibility/README.md)).

## Honest limits

- The verification here is **internal**. Protocols and code were written with AI assistance (Claude), and a separate AI agent verified them under human research ownership. It is not third-party validation.
- Acceptance criteria were frozen before execution but **not externally registered**.
- No biological, clinical or functional claims are made. All reproduction inputs are synthetic.

## Licence

This repository has no blanket licence; see [LICENSE](LICENSE).
- The code and synthetic inputs in the two reproduction bundles are Apache-2.0.
- All other content is © 2026 VolMax Studio Lab, all rights reserved.

## Contact

Technical verification audits of ML models, numerical stability, or experimental design: **volmax.core@gmail.com** · [volmax-studio.rs](https://www.volmax-studio.rs)
