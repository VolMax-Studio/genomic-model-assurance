# Case Study 05 — Experimental Control Integrity (S2 ERRATA v2/v3 → v4)

> **Key Technical Demonstration: *Reproducibility Is Not Correctness.***

## 1. Research Question
Do deterministic builds across Python hash seeds, verified SHA-256 manifests, and 100% passing DNA decode gates guarantee that non-canonical forced-segmentation OOD controls and twin controls are semantically valid?

## 2. Model & Dataset Provenance
- **Reference Genome:** `T2T-CHM13v2.0` (`CC0`, pinned `chm13v2.0.fa.gz` SHA-256 `f274b0ee...`).
- **Annotations:** Primary GENCODEv35 CAT/Liftoff v2 (`0512b4a2...`); Secondary RefSeq Liftoff v5.3 (`2d25c93f...`, yielding `77` sensitivity-excluded windows).
- **Tokenizer:** Pinned `moderngena-base` `tokenizer.json` (`[CLS]=1`, `[SEP]=2`, `[UNK]=0`, `[PAD]=3`).
- **Packages Audited:** `design_v3_freeze/` (rejected frozen candidate, preserved unchanged) vs. `design_v4_freeze/` (remediated frozen design).

## 3. Experimental Design
In S2, every forced-segmentation intervention (`F1`, `F2`) requires matched out-of-distribution (OOD) controls (`Osite`, `Onear`, `Ofar` in tiers `T1–T3`) and `ref→alt` twin controls (`Onear_twin_alt`, `Ofar_twin_alt`) constructed on `432` genomic windows (`72 × 6` stratum × length cells). During the Final Freeze Gate on `design_v3_freeze/`, a separate internal auditing agent (Ananke) wrote a **zero-import internal semantic auditor** reconstructing every token span, boundary-displacement signature, tier, location, and twin transplant directly from the final emitted `input_ids`.

## 4. Acceptance Criteria
- Every non-canonical control must preserve exact DNA (`concat` and `decode`), satisfy `input_ids != tokenizer(seq).ids`, match its recorded frozen tier (`T1–T3`) and spatial location (`site`/`near`/`far`), have zero duplicates, and keep twin controls free of `F1` forcing at the edit site.
- Absolute coverage minimum **`≥ 36`** valid tier-`≤ T2` windows per cell and string (`F1`, `F2`, and joint intersection `F1 ∩ F2`) both before and after excluding the `77` secondary-annotation-inconsistent windows.

## 5. Observed Results

![S2 v3 vs v4 Control Integrity](../../evidence/figures/fig2_s2_v3_vs_v4_controls.svg)

| Metric (Same Internal Verifier on Emitted `input_ids`) | `design_v3_freeze` (Rejected) | `design_v4_freeze` (Frozen) |
|---|---:|---:|
| Byte-reproducible across `PYTHONHASHSEED` & `0` decode errors | Yes | Yes |
| Matched OOD controls (`Osite`/`Onear`/`Ofar`) | `1,238` | `1,781` |
| **Controls identical to canonical tokenization (no-ops)** | **`686` (`55.4%`)** | **`0` (`0.0%`)** |
| Controls matching no frozen tier (`T1–T3`) | `240` | **`0`** |
| Controls with invalid spatial location | `5` | **`0`** |
| **Invalid `ref→alt` twin controls** | **`516 / 516` (`100%`)** | **`0 / 638` (`0.0%`)** |
| Declared twin-to-F1 aliases (excluded from coverage) | `0` | `38 / 38` valid |
| Total detected semantic audit failures | **`2,255`** | **`0`** |
| Post-exclusion tier-`≤ T2` coverage (limit `≥ 36`) | `17–26` (per-string `F1`/`F2`; **FAIL 6/6**) | **`56–62` (`F1 ∩ F2` intersection; `PASS 6/6`)** |

## 6. Adversarial Counterexamples
- **Root Cause (`FF-B1` / `D1–D8`):** `b2_select_and_build.py` line 195 computed `fb = {e - a for _, e in seg}` on already-local segment ends, double-subtracting the window offset `a`. At any non-zero offset, the builder silently emitted canonical tokenizations (`b_hat = 0.0` in >41% of windows). The same defect was also traced back to v2 feasibility scripts (`E2` in `S2_ERRATA_v2_v3.md`).
- **Additional Hidden Defect (`D7`):** `516/516` v3 twins either carried `F1` forcing at the edit site (`260`) or transplanted a canonical no-op ref control (`256`).
- **Anti-Favorable-Outcome Check:** Rebuilding with the corrected matcher under v3's narrower search scope yielded `72/72` coverage in all 6 cells, confirming the coverage gain came solely from fixing the defect, not from widening search criteria.

## 7. Verification Findings
`S2_FINAL_FREEZE_REGATE_V4.md` (`PASS`, internal separate-agent verification) verified `38/38` v4 files, `85/85` preserved historical artifacts, `432/432` unchanged windows, `1,728/1,728` unchanged canonical records, `3×` deterministic hashes (`PYTHONHASHSEED ∈ {1, 987, 31337}`), `0` detected semantic failures under the same internal audit across all `6,307` records, and full `F1`, `F2`, and `F1 ∩ F2` intersection coverage (`56–62` post-exclusion; see [`evidence/s2_ood_coverage_intersection_v4.csv`](../../evidence/s2_ood_coverage_intersection_v4.csv)).

## 8. Final Verdict
- **`design_v3_freeze`:** **`FAIL_FIX_REQUIRED`** (Preserved with errata).
- **`design_v4_freeze`:** **`PASS`** (Frozen design approved internally).

## 9. Limitations
Eliminating every defect detected by the internal semantic audit (`0` failures under the same audit) and achieving `70–72/72` (`56–62` post-exclusion) tier-`≤ T2` coverage does **not** prove identifiability assumption `A_T` (`u ≤ 1/3`), nor does it prove the absence of defects outside the audited invariants. Signature matching does not bound unobservable site-specific non-canonicality at the mutated base.

## 10. Reproduction Instructions
Full errata details (`E1–E4`) are preserved in [`errata/S2_ERRATA_SUMMARY.md`](../../errata/S2_ERRATA_SUMMARY.md), and the internally audited coverage matrix is in [`evidence/s2_ood_coverage_intersection_v4.csv`](../../evidence/s2_ood_coverage_intersection_v4.csv).

## 11. Links to Supporting Evidence
- [S2 Errata Summary (`E1–E4`)](../../errata/S2_ERRATA_SUMMARY.md)
- [v4 OOD Coverage Intersection Matrix CSV](../../evidence/s2_ood_coverage_intersection_v4.csv)
- [Figure 2 — v3 vs. v4 Control Integrity](../../evidence/figures/fig2_s2_v3_vs_v4_controls.svg)
- Master claim–evidence matrix (`CLM-10`, `CLM-11`): withheld from release 0.1.0 (see [RELEASE_SCOPE.md](../../RELEASE_SCOPE.md))
