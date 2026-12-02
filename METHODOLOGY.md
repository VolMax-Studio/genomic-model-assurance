# Assurance Methodology

This document defines the internal technical assurance workflow applied across the VolMax GENA programme. The methodology applies structured engineering verification practices to machine-learning models and computational experiments using internal role separation between authoring and verification agents under human research ownership.

---

## 1. Five-Stage Assurance Pipeline

```text
1. Preflight & Model Integrity (S0)
        │  Pin revision, verify weights SHA-256, reconcile parameter count,
        │  audit remote code (trust_remote_code=False), baseline FP32 determinism
        ▼
2. Internally Frozen Design & Freeze Gate
        │  Freeze hypotheses, control matrices, decision rules, and exact input_ids
        │  internally before any GPU inference (not externally registered);
        │  verify semantic invariants directly on emitted inputs
        ▼
3. Internal Code Gate (Separate Agent)
        │  Adversarial testing of decision logic, cache identity, fail-closed guards,
        │  timing isolation, and transport manifests prior to GPU allocation
        ▼
4. Single Controlled Execution
        │  Private, pinned environment; checkpoint & hash raw outputs before downstream
        │  analysis; zero automatic retries or post-hoc threshold relaxation
        ▼
5. Internal Results Verification & Errata Preservation
           Reconstruct statistics from raw outputs without importing author code;
           preserve negative findings, abstentions, and rejected versions verbatim
```

---

## 2. Frozen Verdict Taxonomy

Every study and gate preserves its original protocol verdict without reinterpretation. All protocols and acceptance criteria were **frozen internally before GPU execution (not externally registered)**:

| Verdict | Exact Meaning in This Programme |
|---|---|
| **`OBSERVED`** | A directly measured factual quantity (e.g., tensor dtype, exact parameter count, non-finite coordinate) with complete diagnostic coverage. |
| **`SUPPORTED`** | A hypothesis met statistical and effect-size thresholds frozen internally before execution on valid evidence (explicitly tagged as *exploratory* when evaluated under a post-failure amendment such as S1 Track B). |
| **`NOT DEMONSTRATED`** | Valid evidence was collected and evaluated, and the internally frozen criteria for the effect were not met. Distinct from missing data. |
| **`NOT IDENTIFIABLE`** | Structural confounding, insufficient matched controls (`< 36` tier-`≤ T2` windows), control/twin disagreement (`> 2×`), or multiplier instability prevents attributing an observed difference to the target mechanism. |
| **`NOT EVALUABLE`** | Required observations were absent or below the minimum test count (`n < 6` in S2 Phase B v2 Q1); never reported as an observed negative finding. |
| **`ABSTAIN`** | A technical precondition, stability gate, or evidence-integrity check failed (e.g., S1 Track A FP16 non-finites, malformed `p`-values, missing diagnostic coverage). Fail-closed by design. |
| **`REJECTED`** | A candidate design or remediation failed acceptance criteria frozen internally before execution on valid evidence (e.g., R0 v2 Precision Island failing C3 representation fidelity on `4` unique sequences). |

---

## 3. Core Engineering Safeguards & Evidence Accessibility

1. **Identity Separation (`dna_id` vs. `input_key` vs. `role_id`):** When multiple tokenizations share the same DNA string (e.g., `6,269` unique tokenized inputs across `2,592` DNA strings in S2), representation caches are keyed strictly by `input_key` (hash of exact `input_ids` + attention mask), never by raw DNA string.
2. **Fail-Closed Decision Functions:** Missing keys, `None`, booleans, `NaN`/`Inf`, negative counts, incomplete operation coverage (`n_ops != expected_ops`), or zero/negative timing/memory measurements must trigger `ABSTAIN`, never silent pass.
3. **Immutable Preservation of Rejected Artifacts:** Rejected designs (`design_v1_rejected`, `design_v3_freeze`, `fp16_confirmation_v1_rejected`, `fp16_remediation_r0`) remain untouched and hashed alongside their errata rather than overwritten.
4. **Evidence Accessibility Distinction (`A/B/C/D`):** A cryptographic hash of an unavailable private artifact establishes internal tamper-evidence only; it is **not** independently accessible public evidence. The programme claim–evidence matrix (withheld from release 0.1.0; see [RELEASE_SCOPE.md](RELEASE_SCOPE.md)) classifies every claim as `A` (publicly reproducible), `B` (public summary of retained private evidence), `C` (internal verification finding), or `D` (pending/unverified).
