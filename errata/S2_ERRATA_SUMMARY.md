# S2 Errata Summary (`E1–E4`: Preserved v2 and v3 Defects)

This errata record summarizes the defects identified during internal separate-agent auditing of preserved S2 versions (`design/` v2 and `design_v3_freeze/` v3) and remediated in `design_v4_freeze/` (v4). Rejected versions remain preserved verbatim in the private research archive without retroactive alteration.

## E1 — v3 Matched OOD Control & Twin Builder Defects (`FF-B1`, `D1–D8`)
In `design_v3_freeze/build/b2_select_and_build.py`, eight defects (`D1–D8`) were identified, anchored by `D1` (`fb = {e - a for _, e in seg}` double-subtracting offset `a` from already-local segment ends) and `D7` (twin controls retaining `F1` forcing or transplanting canonical ref controls):
- **`686 / 1,238` (`55.4%`)** matched OOD controls equaled the canonical tokenization (`input_ids == tokenizer(seq).ids`).
- **`240`** additional controls matched no frozen tier (`T1–T3`), and **`5`** had invalid spatial locations.
- **`516 / 516` (`100%`)** `ref→alt` twins were invalid (`260` carried `F1` forcing; `256` transplanted a canonical ref control).
- Actual v3 tier-`≤ T2` coverage was **`21–30`** per cell and string (`17–26` post-exclusion), below the frozen `≥ 36` minimum in every cell, invalidating v3's claimed `42–49` coverage table.

## E2 — v2 Offline Feasibility Scripts Carried the Same Offset Bug
`design/analysis/s2_matched_ood_tiers.py` and `s2_matched_ood_feasibility.py` contained the same `fb = {e - a}` bug. Earlier v2 statements claiming that tier-`≤ T2` matched controls were rare (`18–32%` T1) are therefore unsupported. Corrected v4 achieves `70–72 / 72` (`56–62` post-exclusion) tier-`≤ T2` coverage. No frozen decision rule (`O2` lower bound, `1.25×`/`1.50×` dual rule, `T1–T3` definitions, or `NOT IDENTIFIABLE` rules 1–4) was relaxed.

## E3 — Near-Control Centre Semantics
v3 measured `near` distance from the intervention-span centre rather than the substituted base position as defined in the frozen v2 control matrix (`≤ 96 bp` from edit). v4 implements the frozen text and re-validates every emitted control region.

## E4 — Unchanged Valid Components
All `432` genomic windows (`s2_windows.tsv` identity columns), the `77` secondary-annotation sensitivity exclusions, and all `1,728` canonical cohort records (`R`, `S1c_any`, `P1`, `D_lev_any`) were unaffected by `E1–E3` and reused byte-identically in `design_v4_freeze/`.
