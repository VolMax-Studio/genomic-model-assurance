# Third-party notice (Apache License 2.0, section 4)

**Attribution:** VolMax Studio Lab. All files in this bundle are original VolMax Studio Lab work except the excerpt below.

| Item | Source | License | Status |
|---|---|---|---|
| `instrumented_layer_forward`, `instrumented_mlp_forward` in `fp16_layer8_confirmation.py` | Hugging Face Transformers 5.20.2, `transformers/models/modernbert/modeling_modernbert.py` (`ModernBertEncoderLayer.forward`, `ModernBertMLP.forward`) | Apache-2.0 | **Modified** |

- **Original copyright notice (retained):** Copyright 2024 Answer.AI, LightOn, and contributors, and the HuggingFace Inc. team. All rights reserved.
- **License text:** `LICENSE-APACHE-2.0.txt` (copied verbatim from the Transformers 5.20.2 distribution).
- **Modification notice:** VolMax Studio Lab, 2026 — intermediate results bound to local names and passed to a read-only recorder
  (`REC.rec`); the sequence of model operations is unchanged. The modified functions carry a notice in the script.
- **NOTICE file:** the Transformers 5.20.2 distribution contains no NOTICE file, so none is reproduced.
- `SOURCE_HASHES.json` holds SHA-256 values of the two unmodified upstream functions (used to check the installed library); it contains no upstream code.

**Distribution copy.** `fp16_layer8_confirmation.py` here is a distribution copy of the frozen experiment script with license and
modification comments added. Its Python code is identical to the frozen original (identical AST); `DISTRIBUTION_DIFF.patch` shows
every changed line. Frozen original SHA-256: `614030ff9f775e1dc5303b4d5bbb24344a92b4e21b3acada674d2c432c7a3257`.

No model weights, tokenizer files, hidden states or other model outputs are included.
