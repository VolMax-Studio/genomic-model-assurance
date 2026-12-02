# Primary References & Asset Provenance

## Target Model & Upstream Repositories
1. **Hugging Face Model Card & Weights:** `AIRI-Institute/moderngena-base`, pinned revision `7036ebb6eccbd299e7941363a15712706775c64e` (`model.safetensors`, `544,497,400` B, SHA-256 `bc5c2a68cb2b98b2f6903ee1e06ceef3501ccae0307f3f55eb54cb0ae8ea4498`). License field on model card: **none declared** (checked `2026-12-01`).
2. **Companion Checkpoints Checked:** `AIRI-Institute/moderngena-large` (`01de8202d4cf5e79d87d3e4f71f3e51ae923392b`, `377,841,664` params); `AIRI-Institute/gena-lm-bert-base-t2t` (`4f1352bd4e820f1dba341047f54ad7795e083bf2`).
3. **AIRI GitHub Repositories:** `https://github.com/AIRI-Institute/GENA_LM` (MIT; checked at `ed71502f71538ea1e28485381ac94fcae7211818`); `https://github.com/AIRI-Institute/modernGENA` (Apache-2.0).

## Software Stack (Pinned)
4. **Hugging Face Transformers `5.20.2`** (Apache-2.0): `transformers.models.modernbert.modeling_modernbert` (`ModernBertEncoderLayer.forward` SHA-256 `11936ebf...`, `ModernBertMLP.forward` SHA-256 `a6847024...`; Copyright 2024 Answer.AI, LightOn, and contributors, and the HuggingFace Inc. team).
5. **Hugging Face Tokenizers `0.23.3`** (Apache-2.0); **PyTorch `2.11.0+cu130`** (BSD-3-Clause); **Safetensors `0.8.0`** (Apache-2.0).

## Reference Genome & Annotations (S2 Design)
6. **T2T-CHM13v2.0 Assembly (`CC0`):** `marbl/CHM13`, `chm13v2.0.fa.gz` (SHA-256 `f274b0ee8bc1bca18d231d0eb80d764650d7f02d1fe07c43819e21168224304d`).
7. **Primary TSS Annotation:** GENCODEv35 CAT/Liftoff v2 (`chm13.draft_v2.0.gene_annotation.gff3`, derived primary table SHA-256 `0512b4a2...`).
8. **Secondary Sensitivity Annotation:** RefSeq Liftoff v5.3 (`chm13v2.0_RefSeq_Liftoff_v5.3.gff.gz`, derived secondary table SHA-256 `2d25c93f...`).

## Public Upstream Submissions (Verified Live `2026-12-01`)
9. **Technical Issue (`VolMax-Studio`, Open):** `https://github.com/AIRI-Institute/GENA_LM/issues/35` (*moderngena-base: FP16 autocast overflow at layer 8 MLP output projection*, submitted `2026-12-01T13:40:59Z`).
10. **Licensing Clarification Request (`VolMax-Studio`, Open):** `https://github.com/AIRI-Institute/GENA_LM/issues/36` (*License of the moderngena-base checkpoint weights and publication of evaluation metrics*, submitted `2026-12-01T13:41:40Z`).
11. **Model-Card Parameter-Count PR (Hugging Face):** Prepared, not yet submitted (`https://huggingface.co/AIRI-Institute/moderngena-base`).
