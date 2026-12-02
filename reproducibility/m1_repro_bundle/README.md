# Minimal Reproduction Bundle — `AIRI-Institute/moderngena-base` FP16 Autocast Layer-8 MLP Overflow

**Attribution:** VolMax Studio Lab

This self-contained bundle contains the Apache-2.0 §4 comment-annotated **distribution copy** of the diagnostic script, 7 synthetic DNA sequences (6 failing + 1 finite control), and companion integrity files required to reproduce the operation-level FP16 autocast overflow finding on `AIRI-Institute/moderngena-base` (`7036ebb6eccbd299e7941363a15712706775c64e`).

No model weights, no hidden states, no private artifacts, and no credentials are included. All 7 input sequences are synthetic A/C/G/T strings with no biological meaning.

## Bundle Contents

| File | Purpose |
|---|---|
| `fp16_layer8_confirmation.py` | Comment-annotated distribution copy of the frozen operation-level diagnostic script (identical Python AST to the executed script; see `DISTRIBUTION_DIFF.patch`, `LICENSE`, `LICENSE-APACHE-2.0.txt`, `NOTICE_THIRD_PARTY.md`). *Note: its historical docstring mentions `../fp16_confirmation_v1_rejected/`, which exists only in the private working archive, not in this public bundle.* |
| `repro_sequences.json` | 7 synthetic A/C/G/T sequences (`3 × 240 bp` failing, `3 × 1200 bp` failing, `1 × 240 bp` finite control) |
| `SOURCE_HASHES.json` | Expected SHA-256 hashes of `ModernBertEncoderLayer.forward` and `ModernBertMLP.forward` in `transformers==5.20.2` (must stay in the same directory as the script) |
| `EXPECTED_INPUTS.json` | Expected SHA-256 hashes and token counts of the 7 sequences (must stay in the same directory as the script) |
| `requirements.txt` | Exact Python dependency pins from the confirming Tesla T4 (`sm_75`) run |
| `SHA256SUMS.txt` | SHA-256 checksums of the 4 core bundle files (`fp16_layer8_confirmation.py` distribution copy, `repro_sequences.json`, `SOURCE_HASHES.json`, `EXPECTED_INPUTS.json`) |

## Verify Bundle Integrity

```bash
sha256sum -c SHA256SUMS.txt
```

## Exact CLI Execution (GPU — Tesla T4 `sm_75`)

Install dependencies matching the confirming environment (`Python 3.13`, `CUDA 13.0`, `torch==2.11.0+cu130`, `transformers==5.20.2`, `tokenizers==0.23.3`), then run from inside `m1_repro_bundle/`:

```bash
python fp16_layer8_confirmation.py --sequences repro_sequences.json --out ./out
```

### Notes on Strict Pin Checks
- `fp16_layer8_confirmation.py` is **fail-closed**: it verifies `SOURCE_HASHES.json`, `EXPECTED_INPUTS.json`, `transformers==5.20.2`, `tokenizers==0.23.3`, `torch==2.11.0*`, and a Tesla T4 (`sm_75`) GPU before executing inference, and exits with code `4` (`ABSTAIN`) if any pin differs.
- To reproduce the overflow on a different `transformers` version or different GPU architecture (e.g., V100 / A100 / H100), either run a minimal `AutoModelForMaskedLM` snippet under `torch.autocast("cuda", dtype=torch.float16)` on the 7 sequences in `repro_sequences.json` or update `PINS` and `SOURCE_HASHES.json` to match your installed `transformers` source.

## Optional CPU Dry-Run (No Model Weights Required)

To verify the instrumentation logic on CPU with a random-initialized tiny ModernBERT model (zero downloads):

```bash
python fp16_layer8_confirmation.py --dry-run-tiny --dry-variant mlp_wo --out ./dry_out
```
