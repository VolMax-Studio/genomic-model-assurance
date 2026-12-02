# ==========================================================================================================================
# DISTRIBUTION COPY of the frozen VolMax experiment script (frozen original SHA-256 614030ff9f775e1dc5303b4d5bbb24344a92b4e21b3acada674d2c432c7a3257).
# Only comments differ from the frozen original (verified: identical Python AST); see DISTRIBUTION_DIFF.patch.
#
# Copyright 2026 VolMax Studio Lab, except where noted below. VolMax Studio Lab's original code in this file is licensed
# under the Apache License, Version 2.0 (see LICENSE in this directory); this applies to this reproduction package only.
#
# Third-party code: the functions `instrumented_layer_forward` and `instrumented_mlp_forward` are MODIFIED derivatives of
# `ModernBertEncoderLayer.forward` and `ModernBertMLP.forward` from Hugging Face Transformers 5.20.2,
# file transformers/models/modernbert/modeling_modernbert.py, which carries the notice:
#     Copyright 2024 Answer.AI, LightOn, and contributors, and the HuggingFace Inc. team. All rights reserved.
#     Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
#     the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#     Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
#     "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# Modifications by VolMax Studio Lab (2026): intermediate results are bound to local names and passed to a read-only recorder
# (REC.rec); the sequence of model operations is unchanged. The full license text is in LICENSE-APACHE-2.0.txt.
# ==========================================================================================================================
"""VolMax GENA — FP16 targeted confirmation (layer-8 MLP overflow hypothesis M1). VERSION 2 (remediation of Gate F1–F3).
Author: Claude. Status: FROZEN CANDIDATE v2 — independent re-gate (Ananke) required before any GPU execution.
v1 is preserved unchanged in ../fp16_confirmation_v1_rejected/.

Real run (Kaggle T4, private):  python fp16_layer8_confirmation.py --sequences repro_sequences.json --out /kaggle/working
CPU dry run (random-init tiny ModernBERT, no weights):  python fp16_layer8_confirmation.py --dry-run-tiny --dry-variant mlp_wo --out DIR

Exit codes: 0 = a decision record was written (any verdict, including ABSTAIN); 3 = input identity invalid (ABSTAIN written);
4 = runtime/accelerator pin mismatch (ABSTAIN written); any other non-zero = crash.
Fail-closed principle: missing, duplicated, unexpected, malformed, non-finite or incomplete evidence => ABSTAIN. No value is
ever defaulted (no `x or 0`), and no check over an empty collection counts as passed.
"""
import argparse, hashlib, inspect, json, math, platform, sys, time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
FP16_MAX = 65504.0
MODEL_ID = "AIRI-Institute/moderngena-base"
REVISION = "7036ebb6eccbd299e7941363a15712706775c64e"
WEIGHTS_SHA256 = "bc5c2a68cb2b98b2f6903ee1e06ceef3501ccae0307f3f55eb54cb0ae8ea4498"
N_PARAMS = 136_120_832
PINS = {"transformers": "5.20.2", "tokenizers": "0.23.3", "torch_prefix": "2.11.0", "gpu_name_contains": "T4", "gpu_capability": [7, 5]}
SOURCE_HASHES = json.loads((HERE / "SOURCE_HASHES.json").read_text())
EXPECTED_INPUTS = json.loads((HERE / "EXPECTED_INPUTS.json").read_text())  # name -> sequence sha256, input_ids sha256, n_ids
TARGET_LAYER, TARGET_OP = 8, "mlp.Wo.out"
NONFINITE_CAPTURE_CAP = 4096          # if a first non-finite op has more non-finite elements than this, its evidence is incomplete
P3_TOL = {"fp32": 1e-5, "fp16_sdpa": 1e-4, "fp16_eager": 1e-4}


class Abstain(Exception):
    pass


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def isint(x):
    return isinstance(x, int) and not isinstance(x, bool)


# ----------------------------------------------------------------------------- recorder
class Recorder:
    def __init__(self):
        self.on = False; self.keep = False; self.log = []; self.tensors = {}

    def rec(self, layer, op, t):
        if not self.on:
            return
        x = t.detach()
        xf = x.float()
        fin = torch.isfinite(xf)
        n_nan = int(torch.isnan(xf).sum()); n_inf = int(torch.isinf(xf).sum())
        loc = None; locs = []
        if n_nan or n_inf:
            nz = (~fin).nonzero()
            loc = [int(v) for v in nz[0].tolist()]
            locs = [[int(v) for v in row] + ["inf" if bool(torch.isinf(xf[tuple(row.tolist())])) else "nan"] for row in nz[:NONFINITE_CAPTURE_CAP]]
        e = dict(seq=len(self.log), layer=layer, op=op, dtype=str(x.dtype).replace("torch.", ""), shape=list(x.shape),
                 max_abs_finite=float(xf[fin].abs().max()) if bool(fin.any()) else None,
                 n_nan=n_nan, n_inf=n_inf, n_over_fp16_max=int((xf[fin].abs() > FP16_MAX).sum()), first_nonfinite_loc=loc,
                 nonfinite_locs=locs, nonfinite_locs_complete=(n_nan + n_inf) <= NONFINITE_CAPTURE_CAP)
        if bool(fin.any()):
            flat = torch.where(fin, xf.abs(), torch.zeros_like(xf)).flatten()
            k = min(3, flat.numel()); v, i = flat.topk(k)
            e["top3_abs"] = [[float(a), [int(c) for c in torch.unravel_index(b, xf.shape)]] for a, b in zip(v.tolist(), i)]
        self.log.append(e)
        if self.keep:
            self.tensors[(layer, op)] = xf.cpu()


REC = Recorder()


# ----------------------------------------------------------------------------- instrumented forwards (MODIFIED derivatives of
# Transformers 5.20.2 ModernBertEncoderLayer.forward / ModernBertMLP.forward, Apache-2.0; modification: recorder calls added)
def instrumented_layer_forward(self, hidden_states, attention_mask=None, position_embeddings=None, **kwargs):
    lid = self.layer_idx
    REC.rec(lid, "resid.in", hidden_states)
    x = self.attn_norm(hidden_states)
    REC.rec(lid, "attn_norm.out", x)
    attn_output, _ = self.attn(x, position_embeddings=position_embeddings, attention_mask=attention_mask, **kwargs)
    REC.rec(lid, "attn.Wo.out", attn_output)
    hidden_states = hidden_states + attn_output
    REC.rec(lid, "resid.after_attn", hidden_states)
    m_in = self.mlp_norm(hidden_states)
    REC.rec(lid, "mlp_norm.out", m_in)
    m_out = self.mlp(m_in)
    hidden_states = hidden_states + m_out
    REC.rec(lid, "resid.after_mlp", hidden_states)
    return hidden_states


def instrumented_mlp_forward(self, hidden_states):
    lid = self._s1x_layer_idx
    wi = self.Wi(hidden_states)
    REC.rec(lid, "mlp.Wi.out", wi)
    input, gate = wi.chunk(2, dim=-1)
    a = self.act(input)
    REC.rec(lid, "mlp.act(input)", a)
    REC.rec(lid, "mlp.gate", gate)
    g = a * gate
    REC.rec(lid, "mlp.glu=act*gate", g)
    out = self.Wo(self.drop(g))
    REC.rec(lid, "mlp.Wo.out", out)
    return out


def install(models, mm):
    """patch the two classes ONCE and add per-model hooks; returns a single uninstall()"""
    orig = (mm.ModernBertEncoderLayer.forward, mm.ModernBertMLP.forward)
    if orig[0] is instrumented_layer_forward or orig[1] is instrumented_mlp_forward:
        raise Abstain("instrumentation already installed")
    hooks = []
    for model in models:
        for i, layer in enumerate(model.model.layers):
            layer.mlp._s1x_layer_idx = i
            hooks.append(layer.attn.Wqkv.register_forward_hook(lambda m, a, o, i=i: REC.rec(i, "attn.Wqkv.out", o)))
            hooks.append(layer.attn.Wo.register_forward_pre_hook(lambda m, a, i=i: REC.rec(i, "attn.core.out(=Wo.in)", a[0])))
        hooks.append(model.model.embeddings.register_forward_hook(lambda m, a, o: REC.rec(-1, "embeddings.out", o)))
        hooks.append(model.model.final_norm.register_forward_hook(lambda m, a, o: REC.rec(99, "final_norm.out", o)))
    mm.ModernBertEncoderLayer.forward = instrumented_layer_forward
    mm.ModernBertMLP.forward = instrumented_mlp_forward

    def uninstall():
        for h in hooks: h.remove()
        mm.ModernBertEncoderLayer.forward, mm.ModernBertMLP.forward = orig
    return uninstall


# ----------------------------------------------------------------------------- forward helpers
def set_attn(model, impl):
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(impl)
    else:
        model.config._attn_implementation = impl
    if not (model.config._attn_implementation == impl and all(l.attn.config._attn_implementation == impl for l in model.model.layers)):
        raise Abstain(f"could not set attention implementation {impl}")


def forward(model, enc, mode, device):
    set_attn(model, "eager" if mode == "fp16_eager" else "sdpa")
    with torch.inference_mode():
        if mode in ("fp16_sdpa", "fp16_eager"):
            with torch.autocast(device_type=device, dtype=torch.float16):
                out = model(**enc, output_hidden_states=True, return_dict=True)
        else:
            out = model(**enc, output_hidden_states=True, return_dict=True)
    return out.hidden_states[-1][0].float()


def first_nonfinite(log):
    return next((e for e in log if e["n_nan"] or e["n_inf"]), None)


def trace(model, enc, mode, device, keep=False):
    REC.log, REC.tensors, REC.on, REC.keep = [], {}, True, keep
    try:
        h = forward(model, enc, mode, device)
    finally:
        REC.on = False
    return dict(log=REC.log, tensors=REC.tensors, final=h)


def compare(a, b):
    """exact non-finite mask identity + max |diff| over elements finite in both (None only if no such element)"""
    same = bool(torch.equal(torch.isfinite(a), torch.isfinite(b))) and bool(torch.equal(torch.isnan(a), torch.isnan(b)))
    fm = torch.isfinite(a) & torch.isfinite(b)
    return dict(nonfinite_mask_identical=same, n_finite_compared=int(fm.sum()),
                max_abs_diff_finite=float((a[fm] - b[fm]).abs().max()) if bool(fm.any()) else None)


# ----------------------------------------------------------------------------- evidence validation + decision (frozen M1 criteria)
def _validate(results, expected):
    """Raise Abstain unless results hold exactly the expected identities with complete, well-typed, finite evidence."""
    if not isinstance(results, dict) or not results:
        raise Abstain("results empty or not a dict")
    names = set(results)
    exp_names = set(expected)
    if names != exp_names:
        raise Abstain(f"identity mismatch: missing={sorted(exp_names - names)} unexpected={sorted(names - exp_names)}")
    fails = sorted(n for n in names if n.startswith("fail_")); fins = sorted(n for n in names if n.startswith("finite_"))
    if len(fails) != 6 or len(fins) != 1 or len(fails) + len(fins) != len(names):
        raise Abstain(f"need exactly 6 fail_* and 1 finite_*; got {len(fails)} / {len(fins)} / {len(names)}")
    for n, r in results.items():
        if isinstance(expected, dict) and expected[n] is not None:
            if r.get("sequence_sha256") != expected[n]:
                raise Abstain(f"{n}: sequence identity mismatch")
        fp = r.get("fp16_sdpa")
        if not isinstance(fp, dict) or "first_nonfinite" not in fp:
            raise Abstain(f"{n}: fp16_sdpa.first_nonfinite missing")
        f = fp["first_nonfinite"]
        if f is not None:
            if not (isinstance(f, dict) and isint(f.get("layer")) and isinstance(f.get("op"), str) and isint(f.get("n_nan")) and isint(f.get("n_inf"))
                    and f["n_nan"] >= 0 and f["n_inf"] >= 0 and f["n_nan"] + f["n_inf"] >= 1):
                raise Abstain(f"{n}: malformed first_nonfinite")
        if n.startswith("fail_"):
            if f is not None and f["layer"] == TARGET_LAYER and f["op"] == TARGET_OP:
                if not isnum(r.get("fp32_min_abs_at_nonfinite")):
                    raise Abstain(f"{n}: FP32 magnitude at non-finite coordinates missing/non-finite/incomplete")
            if "propagation" in r and not isinstance(r["propagation"], dict):
                raise Abstain(f"{n}: malformed propagation")
        else:
            if not isnum(r.get("fp32_target_op_max_abs")):
                raise Abstain(f"{n}: finite control FP32 target-op max missing or non-finite")
    return fails, fins


def decide(results, expected=None):
    """Frozen M1 rule (unchanged from v1) behind a fail-closed evidence gate.
    expected: dict name -> sequence sha256 (default: the frozen real identities) or an iterable of names (logic tests).
    A failing sequence supports M1 iff (a) first non-finite op = layer 8 mlp.Wo.out, (b) Inf only (0 NaN, >=1 Inf),
    (c) |FP32 value| > 65504 at every non-finite coordinate of that op."""
    if expected is None:
        expected = {n: v["sequence_sha256"] for n, v in EXPECTED_INPUTS.items()}
    elif not isinstance(expected, dict):
        expected = {n: None for n in expected}
    try:
        fails, fins = _validate(results, expected)
    except Abstain as e:
        return dict(verdict="ABSTAIN", reason=str(e))
    cls = {}
    for k in fails:
        f = results[k]["fp16_sdpa"]["first_nonfinite"]
        cls[k] = "NO_NONFINITE" if f is None else ("TARGET" if (f["layer"] == TARGET_LAYER and f["op"] == TARGET_OP) else f"OTHER:{f['layer']}:{f['op']}")
    target = [k for k in fails if cls[k] == "TARGET"]
    pure_inf = [k for k in target if results[k]["fp16_sdpa"]["first_nonfinite"]["n_nan"] == 0 and results[k]["fp16_sdpa"]["first_nonfinite"]["n_inf"] >= 1]
    range_ok = [k for k in target if results[k]["fp32_min_abs_at_nonfinite"] > FP16_MAX]
    support = [k for k in target if k in pure_inf and k in range_ok]
    other = [k for k in fails if cls[k].startswith("OTHER")]
    none_ = [k for k in fails if cls[k] == "NO_NONFINITE"]
    prop = [k for k in support if isinstance(results[k].get("propagation"), dict)
            and results[k]["propagation"].get("layer9_attn_norm_first_nan") is True and results[k]["propagation"].get("layer9_output_all_nonfinite") is True]
    g = results[fins[0]]
    g_ok = g["fp16_sdpa"]["first_nonfinite"] is None and g["fp32_target_op_max_abs"] < FP16_MAX
    if len(other) >= 2 or len(set(target) - set(pure_inf)) >= 2 or len(set(target) - set(range_ok)) >= 2:
        verdict = "M1_FALSIFIED"
    elif len(support) >= 5 and g_ok:
        verdict = "M1_CONFIRMED"
    elif len(support) >= 5:
        verdict = "M1_PARTIAL_FINITE_CONTROL_ANOMALY"
    else:
        verdict = "INCONCLUSIVE"
    return dict(verdict=verdict, per_sequence_class=cls, n_failing=len(fails), n_target_op=len(target), n_pure_inf=len(pure_inf),
                n_range_exceeded=len(range_ok), n_supporting=len(support), n_other_first_op=len(other), n_no_nonfinite=len(none_),
                propagation_layer9_attn_norm_then_all=f"{len(prop)}/{len(support)}", finite_control=fins[0], finite_control_ok=g_ok,
                interpretation_note=("Observation = which op first holds non-finite values and the FP32 magnitude at those coordinates. "
                                     "M1 (range overflow of the float16 Wo output) is the mechanism these observations are compared against; "
                                     "M1_CONFIRMED means the observations match all frozen M1 predictions, not that other mechanisms are impossible."))


# ----------------------------------------------------------------------------- per-sequence analysis
def analyse_one(model, enc, device, modes):
    r = {}
    fp32 = trace(model, enc, "fp32", device, keep=True)
    r["fp32"] = dict(log=fp32["log"], first_nonfinite=first_nonfinite(fp32["log"]))
    for m in modes:
        t = trace(model, enc, m, device)
        r[m] = dict(log=t["log"], first_nonfinite=first_nonfinite(t["log"]), final_all_finite=bool(torch.isfinite(t["final"]).all()))
    f = r["fp16_sdpa"]["first_nonfinite"]
    v = vals = None
    if f is not None and (f["layer"], f["op"]) in fp32["tensors"] and f["nonfinite_locs_complete"]:
        T = fp32["tensors"][(f["layer"], f["op"])]
        v = float(T[tuple(f["first_nonfinite_loc"])])
        vals = [float(T[tuple(l[:-1])]) for l in f["nonfinite_locs"]]
    r["fp32_value_at_first_nonfinite"] = v
    r["fp32_values_at_nonfinite"] = vals
    r["fp32_min_abs_at_nonfinite"] = (min(abs(x) for x in vals) if vals and all(math.isfinite(x) for x in vals) else None)
    r["nonfinite_evidence_complete"] = bool(f is None or f["nonfinite_locs_complete"])
    tgt = fp32["tensors"].get((TARGET_LAYER, TARGET_OP))
    r["fp32_target_op_max_abs"] = float(tgt.abs().max()) if tgt is not None and bool(torch.isfinite(tgt).all()) else None
    r["fp32_target_op_n_over_fp16_max"] = int((tgt.abs() > FP16_MAX).sum()) if tgt is not None else None
    lg = r["fp16_sdpa"]["log"]
    l9 = [e for e in lg if e["layer"] == TARGET_LAYER + 1]
    first9 = next((e for e in l9 if e["n_nan"]), None)
    out9 = next((e for e in l9 if e["op"] == "resid.after_mlp"), None)
    r["propagation"] = dict(
        layer9_first_nan_op=first9["op"] if first9 else None,
        layer9_attn_norm_first_nan=bool(first9 and first9["op"] == "attn_norm.out"),
        layer9_output_all_nonfinite=bool(out9 and (out9["n_nan"] + out9["n_inf"]) == math.prod(out9["shape"])),
        target_resid_dtype=next((e["dtype"] for e in lg if e["layer"] == TARGET_LAYER and e["op"] == "resid.after_mlp"), None),
        target_resid_nonfinite=next(((e["n_inf"], e["n_nan"]) for e in lg if e["layer"] == TARGET_LAYER and e["op"] == "resid.after_mlp"), None))
    r["observations"] = dict(first_nonfinite_layer=f["layer"] if f else None, first_nonfinite_op=f["op"] if f else None,
                             n_inf=f["n_inf"] if f else 0, n_nan=f["n_nan"] if f else 0, dtype=f["dtype"] if f else None,
                             fp32_min_abs_at_those_coordinates=r["fp32_min_abs_at_nonfinite"])
    return r


def write(outd, res, code):
    (outd / "fp16_confirmation_results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(dict(decision=res.get("decision"), preconditions={k: v for k, v in res.get("preconditions", {}).items() if not k.startswith("P3_detail")}), indent=1, default=str))
    sys.exit(code)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences"); ap.add_argument("--out", required=True); ap.add_argument("--dry-run-tiny", action="store_true")
    ap.add_argument("--dry-variant", choices=["mlp_wo", "attn_wo", "glu", "none"], default="mlp_wo")
    a = ap.parse_args()
    outd = Path(a.out); outd.mkdir(parents=True, exist_ok=True)
    import transformers, tokenizers
    from transformers.models.modernbert import modeling_modernbert as mm
    env = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__, tokenizers=tokenizers.__version__,
               cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               gpu_capability=list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    src = {k: hashlib.sha256(inspect.getsource(getattr(mm, c).forward).encode()).hexdigest()
           for k, c in (("ModernBertEncoderLayer.forward", "ModernBertEncoderLayer"), ("ModernBertMLP.forward", "ModernBertMLP"))}
    res = dict(version=2, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), env=env, source_hashes_observed=src,
               preconditions={}, mode="dry_run_tiny_random_init" if a.dry_run_tiny else "real")
    pre = res["preconditions"]
    pre["P0_source_hash_match"] = src == SOURCE_HASHES
    pre["P0_library_pins"] = dict(transformers=env["transformers"] == PINS["transformers"], tokenizers=env["tokenizers"] == PINS["tokenizers"])
    if not (pre["P0_source_hash_match"] and all(pre["P0_library_pins"].values())):
        res["decision"] = dict(verdict="ABSTAIN", reason="source hash or transformers/tokenizers pin mismatch"); write(outd, res, 4)

    if a.dry_run_tiny:
        res["dry_variant"] = a.dry_variant
        torch.manual_seed(20261130)
        cfg = transformers.ModernBertConfig(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=10,
                                            num_attention_heads=4, global_attn_every_n_layers=3, local_attention=8,
                                            max_position_embeddings=128, pad_token_id=3, cls_token_id=1, sep_token_id=2)
        clean = transformers.ModernBertForMaskedLM(cfg).eval()
        inj = transformers.ModernBertForMaskedLM(cfg).eval(); inj.load_state_dict(clean.state_dict())
        L8 = inj.model.layers[8]
        with torch.no_grad():  # overflow injected into one model copy only; all weights stay inside float16 range
            if a.dry_variant == "mlp_wo":
                L8.mlp.Wi.weight.mul_(50.0); L8.mlp.Wo.weight[5].fill_(6.0e4)
            elif a.dry_variant == "attn_wo":
                L8.attn.Wqkv.weight.mul_(50.0); L8.attn.Wo.weight[5].fill_(6.0e4)
            elif a.dry_variant == "glu":
                L8.mlp.Wi.weight.mul_(2000.0)
        device = "cpu"
        gen = torch.Generator().manual_seed(1)
        items = {f"fail_tiny_{i}": (inj, torch.randint(4, 64, (1, 40), generator=gen)) for i in range(6)}
        items["finite_tiny_ctrl"] = (clean, torch.randint(4, 64, (1, 40), generator=gen))  # finite control = uninjected copy (harness)
        expected = {n: hashlib.sha256(json.dumps(ids.tolist()).encode()).hexdigest() for n, (_, ids) in items.items()}
        seq_sha = dict(expected)
        enc_of = lambda ids: {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        modes = ["fp16_sdpa", "fp16_eager"]
        uninstallers = []
    else:
        # identity of inputs BEFORE any download (exit 3 on failure)
        raw = Path(a.sequences).read_bytes()
        res["sequences_sha256"] = hashlib.sha256(raw).hexdigest()

        def no_dup(pairs):
            keys = [k for k, _ in pairs]
            if len(keys) != len(set(keys)):
                raise Abstain("duplicate keys in sequences file")
            return dict(pairs)
        try:
            seqs = json.loads(raw, object_pairs_hook=no_dup)
            if set(seqs) != set(EXPECTED_INPUTS):
                raise Abstain(f"sequence names differ from frozen identities: {sorted(set(seqs) ^ set(EXPECTED_INPUTS))}")
            for n, s in seqs.items():
                if not (isinstance(s, str) and s and set(s) <= set("ACGT")):
                    raise Abstain(f"{n}: malformed sequence")
                if hashlib.sha256(s.encode()).hexdigest() != EXPECTED_INPUTS[n]["sequence_sha256"]:
                    raise Abstain(f"{n}: sequence sha256 mismatch")
            if len({hashlib.sha256(s.encode()).hexdigest() for s in seqs.values()}) != len(seqs):
                raise Abstain("duplicated sequence content under different names")
        except (Abstain, ValueError) as e:
            res["decision"] = dict(verdict="ABSTAIN", reason=f"input identity: {e}"); write(outd, res, 3)
        # accelerator / runtime pins (exit 4)
        acc_ok = (torch.cuda.is_available() and PINS["gpu_name_contains"] in (env["gpu"] or "") and env["gpu_capability"] == PINS["gpu_capability"]
                  and env["torch"].startswith(PINS["torch_prefix"]))
        pre["P0_accelerator_runtime"] = dict(ok=acc_ok, expected=PINS, observed=dict(gpu=env["gpu"], capability=env["gpu_capability"], torch=env["torch"]))
        if not acc_ok:
            res["decision"] = dict(verdict="ABSTAIN", reason="accelerator/runtime pin mismatch"); write(outd, res, 4)
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer
        st = Path(hf_hub_download(MODEL_ID, filename="model.safetensors", revision=REVISION))
        pre["P1_weights_sha256_ok"] = hashlib.sha256(st.read_bytes()).hexdigest() == WEIGHTS_SHA256
        config = AutoConfig.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=False)
        if hasattr(config, "reference_compile"):
            config.reference_compile = False
        tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=False)
        model = AutoModelForMaskedLM.from_pretrained(MODEL_ID, revision=REVISION, config=config, torch_dtype=torch.float32,
                                                     attn_implementation="sdpa", use_safetensors=True, trust_remote_code=False).cuda().eval()
        pre["P1_param_count_ok"] = sum(p.numel() for p in model.parameters()) == N_PARAMS
        ids_of = {n: tok(s, return_tensors="pt")["input_ids"] for n, s in seqs.items()}
        pre["P1_tokenizer_input_ids_match"] = {n: hashlib.sha256(json.dumps(ids_of[n][0].tolist()).encode()).hexdigest() == EXPECTED_INPUTS[n]["input_ids_sha256"] for n in seqs}
        if not (pre["P1_weights_sha256_ok"] and pre["P1_param_count_ok"] and all(pre["P1_tokenizer_input_ids_match"].values())):
            res["decision"] = dict(verdict="ABSTAIN", reason="weights / parameter count / tokenizer pin failed"); write(outd, res, 0)
        device = "cuda"
        items = {n: (model, ids_of[n].cuda()) for n in seqs}
        seq_sha = {n: EXPECTED_INPUTS[n]["sequence_sha256"] for n in seqs}
        expected = None
        enc_of = lambda ids: {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        modes = ["fp16_sdpa", "fp16_eager"]

    # P2 stock reproduction (uninstrumented)
    stock = {n: {m: forward(mdl, enc_of(ids), m, device) for m in ["fp32"] + modes} for n, (mdl, ids) in items.items()}
    p2 = {n: dict(fp16_sdpa_final_all_finite=bool(torch.isfinite(v["fp16_sdpa"]).all()), fp32_final_all_finite=bool(torch.isfinite(v["fp32"]).all()))
          for n, v in stock.items()}
    pre["P2_stock"] = p2
    pre["P2_pattern_reproduced"] = (len(p2) == 7 and all(d["fp32_final_all_finite"] for d in p2.values())
                                    and all((not d["fp16_sdpa_final_all_finite"]) if n.startswith("fail_") else d["fp16_sdpa_final_all_finite"] for n, d in p2.items()))
    # P3 instrumentation equivalence WITH RECORDING ON, all modes, finite values + exact masks
    models = {id(m): m for m, _ in items.values()}
    uninstallers = [install(list(models.values()), mm)]
    p3 = {}
    for n, (mdl, ids) in items.items():
        for m in ["fp32"] + modes:
            t = trace(mdl, enc_of(ids), m, device)
            c = compare(t["final"], stock[n][m])
            c["recorded_ops"] = len(t["log"])
            tol = P3_TOL[m]
            must_have_finite = (m == "fp32") or n.startswith("finite_")
            c["ok"] = bool(c["nonfinite_mask_identical"] and c["recorded_ops"] > 0
                           and ((c["max_abs_diff_finite"] is not None and c["max_abs_diff_finite"] <= tol) if must_have_finite
                                else (c["max_abs_diff_finite"] is None or c["max_abs_diff_finite"] <= tol)))
            p3[f"{n}:{m}"] = c
    pre["P3_detail"] = p3
    pre["P3_ok"] = len(p3) == 7 * (1 + len(modes)) and all(v["ok"] for v in p3.values())
    if not (pre["P2_pattern_reproduced"] and pre["P3_ok"]) and not a.dry_run_tiny:
        for u in uninstallers: u()
        res["decision"] = dict(verdict="ABSTAIN", reason="P2 stock pattern not reproduced or P3 instrumentation not equivalent"); write(outd, res, 0)
    if not pre["P3_ok"]:
        for u in uninstallers: u()
        res["decision"] = dict(verdict="ABSTAIN", reason="P3 instrumentation not equivalent"); write(outd, res, 0)

    results = {}
    for n, (mdl, ids) in items.items():
        r = analyse_one(mdl, enc_of(ids), device, modes)
        r["sequence_sha256"] = seq_sha[n]
        results[n] = r
    for u in uninstallers: u()
    res["results"] = results
    res["decision"] = decide(results, expected if expected is not None else None)
    write(outd, res, 0)


if __name__ == "__main__":
    main()
