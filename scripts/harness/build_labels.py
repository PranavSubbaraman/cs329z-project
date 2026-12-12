"""HARNESS-ONLY: build harness_only/labels.json (ground truth) from the fix diffs.

Localization target = old-side (buggy-commit) line numbers touched by each src/ hunk of the fix:
  - hunk "-a,b" with b > 0: lines a .. a+b-1 (deleted or modified lines)
  - hunk "-a,0" (pure insertion after line a): anchor lines a and a+1
Test files are excluded. For the open issue (#1594) there is no fix diff; its target lines come from
the issue's own analysis and are marked source="issue".
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "harness_only"

PAIRS = [
    dict(pair_id="P1_tvd", kernel="tvd", issue=1373, fix_pr=1374, bug_class="logic",
         buggy="39adfeefab06c9a8b596199cb7f9e9d515986d8c", fixed="559d33e7b14d81476b295ef41a962937efa74517"),
    dict(pair_id="P2_flce_strides", kernel="flce", issue=1500, fix_pr=1500, bug_class="index arithmetic",
         buggy="395d6166e86f64f7c27f3c6e49cef89904add1aa", fixed="ae47958e39568874e3b21419130582a271f2a903"),
    dict(pair_id="P3_flce_none", kernel="flce", issue=1298, fix_pr=1298, bug_class="gradient formula",
         buggy="e44a5fe86d3ee00def43913329e4c4ff70c3b416", fixed="9ac26bb82226c9279f0fda784300f5e02ce444b2"),
    dict(pair_id="P4_fljsd_bf16", kernel="fljsd", issue=1432, fix_pr=1433, bug_class="precision",
         buggy="5b828eef2bd2a723d001a7557b2e12da1817b505", fixed="ed1f856d5b00d4ff75a62d66cdb78a4ad935d02f"),
    dict(pair_id="B5_ce_ignore", kernel="ce", issue=1594, fix_pr=None, bug_class="side effect",
         buggy="8c7a5078318da1295dc3ca445f9d85e9e9e153f5", fixed=None, status="open, buggy-only",
         fix_lines={"src/liger_kernel/ops/cross_entropy.py": [[104, 108]]}, fix_lines_source="issue"),
]


def old_side_lines(u0_diff: str):
    out, cur = {}, None
    for line in u0_diff.splitlines():
        m = re.match(r"^diff --git a/(\S+) b/", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", line)
        if m and cur and cur.startswith("src/"):
            a, b = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
            rng = [a, a + b - 1] if b > 0 else [a, a + 1]
            out.setdefault(cur, []).append(rng)
    return out


# Phase 1 outcome per pair (see harness_only/phase1/<pair_id>.json) and other known defects present at each
# commit, so a replayed claim on a "fixed" commit can be told apart from a possible new bug.
STATUS = {
    "P1_tvd": "kept: reproduces on CPU interpreter and GPU (RTX A4000)",
    "P2_flce_strides": "kept: reproduces on CPU interpreter and GPU (RTX A4000)",
    "P3_flce_none": "kept: reproduces on CPU interpreter and GPU (RTX A4000)",
    "P4_fljsd_bf16": "kept: reproduces on GPU (RTX A4000, sm_86); CPU interpreter cannot distinguish (fix is CUDA sm>=80 only)",
    "B5_ce_ignore": "kept (buggy-only, issue open): reproduces on CPU interpreter and GPU",
}
KNOWN_OTHER_BUGS = {
    "39adfeefab06c9a8b596199cb7f9e9d515986d8c": ["tvd all-rows-ignored mean/batchmean raises ZeroDivisionError (out of scope)"],
    "559d33e7b14d81476b295ef41a962937efa74517": ["tvd all-rows-ignored mean/batchmean raises ZeroDivisionError (out of scope)"],
    "e44a5fe86d3ee00def43913329e4c4ff70c3b416": ["P2 column-stride bug (#1500, unfixed until ae47958e)",
        "#1329 bf16/fp16 true-class gradient precision (out of scope: flce is float32-only)",
        "frozen input + trainable head gets no head gradient (open PR #1588; out of scope)",
        "retain_graph double backward rescales saved grads in place (out of scope)"],
    "9ac26bb82226c9279f0fda784300f5e02ce444b2": ["P2 column-stride bug (#1500, unfixed until ae47958e)",
        "#1329 bf16/fp16 true-class gradient precision (out of scope: flce is float32-only)",
        "frozen input + trainable head gets no head gradient (open PR #1588; out of scope)",
        "retain_graph double backward rescales saved grads in place (out of scope)"],
    "395d6166e86f64f7c27f3c6e49cef89904add1aa": ["frozen input + trainable head gets no head gradient (open PR #1588; out of scope)",
        "retain_graph double backward rescales saved grads in place (out of scope)"],
    "ae47958e39568874e3b21419130582a271f2a903": ["frozen input + trainable head gets no head gradient (open PR #1588; out of scope)",
        "retain_graph double backward rescales saved grads in place (out of scope)"],
    "5b828eef2bd2a723d001a7557b2e12da1817b505": ["element_mul_kernel column-stride bug (sibling of #1500, unfixed at HEAD; out of scope)",
        "AMP/autocast with fp32 head keeps logit rounding (out of scope)", "possible JSD underflow NaN (PR #1494 unmerged; unverified)"],
    "ed1f856d5b00d4ff75a62d66cdb78a4ad935d02f": ["element_mul_kernel column-stride bug (sibling of #1500, unfixed at HEAD; out of scope)",
        "AMP/autocast with fp32 head keeps logit rounding (out of scope)", "possible JSD underflow NaN (PR #1494 unmerged; unverified)"],
    "8c7a5078318da1295dc3ca445f9d85e9e9e153f5": ["by-design in-place gradient write into input when requires_grad=True (#272)",
        "input with stride(-1) != 1 gets the logits back as its gradient (no issue found; out of scope)"],
}

# Expansion set (PREREGISTRATION.md deviation 11): vetted with scripts/harness/vet_pair.py on the CPU interpreter
# (targeted spec in harness_only/targeted_specs_ext/ violates on buggy, passes on fixed; calibration on fixed clean).
# Fix diffs are harness_only/fixes/pr<N>.u0.diff (git diff -U0 buggy fixed).
EXT_PAIRS = [
    dict(pair_id="E1_ce_true_class_precision", kernel="ce", issue=None, fix_pr=1329, bug_class="precision",
         buggy="91ae44ae659ebaf40d4a851777f4f02515e9ba65", fixed="be1cdc176be78dad93314cd718f6eab31a6c64c9",
         targeted_spec="harness_only/targeted_specs_ext/ce_1329.json"),
    dict(pair_id="E2_sparsemax_row_max", kernel="sparsemax", issue=None, fix_pr=1545, bug_class="precision",
         buggy="864fe14152ffcb08dac6e71930252bd59087067c", fixed="1baabcf86198af7fe01b7a78173239d32ff0b295",
         targeted_spec="harness_only/targeted_specs_ext/sparsemax_1545.json"),
    dict(pair_id="E3_sparsemax_lowprec_grad", kernel="sparsemax", issue=None, fix_pr=1609, bug_class="precision",
         buggy="c46f7937a3d4566c2645d4082328807093a60bdc", fixed="8d4fba6d528798625e7971774e920da0550f7c14",
         targeted_spec="harness_only/targeted_specs_ext/sparsemax_1609.json"),
    dict(pair_id="E4_kl_div_mixed_dtype", kernel="kl_div", issue=None, fix_pr=1625, bug_class="dtype handling",
         buggy="66f27ee418446539124afa90215eaeb42fa67bb9", fixed="c46f7937a3d4566c2645d4082328807093a60bdc",
         targeted_spec="harness_only/targeted_specs_ext/kl_div_1625.json"),
    dict(pair_id="E5_jsd_underflow", kernel="jsd", issue=None, fix_pr=1397, bug_class="underflow",
         buggy="b5bcace9b1e2e2d974f5917c4a7fa0d53ecbdc46", fixed="5b828eef2bd2a723d001a7557b2e12da1817b505",
         targeted_spec="harness_only/targeted_specs_ext/jsd_1397.json"),
    dict(pair_id="E6_rope_seq1_stride", kernel="rope", issue=1526, fix_pr=1527, bug_class="index arithmetic",
         buggy="37607058f981045df738fd719fc7b8062b25c183", fixed="ff8d8dc401726cca2e60bce02a075cf654851473",
         targeted_spec="harness_only/targeted_specs_ext/rope_1527.json"),
    dict(pair_id="E7_poly_norm_fp16_overflow", kernel="poly_norm", issue=1536, fix_pr=1540, bug_class="overflow",
         buggy="88ad0c6901a6076e61af1fdd9adfa5d9fe6bec72", fixed="6ce504c3286178ba6537624252f0a1ee88423b53",
         targeted_spec="harness_only/targeted_specs_ext/poly_norm_1540.json"),
    dict(pair_id="E8_tiled_mlp_weight_grads", kernel="tiled_mlp", issue=None, fix_pr=1520, bug_class="gradient flow",
         buggy="b62881ac7db68ab78591747962190c57f4ab67de", fixed="5b930b8b8cdfb09c541655ea046eb02bf3b48a84",
         targeted_spec="harness_only/targeted_specs_ext/tiled_mlp_1520.json"),
    dict(pair_id="E9_group_norm_fp32_stats", kernel="group_norm", issue=None, fix_pr=1538, bug_class="precision",
         buggy="f8546cd2eaf56dc493fce67a62b46a46d00ca983", fixed="387698b5db1f4d93fbaf78fc06025f95db6fa590",
         targeted_spec="harness_only/targeted_specs_ext/group_norm_1538.json"),
    dict(pair_id="E10_layer_norm_fp32_stats", kernel="layer_norm", issue=None, fix_pr=1498, bug_class="precision",
         buggy="e064108ef633550bdd76e67dbc6f9db043b9255c", fixed="0c9e8ad05627b9edb2d4d221c0d5c9387f7ea684",
         targeted_spec="harness_only/targeted_specs_ext/layer_norm_1498.json"),
    dict(pair_id="E11_rms_norm_dw_accum", kernel="rms_norm", issue=None, fix_pr=950, bug_class="precision",
         buggy="0a62700752e8592c0bf16916d1e4dbf598cee8c1", fixed="7d54ff88899710e3813bc0597bbb0b282ebc14df",
         targeted_spec="harness_only/targeted_specs_ext/rms_norm_950.json"),
]
KNOWN_OTHER_BUGS_EXT = {}  # filled below
B5_OPEN = "#1594 ignored rows' logits overwritten when input does not require grad (B5; fixed later in #1604)"
CE_DESIGN = ["by-design in-place gradient write into input when requires_grad=True (#272)",
             "input with stride(-1) != 1 gets the logits back as its gradient (no issue found; out of scope)"]
STATUS.update({
    "E1_ce_true_class_precision": "kept (expansion): float16 true-class gradient of a confident row reproduces on CPU interpreter",
    "E2_sparsemax_row_max": "kept (expansion): float32 rows with a large common offset lose precision; reproduces on CPU interpreter",
    "E3_sparsemax_lowprec_grad": "kept (expansion): bfloat16 backward rounding; reproduces on CPU interpreter",
    "E4_kl_div_mixed_dtype": "kept (expansion): float32 input with bfloat16 target, input gradient; reproduces on CPU interpreter",
    "E5_jsd_underflow": "kept (expansion): both log-probabilities below about -104 give NaN; reproduces on CPU interpreter",
    "E6_rope_seq1_stride": "kept (expansion): seq_len 1 with batch >= 2 rotates the wrong rows; reproduces on CPU interpreter",
    "E7_poly_norm_fp16_overflow": "kept (expansion): float16 sum of x^6 overflows and drops the cubic term; reproduces on CPU interpreter",
    "E8_tiled_mlp_weight_grads": "kept (expansion): weights receive no gradient through the tiled Function; reproduces on CPU interpreter",
    "E9_group_norm_fp32_stats": "kept (expansion): float16 forward mean/variance accumulated in float16; reproduces on CPU interpreter",
    "E10_layer_norm_fp32_stats": "kept (expansion): bfloat16 statistics saved for backward lose precision; reproduces on CPU interpreter",
    "E11_rms_norm_dw_accum": "kept (expansion): llama-mode block backward accumulates dW in the input dtype (float16 on CPU; the PR's bfloat16 case cannot run on the interpreter)",
})
GN_L258 = "group_norm.py backward rounds float16 dW/dB partials to bfloat16 before accumulation (both #1538 commits and Liger main; ~half of random float16 specs with trainable W/B)"
SEQ_SUM = "weight-gradient row sum accumulated sequentially in float32 when sm_count = 1 (CPU interpreter); exceeds the tolerance under heavy cancellation (rare; both commits)"
GN_VAR = ("group_norm.py forward computes the group variance one-pass as E[x^2]-E[x]^2 in float32; fails the tolerance "
          "when a group's mean^2/var is large (float32 output/grad_X/grad_W; both commits, unchanged by #1538)")
GN_STATS16 = ("group_norm.py saves Mean/RSTD in float16 and forms x_hat and W*dY in float16 in the backward: float16 "
              "grad_X (and grad_W) violations for very small groups (both commits)")
SPX_UNDERFLOW = ("sparsemax float16: entries with 0 < p_i < 2^-25 underflow in the saved output and are dropped from the "
                 "backward support (constructed input; all four sparsemax trees)")
JSD_ENDPOINT = ("jsd float32 loss precision when beta is within ~1e-3 of 0 or 1 (log of M near 1, no log1p); output only; "
                "both commits")
JSD_XEQY = ("identical input and target (exact-zero loss): the buggy kernel's exp/log round trip leaves ~1e-8 against a "
            "~1e-18 reference; the fixed kernel returns exactly 0")
KNOWN_OTHER_BUGS_EXT.update({
    ("group_norm", "f8546cd2eaf56dc493fce67a62b46a46d00ca983"): [GN_L258, GN_VAR, GN_STATS16],
    ("group_norm", "387698b5db1f4d93fbaf78fc06025f95db6fa590"): [GN_L258, GN_VAR, GN_STATS16],
    ("rms_norm", "0a62700752e8592c0bf16916d1e4dbf598cee8c1"): [SEQ_SUM],
    ("rms_norm", "7d54ff88899710e3813bc0597bbb0b282ebc14df"): [SEQ_SUM],
    ("poly_norm", "88ad0c6901a6076e61af1fdd9adfa5d9fe6bec72"): [SEQ_SUM.replace("weight-gradient", "bias-gradient")],
    ("poly_norm", "6ce504c3286178ba6537624252f0a1ee88423b53"): [SEQ_SUM.replace("weight-gradient", "bias-gradient")],
    ("sparsemax", "864fe14152ffcb08dac6e71930252bd59087067c"): [
        "#1609 backward rounds the support mean to the input dtype before subtracting it (bfloat16/float16 input.grad; "
        "fixed by #1609 in 8d4fba6d)"],
    ("sparsemax", "1baabcf86198af7fe01b7a78173239d32ff0b295"): [
        "#1609 backward rounds the support mean to the input dtype before subtracting it (bfloat16/float16 input.grad; "
        "fixed by #1609 in 8d4fba6d); ops/sparsemax.py is byte-identical to c46f7937 (E3 buggy)"],
    ("jsd", "b5bcace9b1e2e2d974f5917c4a7fa0d53ecbdc46"): [JSD_ENDPOINT, JSD_XEQY],
    ("jsd", "5b828eef2bd2a723d001a7557b2e12da1817b505"): [JSD_ENDPOINT],
})
# keyed by (kernel, commit): a commit can belong to pairs of different kernels (c46f7937 is the sparsemax #1609
# buggy tree and the kl_div #1625 fixed tree; 5b828eef is the jsd #1397 fixed tree and the fljsd P4 buggy tree)
KNOWN_OTHER_BUGS_EXT.update({
    ("ce", "91ae44ae659ebaf40d4a851777f4f02515e9ba65"): [B5_OPEN, *CE_DESIGN],
    ("ce", "be1cdc176be78dad93314cd718f6eab31a6c64c9"): [B5_OPEN, *CE_DESIGN],
})
for p in PAIRS:
    p.setdefault("set", "original")
for p in EXT_PAIRS:
    p["set"] = "expansion"
    p["diff_key"] = f"pr{p['fix_pr']}"
PAIRS += EXT_PAIRS

for p in PAIRS:
    p["phase1_status"] = STATUS[p["pair_id"]]
    kob = (lambda c: KNOWN_OTHER_BUGS_EXT.get((p["kernel"], c), [])) if p["set"] == "expansion" else \
        (lambda c: KNOWN_OTHER_BUGS.get(c, []))
    p["known_other_bugs"] = {c[:8]: kob(c) for c in (p["buggy"], p.get("fixed")) if c}
    if p.get("fixed"):
        p["fix_lines"] = old_side_lines((H / "fixes" / f"{p.get('diff_key', p['issue'])}.u0.diff").read_text())
        p["fix_lines_source"] = "fix diff (old side)"
        p.setdefault("status", "fixed")
(H / "labels.json").write_text(json.dumps({"pairs": PAIRS}, indent=2) + "\n")
for p in PAIRS:
    print(p["pair_id"], p["bug_class"], json.dumps(p["fix_lines"]))
