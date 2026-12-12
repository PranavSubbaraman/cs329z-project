"""LaTeX tables for the final report, from results/final/summary.json and results/final/error_analysis.json.
--set expansion|combined reads results/{expansion,combined}/ instead and writes the same tables with the suffix
_exp/_comb (macros prefixed Exp/Comb).

Writes report/tables/{main,perinst_real,perinst_mut,symbolic}.tex (\\input by the report) and report/tables/macros.tex
(numbers quoted in the text, as \\newcommand macros, so the prose cannot drift from the data).
"""
import json
import os
import statistics
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "tables")
METHODS = [("liger", "Liger tests"), ("random", "Random (budget-matched)"), ("static", "Static LLM review"),
           ("no_z3", "Agent w/o Z3"), ("full", "Full agent (Z3)")]
LLM = ("static", "no_z3", "full")
SHORT = {"liger": "Liger", "random": "Random", "static": "Static", "no_z3": "No-Z3", "full": "Full"}


def pct(d):
    if not d:
        return "--"
    f = lambda x: f"{100 * x:.0f}"  # noqa: E731
    if d["min"] == d["max"]:
        return f"{f(d['mean'])}\\%"
    return f"{f(d['mean'])}\\% {{\\scriptsize[{f(d['min'])}--{f(d['max'])}]}}"


def counts(s):
    rows = s["rows"]["real"]
    nb = len({r["instance"] for r in rows if r["side"] == "buggy"})
    nf = len({r["instance"] for r in rows if r["side"] == "fixed"})
    return nb, nf, len(s.get("mutant_instances") or [])


def main_table(s):
    ar, am = s["aggregate"]["real"], s["aggregate"]["mutants"]
    nb, nf, nm = counts(s)
    L = [r"\begin{tabular}{@{}l ccccc cc c cc@{}}\toprule",
         f" & \\multicolumn{{5}}{{c}}{{Real bugs ({nb} buggy / {nf} fixed instances)}} & \\multicolumn{{2}}{{c}}{{Mutants ({nm})}} & & \\multicolumn{{2}}{{c}}{{Per run}}\\\\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(l){10-11}",
         r"Method & Detect & Target & Loc. & FA / flags & Proofs (false) & Detect & Loc. & & \$ & Exec-s\\\midrule"]
    for m, name in METHODS:
        g, h = ar.get(m), am.get(m)
        if not g and not h:
            continue
        g = g or {}
        h = h or {}
        fa = f"{g.get('false_alarms', 0)} / {g.get('flagged_real_on_fixed', 0)}" if g else "--"
        pr = f"{g.get('proofs', 0) + g.get('proofs_unclaimed', 0)} ({g.get('false_proofs', 0) + (h.get('false_proofs', 0) if h else 0)})" if m == "full" else "--"
        cost = f"{g['cost_per_run']:.2f}" if m in LLM and g else "--"
        ex = g.get("gpu_seconds_per_run")
        ex = f"{ex:.0f}" if ex else "--"
        L.append(f"{name} & {pct(g.get('detection_rate'))} & {pct(g.get('target_detection_rate'))} & "
                 f"{pct(g.get('localization_rate'))} & {fa} & {pr} & {pct(h.get('detection_rate'))} & "
                 f"{pct(h.get('localization_rate'))} & & {cost} & {ex}\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def cell(rows, inst, m):
    rs = sorted([r for r in rows if r["instance"] == inst and r["method"] == m], key=lambda r: r["run_index"])
    if not rs:
        return "--"
    side = rs[0]["side"]
    if m == "liger":
        lt = rs[0].get("liger") or {}
        if "new_failures" in lt:  # mutants: differential against the base commit's passing tests
            return "killed" if lt["new_failures"] else "survived"
        if "passed" in lt:
            return f"{lt['passed']}/{lt['failed']}"
        return "caught" if rs[0]["outcome"] == "detection" else "miss"
    n = len(rs)
    if side == "buggy":
        d = sum(r["outcome"] == "detection" for r in rs)
        t = sum(r["outcome"] == "detection" and r.get("target", True) for r in rs)
        loc = sum(bool(r.get("localized")) for r in rs)
        txt = f"{d}/{n}"
        if t != d:
            txt += f" ({t}$^\\dagger$)"
        if m in LLM and d:
            txt += f", L{loc}"
        if m == "full":
            via = sum(bool(r.get("via_z3")) for r in rs)
            if via:
                txt += f", W{via}"
        pre = sum(r["outcome"] == "miss_preexisting_bug" for r in rs)
        if pre:
            txt += f", B{pre}"
        fp = sum(r.get("proof") == "false_proof" for r in rs)
        if fp:
            txt += f", \\textbf{{FP{fp}}}"
        return txt
    c = sum(r["outcome"] == "correct_no_bug" for r in rs)
    fa = sum(r["outcome"] == "false_alarm" for r in rs)
    fl = sum(r["outcome"] == "possible_new_bug" for r in rs)
    pr = sum(r.get("proof") in ("proof", "proof_not_claimed") for r in rs)
    parts = [f"{c}/{n} ok"]
    if fl:
        parts.append(f"F{fl}")
    if fa:
        parts.append(f"\\textbf{{FA{fa}}}")
    if pr:
        parts.append(f"P{pr}")
    return ", ".join(parts)


def perinst(s, part, insts):
    rows = s["rows"][part]
    cols = [m for m, _ in METHODS if any(r["method"] == m for r in rows)]
    L = [r"\begin{tabular}{@{}lll" + "c" * len(cols) + r"@{}}\toprule",
         "Instance & Class & Side & " + " & ".join(SHORT[m] for m in cols) + r"\\\midrule"]
    for inst in insts:
        r0 = next((r for r in rows if r["instance"] == inst), None)
        if not r0:
            continue
        cls = r0["class"].replace("mutant: ", "").replace("arithmetic (operator)", "AOR").replace("constant", "CRP").replace(
            "logic (relational operator)", "ROR")
        L.append(f"\\texttt{{{inst.replace('_', chr(92) + '_')}}} & {cls} & {r0['side']} & " + " & ".join(cell(rows, inst, m) for m in cols) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def symbolic(ea):
    groups = [("real", "buggy", "Real, buggy"), ("real", "fixed", "Real, fixed"), ("mutants", "buggy", "Mutants")]
    L = [r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule",
         r" & Runs & Calls & \makecell{Kernel conf.\\failed} & \makecell{Reference\\conf. failed} & \makecell{Z3 timeout\\(unknown)} & "
         r"\makecell{SAT witness\\replayed} & \makecell{UNSAT, proof\\withheld} & Proofs\\\midrule"]
    stats = {}
    for st, side, name in groups:
        xs = [x for x in ea if x["set"] == st and x["side"] == side and x["condition"] == "full"]
        if not xs:
            continue
        c = Counter()
        for x in xs:
            e = x["equiv"]
            c["runs"] += 1
            c["calls"] += len(e)
            c["kfail"] += any(q.get("kernel_conf") in ("fail", "model_error") for q in e)
            c["rfail"] += any(q.get("ref_conf") in ("fail", "model_error") for q in e)
            c["unknown"] += any(q.get("unknown") for q in e)
            c["wit"] += any(q.get("witness_replayed") for q in e)
            c["withheld"] += any(q.get("unsat") and not q.get("sat") and not q.get("unknown") and not q.get("proof")
                                 for q in e)
            c["proof"] += any(q.get("proof") for q in e)
        stats[(st, side)] = c
        L.append(f"{name} & {c['runs']} & {c['calls']} & {c['kfail']} & {c['rfail']} & {c['unknown']} & "
                 f"{c['wit']} & {c['withheld']} & {c['proof']}\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L), stats


# set -> (results directory, suffix of the .tex files, prefix of the macros) (PREREGISTRATION.md deviation 11)
SETS = {"original": ("results/final", "", ""), "expansion": ("results/expansion", "_exp", "Exp"),
        "combined": ("results/combined", "_comb", "Comb")}
ORIGINAL_REAL = ["tvd@39adfeef", "tvd@559d33e7", "flce@395d6166", "flce@ae47958e", "flce@e44a5fe8", "flce@9ac26bb8",
                 "ce@8c7a5078"]


def real_order(s):
    """Instances in the order of benchmark/instances.json (each pair's buggy then fixed instance)."""
    have = {r["instance"] for r in s["rows"]["real"]}
    inst = json.load(open(os.path.join(ROOT, "benchmark/instances.json")))
    inst = inst["instances"] if isinstance(inst, dict) else inst
    order = [i for i in ORIGINAL_REAL if i in have]
    for x in inst:
        iid = x.get("instance_id") or x.get("id")
        if iid in have and iid not in order:
            order.append(iid)
    return order + sorted(have - set(order))


# expansion real-bug pairs for the appendix table (PREREGISTRATION.md deviation 11); the Liger column is read from
# results/expansion/libtests.json (scripts/harness/liger_tests_pairs.py)
EXP_PAIRS = [
    ("E1_ce_true_class_precision", r"E1 Cross-entropy (\#1329)", "precision",
     "float16 true-class gradient of a confident row rounded in the logits buffer"),
    ("E2_sparsemax_row_max", r"E2 Sparsemax (\#1545)", "precision",
     r"float32 row with a large common offset: the threshold loses the $-1$"),
    ("E3_sparsemax_lowprec_grad", r"E3 Sparsemax (\#1609)", "precision",
     "bf16/fp16 backward rounds the support mean to the output dtype"),
    ("E4_kl_div_mixed_dtype", r"E4 KL divergence (\#1625)", "dtype handling",
     "float32 input with a low-precision target: the input gradient is flushed to zero"),
    ("E5_jsd_underflow", r"E5 JSD (\#1397)", "underflow", r"both log-probabilities below about $-104$: NaN"),
    ("E6_rope_seq1_stride", r"E6 RoPE (\#1527)", "index arithmetic", r"sequence length 1, batch $\ge 2$: wrong token stride"),
    ("E7_poly_norm_fp16_overflow", r"E7 PolyNorm (\#1540)", "overflow", r"float16 $\sum x^6$ overflows, the cubic term drops"),
    ("E8_tiled_mlp_weight_grads", r"E8 Tiled MLP (\#1520)", "gradient flow", "input without grad: the weights get no gradient"),
    ("E9_group_norm_fp32_stats", r"E9 GroupNorm (\#1538)", "precision", "float16 group mean/variance accumulated in float16"),
    ("E10_layer_norm_fp32_stats", r"E10 LayerNorm (\#1498)", "precision", "bf16/fp16 statistics saved in the input dtype"),
    ("E11_rms_norm_dw_accum", r"E11 RMSNorm (\#950)", "precision",
     r"llama mode, $\ge 32768$ rows: block backward accumulates $dW$ in float16"),
]


def bench_exp_rows():
    labels = {p["pair_id"]: p for p in json.load(open(os.path.join(ROOT, "harness_only/labels.json")))["pairs"]}
    lt_f = os.path.join(ROOT, "results/expansion/libtests.json")
    lt = json.load(open(lt_f)) if os.path.exists(lt_f) else {}
    rows = []
    for pid, name, cls, trig in EXP_PAIRS:
        p, t = labels[pid], lt.get(pid) or {}
        lib = "--" if not t or "error" in t else ("caught" if t["caught"] else "missed")
        rows.append(f"{name} & {cls} & {trig} & \\texttt{{{p['buggy'][:8]}}}$\\to$\\texttt{{{p['fixed'][:8]}}} & {lib}\\\\")
    return "\n".join(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="original", choices=sorted(SETS))
    a = ap.parse_args()
    rdir, suf, pre = SETS[a.set]
    s = json.load(open(os.path.join(ROOT, rdir, "summary.json")))
    ea = json.load(open(os.path.join(ROOT, rdir, "error_analysis.json")))
    os.makedirs(OUT, exist_ok=True)
    real = ORIGINAL_REAL if a.set == "original" else real_order(s)
    open(os.path.join(OUT, f"main{suf}.tex"), "w").write(main_table(s) + "\n")
    open(os.path.join(OUT, f"perinst_real{suf}.tex"), "w").write(perinst(s, "real", real) + "\n")
    if s["rows"]["mutants"]:
        open(os.path.join(OUT, f"perinst_mut{suf}.tex"), "w").write(perinst(s, "mutants", s["mutant_instances"]) + "\n")
    tab, stats = symbolic(ea)
    open(os.path.join(OUT, f"symbolic{suf}.tex"), "w").write(tab + "\n")
    if a.set == "expansion":
        open(os.path.join(OUT, "bench_exp.tex"), "w").write(
            "\\begin{tabular}{@{}lllll@{}}\\toprule\n"
            "Bug (fix PR) & Class & Triggering condition & Buggy $\\to$ fixed & Liger tests\\\\\\midrule\n"
            + bench_exp_rows() + "\n\\bottomrule\n\\end{tabular}\n")
    # macros for numbers quoted in the prose
    llm_runs = [r for p in ("real", "mutants") for r in s["rows"][p] if r["method"] in LLM]
    nb, nf, nm = counts(s)
    mac = {"totalcost": f"{s['spend_usd']:.0f}", "nllmruns": str(len(llm_runs)),
           "nrandomruns": str(sum(r["method"] == "random" for p in ("real", "mutants") for r in s["rows"][p]))}
    if a.set != "original":
        mac.update({"nbuggy": str(nb), "nfixed": str(nf), "nmut": str(nm)})
    if a.set == "expansion":
        lt_f = os.path.join(ROOT, "results/expansion/libtests.json")
        lt = json.load(open(lt_f)) if os.path.exists(lt_f) else {}
        mac["LigerCaught"] = str(sum(bool(v.get("caught")) for v in lt.values()))
        mac["LigerRun"] = str(sum("caught" in v for v in lt.values()))
    for p in ("real", "mutants"):
        for m, g in s["aggregate"][p].items():
            tag = ("Real" if p == "real" else "Mut") + {"liger": "Liger", "random": "Random", "static": "Static",
                                                         "no_z3": "NoZ", "full": "Full"}[m]
            if g.get("target_detection_rate") and a.set != "original":
                mac[f"tdet{tag}"] = f"{100 * g['target_detection_rate']['mean']:.0f}"
            if g.get("detection_rate"):
                mac[f"det{tag}"] = f"{100 * g['detection_rate']['mean']:.0f}"
            if g.get("localization_rate"):
                mac[f"loc{tag}"] = f"{100 * g['localization_rate']['mean']:.0f}"
            if m in LLM:
                mac[f"cost{tag}"] = f"{g['cost_per_run']:.2f}"
                mac[f"wall{tag}"] = f"{g['wall_per_run']:.0f}"
    open(os.path.join(OUT, f"macros{suf}.tex"), "w").write(
        "".join(f"\\newcommand{{\\{pre}{k}}}{{{v}}}\n" for k, v in sorted(mac.items())))
    print(open(os.path.join(OUT, f"main{suf}.tex")).read())
    print(open(os.path.join(OUT, f"perinst_real{suf}.tex")).read())
    print(tab)
    print(mac)


if __name__ == "__main__":
    main()
