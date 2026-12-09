"""HARNESS-ONLY: mechanically generate single-token mutants of the gradient path of each benchmark kernel.

Classic mutation operators (Offutt et al.), one token per mutant, applied only inside the functions on the gradient
path of each kernel (listed in TARGETS), never in comments, strings, decorators, signatures or launch/performance
constants:
  ROR  relational operator replacement     >  <->  >=,   <  <->  <=,   ==  <->  !=
  AOR  arithmetic operator replacement     +  <->  -,    *  <->  /,    +=  <->  -=,   *=  <->  /=
  CRP  constant replacement                0 -> 1, any other numeric literal -> 0
Candidates that do not compile are dropped. A fixed-seed sample per kernel goes to scripts/mutants/validate.py.

    python scripts/mutants/generate.py --per-kernel 12 --out harness_only/mutants/candidates.json
"""
import argparse
import io
import json
import random
import tokenize
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = {"tvd": "559d33e7b14d81476b295ef41a962937efa74517", "ce": "8c7a5078318da1295dc3ca445f9d85e9e9e153f5",
        "flce": "ae47958e39568874e3b21419130582a271f2a903"}
TARGETS = {
    "tvd": [("ops/tvd.py", ["_tv_distance_kernel", "tv_distance_forward_triton", "tvd_backward_triton", "backward"])],
    "ce": [("ops/cross_entropy.py", ["liger_cross_entropy_kernel", "cross_entropy_forward", "cross_entropy_backward", "backward"])],
    "flce": [("ops/fused_linear_cross_entropy.py", ["fused_linear_cross_entropy_forward", "fused_linear_cross_entropy_backward", "backward"]),
             ("ops/utils.py", ["element_mul_kernel"])],
}
ROR = {">": ">=", ">=": ">", "<": "<=", "<=": "<", "==": "!=", "!=": "=="}
AOR = {"+": "-", "-": "+", "*": "/", "/": "*", "+=": "-=", "-=": "+=", "*=": "/=", "/=": "*="}
SKIP_WORDS = ("num_warps", "BLOCK_SIZE", "next_power_of_2", "MAX_FUSED_SIZE", "assert", "raise ", "warnings.warn",
              "num_stages", "grid", "triton.cdiv", "chunk_size", "inc_factor", "num_chunks", "print(")


def body_lines(src: str, names):
    m = ast.parse(src)
    lines = set()
    for n in ast.walk(m):
        if isinstance(n, ast.FunctionDef) and n.name in names:
            first = n.body[0]
            start = first.lineno
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):  # docstring
                start = first.end_lineno + 1
            lines.update(range(start, n.end_lineno + 1))
    return lines


def candidates(kernel):
    out = []
    for rel, names in TARGETS[kernel]:
        path = ROOT / "work" / "trees" / BASE[kernel] / "src" / "liger_kernel" / rel
        src = path.read_text()
        src_lines = src.splitlines(keepends=True)
        allowed = body_lines(src, names)
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            (r, c), (r2, c2) = tok.start, tok.end
            if r not in allowed or r != r2:
                continue
            line = src_lines[r - 1]
            if any(w in line for w in SKIP_WORDS) or line.lstrip().startswith(("def ", "@", "#", "return")) and tok.type == tokenize.NUMBER:
                continue
            new = None
            if tok.type == tokenize.OP and tok.string in ROR:
                new, op = ROR[tok.string], "ROR"
            elif tok.type == tokenize.OP and tok.string in AOR:
                # skip unary minus in keyword defaults like other=-float("inf") and slice/stride syntax is kept
                new, op = AOR[tok.string], "AOR"
            elif tok.type == tokenize.NUMBER:
                try:
                    v = float(tok.string.rstrip("jJ"))
                except ValueError:
                    continue
                new, op = ("1" if v == 0 else "0"), "CRP"
            if new is None:
                continue
            mutated = line[:c] + new + line[c2:]
            msrc = "".join(src_lines[: r - 1]) + mutated + "".join(src_lines[r:])
            try:
                compile(msrc, str(path), "exec")
            except SyntaxError:
                continue
            out.append({"kernel": kernel, "base_commit": BASE[kernel], "file": f"src/liger_kernel/{rel}", "line": r,
                        "col": c, "operator": op, "from": tok.string, "to": new,
                        "original_line": line.rstrip("\n"), "mutated_line": mutated.rstrip("\n")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-kernel", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(ROOT / "harness_only" / "mutants" / "candidates.json"))
    ap.add_argument("--exclude", default=None, help="an earlier candidates file: its mutants are not drawn again")
    ap.add_argument("--id-offset", type=int, default=0, help="first mutant number (ids stay unique across batches)")
    ap.add_argument("--kernels", default=None, help="comma-separated per-kernel sample sizes, e.g. tvd=0,ce=24,flce=40")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    key = lambda d: (d["kernel"], d["file"], d["line"], d["col"], d["to"])  # noqa: E731
    excl = {key(d) for d in json.loads(Path(a.exclude).read_text())["sampled"]} if a.exclude else set()
    sizes = dict(kv.split("=") for kv in a.kernels.split(",")) if a.kernels else {}
    allc, chosen = {}, []
    for k in TARGETS:
        cs = [d for d in candidates(k) if key(d) not in excl]
        allc[k] = len(cs)
        n = int(sizes.get(k, a.per_kernel))
        pick = rng.sample(cs, min(n, len(cs)))
        chosen += sorted(pick, key=lambda d: (d["file"], d["line"], d["col"]))
    for i, d in enumerate(chosen):
        d["mutant_id"] = f"mut{i + a.id_offset:02d}{d['kernel']}"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"seed": a.seed, "n_candidates": allc, "sampled": chosen}, indent=1) + "\n")
    print(json.dumps(allc), len(chosen))
    for d in chosen:
        print(d["mutant_id"], d["file"].split("/")[-1], d["line"], d["operator"], repr(d["from"]), "->", repr(d["to"]), "|", d["original_line"].strip()[:90])


if __name__ == "__main__":
    main()
