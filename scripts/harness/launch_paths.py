"""HARNESS-ONLY: which Triton kernels launch when the task's entry point runs on each input spec (forward and, when an
input requires grad, backward with the spec's upstream gradient), on one tree. Run via in_tree.sh with KV_KERNEL and
KV_TASK_DIR=benchmark/kernels/<kernel>:

    scripts/harness/in_tree.sh <sha-prefix> .venv/bin/python scripts/harness/launch_paths.py SPECS.json OUT.json

SPECS.json is a list of input specs (oracle.inputs format). The call is the oracle's own (oracle.grad_compare), so the
kernel sees exactly the inputs, dtypes, layouts and upstream gradients it sees in replay and conformance checks.
A launch is recorded at the grid launch (`fn[grid](...)`) of a @triton.jit function, under the interpreter
(InterpretedFunction.run) or compiled (JITFunction.run); @triton.jit helpers called from inside a kernel are not
launches. OUT.json gets one {"kernels": [...sorted names...], "seconds", "error"?} per spec, in order.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from oracle import build_inputs, diff_args, grad_compare, kernel_name, load_task  # noqa: E402

LAUNCHED: list = []


def _record(cls):
    orig = cls.run

    def run(self, *args, **kwargs):
        fn = getattr(self, "fn", None)
        LAUNCHED.append(f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__name__', type(self).__name__)}")
        return orig(self, *args, **kwargs)

    cls.run = run


def install():
    from triton.runtime.jit import JITFunction
    _record(JITFunction)
    try:
        from triton.runtime.interpreter import InterpretedFunction
        _record(InterpretedFunction)
    except ImportError:
        pass


def main():
    specs = json.loads(Path(sys.argv[1]).read_text())
    install()
    kernel = kernel_name()
    kernel_fn, ref_fn = load_task()
    out = []
    for spec in specs:
        LAUNCHED.clear()
        t0 = time.time()
        rec = {}
        try:
            gc = grad_compare(kernel_fn, ref_fn, build_inputs(spec, diff_args=diff_args(kernel)))
            if gc.get("error"):
                rec["error"] = str(gc["error"])[:300]
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        rec["kernels"] = sorted(set(LAUNCHED))
        rec["seconds"] = round(time.time() - t0, 3)
        out.append(rec)
    Path(sys.argv[2]).write_text(json.dumps(out))
    print(f"RESULT {len(out)} specs, {sum('error' in r for r in out)} errors")


if __name__ == "__main__":
    main()
