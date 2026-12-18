#!/usr/bin/env python3
"""Run the kernel's verifier selftests that check a return value on bpftime.

Reads __retval(N) / __failure / __auxiliary BTF decl tags from verifier_*.o
(compiling them first when --kernel-src is given), runs each runnable program
in its own process under LD_PRELOAD=libbpftime-syscall-server.so via
BPF_PROG_TEST_RUN on 64 zero bytes, and writes a JSON report and Markdown summary.
"""
import argparse
import collections
import contextlib
import ctypes
import glob
import json
import os
import subprocess
import sys

TAG_PFX = "comment:"
POINTER_VALUE = 0xCAFE4A
NAMED_RETVALS = {"INT_MIN": -(2**31), "POINTER_VALUE": POINTER_VALUE, "TEST_DATA_LEN": 64}
BTF_KIND_FUNC, BTF_KIND_DECL_TAG = 12, 17


class BtfType(ctypes.Structure):
    _fields_ = [("name_off", ctypes.c_uint32), ("info", ctypes.c_uint32), ("type", ctypes.c_uint32)]


class TestRunOpts(ctypes.Structure):
    _fields_ = [
        ("sz", ctypes.c_size_t), ("data_in", ctypes.c_void_p), ("data_out", ctypes.c_void_p),
        ("data_size_in", ctypes.c_uint32), ("data_size_out", ctypes.c_uint32),
        ("ctx_in", ctypes.c_void_p), ("ctx_out", ctypes.c_void_p),
        ("ctx_size_in", ctypes.c_uint32), ("ctx_size_out", ctypes.c_uint32),
        ("retval", ctypes.c_uint32), ("repeat", ctypes.c_int), ("duration", ctypes.c_uint32),
        ("flags", ctypes.c_uint32), ("cpu", ctypes.c_uint32), ("batch_size", ctypes.c_uint32),
    ]


def load_libbpf(path):
    lib = ctypes.CDLL(path, use_errno=True)
    p, u32, s, i = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_int
    for name, res, args in [
        ("btf__parse_elf", p, [s, p]), ("btf__type_cnt", u32, [p]),
        ("btf__type_by_id", ctypes.POINTER(BtfType), [p, u32]), ("btf__name_by_offset", s, [p, u32]),
        ("btf__free", None, [p]), ("bpf_object__open_file", p, [s, p]),
        ("bpf_object__next_program", p, [p, p]), ("bpf_object__load", i, [p]),
        ("bpf_object__close", None, [p]), ("bpf_program__name", s, [p]),
        ("bpf_program__set_autoload", i, [p, ctypes.c_bool]), ("bpf_program__fd", i, [p]),
        ("bpf_prog_test_run_opts", i, [i, ctypes.POINTER(TestRunOpts)]), ("libbpf_set_print", p, [p]),
    ]:
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    lib.libbpf_set_print(None)
    return lib


def read_specs(lib, obj_path):
    """Return {function name: [tag, ...]} from the object's BTF decl tags."""
    btf = lib.btf__parse_elf(obj_path.encode(), None)
    if not btf:
        raise RuntimeError(f"no BTF in {obj_path}")
    tags = {}
    try:
        for i in range(1, lib.btf__type_cnt(btf)):
            t = lib.btf__type_by_id(btf, i).contents
            if (t.info >> 24) & 0x1F != BTF_KIND_DECL_TAG:
                continue
            target = lib.btf__type_by_id(btf, t.type).contents
            if (target.info >> 24) & 0x1F != BTF_KIND_FUNC:
                continue
            value = lib.btf__name_by_offset(btf, t.name_off).decode()
            if value.startswith(TAG_PFX):
                func = lib.btf__name_by_offset(btf, target.name_off).decode()
                tags.setdefault(func, []).append(value[len(TAG_PFX):])
    finally:
        lib.btf__free(btf)
    return tags


def runnable_tests(tags):
    """Programs test_progs would execute: a __retval and no __failure."""
    tests, aux = [], []
    for func, func_tags in sorted(tags.items()):
        if "test_auxiliary" in func_tags:
            aux.append(func)
        elif "test_expect_failure" not in func_tags:
            retvals = [t.split("=", 1)[1] for t in func_tags if t.startswith("test_retval=")]
            if retvals:
                tests.append((func, retvals[0]))
    return tests, aux


def run_test(lib, obj_path, func, retval_text, aux):
    """Load one test program (plus auxiliary ones) and run it via BPF_PROG_TEST_RUN."""
    entry = {"object": os.path.basename(obj_path), "test": func, "expected": retval_text}
    try:
        expected = NAMED_RETVALS.get(retval_text)
        if expected is None:
            expected = int(retval_text, 0)
    except ValueError:
        return {**entry, "status": "skipped", "detail": "unparsed __retval"}
    obj = lib.bpf_object__open_file(obj_path.encode(), None)
    if not obj:
        return {**entry, "status": "error", "detail": "open failed"}
    try:
        target, prog = None, lib.bpf_object__next_program(obj, None)
        while prog:
            name = lib.bpf_program__name(prog).decode()
            lib.bpf_program__set_autoload(prog, name == func or name in aux)
            if name == func:
                target = prog
            prog = lib.bpf_object__next_program(obj, prog)
        if not target:
            return {**entry, "status": "error", "detail": "program not found"}
        if lib.bpf_object__load(obj) != 0:
            return {**entry, "status": "error", "detail": f"load failed: errno {ctypes.get_errno()}"}
        data_in, data_out = (ctypes.c_uint8 * 64)(), (ctypes.c_uint8 * 256)()
        opts = TestRunOpts(
            sz=ctypes.sizeof(TestRunOpts), data_in=ctypes.addressof(data_in),
            data_out=ctypes.addressof(data_out), data_size_in=64, data_size_out=256, repeat=1,
        )
        if lib.bpf_prog_test_run_opts(lib.bpf_program__fd(target), ctypes.byref(opts)) != 0:
            return {**entry, "status": "error", "detail": f"test run failed: errno {ctypes.get_errno()}"}
        got = ctypes.c_int32(opts.retval).value
        entry["got"] = got
        if got == ctypes.c_int32(expected).value or expected == POINTER_VALUE:
            entry["status"] = "pass"
        else:
            entry.update(status="fail", detail=f"retval {got}, expected {retval_text}")
        return entry
    finally:
        lib.bpf_object__close(obj)


def build_objects(args):
    """Compile progs/verifier_*.c as the selftests Makefile does."""
    selftests = os.path.join(args.kernel_src, "tools/testing/selftests/bpf")
    os.makedirs(args.objects, exist_ok=True)
    arch = os.uname().machine
    target_arch = {"x86_64": "x86", "aarch64": "arm64"}.get(arch, arch)
    flags = [
        "-g", "-O2", "--target=bpf", "-mcpu=v3", "-D__TARGET_ARCH_" + target_arch,
        "-I", os.path.join(args.kernel_src, "tools/include/uapi"),
        "-I", args.libbpf_include, "-I", selftests,
        "-I", os.path.join(selftests, "progs"), "-I", f"/usr/include/{arch}-linux-gnu",
    ]
    not_built = []
    for src in sorted(glob.glob(os.path.join(selftests, "progs/verifier_*.c"))):
        name = os.path.basename(src)[:-2]
        proc = subprocess.run(
            [args.clang] + flags + ["-c", src, "-o", os.path.join(args.objects, name + ".o")],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            err = [l for l in proc.stderr.splitlines() if "error:" in l]
            detail = (err or ["clang failed"])[0].split("error:", 1)[-1].strip()[:120]
            not_built.append({"object": name + ".o", "test": "-", "status": "not built", "detail": detail})
    return not_built


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--objects", required=True, help="directory with compiled verifier_*.o objects")
    p.add_argument("--kernel-src", help="kernel tree to compile them from")
    p.add_argument("--libbpf-include", help="directory holding bpf/bpf_helpers.h (with --kernel-src)")
    p.add_argument("--clang", default="clang")
    p.add_argument("--libbpf", required=True, help="libbpf.so to load with")
    p.add_argument("--syscall-server", required=True, help="libbpftime-syscall-server.so")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--output", default="kernel-verifier-tests.json")
    p.add_argument("--run-object", help=argparse.SUPPRESS)
    p.add_argument("--run-test", help=argparse.SUPPRESS)
    args = p.parse_args()

    lib = load_libbpf(args.libbpf)
    if args.run_object:
        tests, aux = runnable_tests(read_specs(lib, args.run_object))
        json.dump(run_test(lib, args.run_object, args.run_test, dict(tests)[args.run_test], aux), sys.stdout)
        return 0

    results = build_objects(args) if args.kernel_src else []
    shm = f"bpftime_verifier_{os.getpid()}"
    child_env = dict(
        os.environ,
        LD_PRELOAD=os.path.abspath(args.syscall_server),
        BPFTIME_GLOBAL_SHM_NAME=shm,
        BPFTIME_LOG_OUTPUT=os.environ.get("BPFTIME_LOG_OUTPUT", "/dev/null"),
    )
    base_cmd = [
        sys.executable, os.path.abspath(__file__), "--objects", args.objects,
        "--libbpf", args.libbpf, "--syscall-server", args.syscall_server,
    ]
    for obj in sorted(glob.glob(os.path.join(args.objects, "verifier_*.o"))):
        name = os.path.basename(obj)
        tests, _ = runnable_tests(read_specs(lib, obj))
        counts = collections.Counter()
        for func, retval_text in tests:
            # Every test gets its own process and shared-memory segment so a crash isolates to itself.
            try:
                proc = subprocess.run(
                    base_cmd + ["--run-object", obj, "--run-test", func],
                    env=child_env, capture_output=True, text=True, timeout=args.timeout,
                )
                out, status = proc.stdout, proc.returncode
            except subprocess.TimeoutExpired:
                out, status = "", "timeout"
            finally:
                # A missing segment means the child never created one.
                with contextlib.suppress(FileNotFoundError):
                    os.remove("/dev/shm/" + shm)
            try:
                entry = json.loads(out)
            except ValueError:
                entry = {"object": name, "test": func, "expected": retval_text,
                         "status": "crash", "detail": f"child {status}"}
            results.append(entry)
            counts[entry["status"]] += 1
        print(name, dict(counts), file=sys.stderr, flush=True)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=1)

    totals = collections.Counter(r["status"] for r in results)
    lines = ["### Kernel verifier selftests on bpftime", "", "| status | tests |", "| --- | ---: |"]
    lines += [f"| {k} | {v} |" for k, v in sorted(totals.items())]
    bad = [r for r in results if r["status"] != "pass"]
    if bad:
        lines += ["", "<details><summary>Tests that did not pass</summary>", "",
                  "| object | test | status | detail |", "| --- | --- | --- | --- |"]
        lines += [f"| {r['object']} | {r['test']} | {r['status']} | {r.get('detail', '')} |" for r in bad]
        lines += ["", "</details>"]
    text = "\n".join(lines) + "\n"
    print(text)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write(text)
    # Fail only when nothing passed: the suite reports semantics gaps in each run's summary.
    return 0 if totals["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
