# OpenTelemetry eBPF Profiler on bpftime (Rootless Userspace)

Run the unmodified upstream [OpenTelemetry eBPF profiler](https://github.com/open-telemetry/opentelemetry-ebpf-profiler) at pinned release tag **`v0.0.202632`** in Linux userspace on `bpftime`, as an unprivileged user requiring zero kernel eBPF capabilities.

This example verifies two rootless workflows in CI:

- **On-CPU sampling (`--mode cpu`)**: profiles native C (DWARF unwinding) and Python 3 processes out-of-process with zero `LD_PRELOAD` on targets.
- **Userspace uprobe profiling (`--mode probe`)**: attaches `malloc`/`free` uprobes to a target process through `libbpftime-agent.so` and exports full call stacks.

## Architecture

```mermaid
flowchart LR
    subgraph Collector["otelcol-ebpf-profiler (v0.0.202632)"]
        Go["Go collector"]
        SS["libbpftime-syscall-server.so<br/>(BPFTIME_GO_SECCOMP=1)"]
        Go -- "bpf(2) / perf_event_open(2)<br/>via seccomp USER_NOTIF" --> SS
    end

    SS -- "CPU mode: per-thread perf_event_open<br/>(exclude_kernel=1)" --> CpuTarget["C & Python targets<br/>(zero LD_PRELOAD)"]
    SS -- "Probe mode: maps & links" --> SHM["Shared Memory"]
    SHM --> Agent["libbpftime-agent.so"]
    Agent --> ProbeTarget["C victim (malloc/free)"]
```

With `BPFTIME_GO_SECCOMP=1`, `libbpftime-syscall-server.so` installs a seccomp `USER_NOTIF` filter at startup to emulate the Go collector's raw `bpf(2)` and `perf_event_open(2)` syscalls. In CPU mode, the server opens unprivileged per-thread software `perf_event` rings (`exclude_kernel=1`) on same-UID targets and executes the profiler's eBPF unwinder in userspace. In probe mode, `libbpftime-agent.so` attaches published uprobes inside the target via Frida.

## Build (Pinned Tag `v0.0.202632`)

This example pins official release tag **`v0.0.202632`** (`af6a487f9f0f`) so upgrades move deliberately between stable releases.

### 1. Build `bpftime` runtime libraries

Run from the repository root (the uBPF interpreter is sufficient):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DBPFTIME_LLVM_JIT=OFF -DBPFTIME_ENABLE_CUDA_ATTACH=OFF -DBPFTIME_BUILD_WITH_LIBBPF=ON
cmake --build build --target bpftime-agent bpftime-syscall-server bpftime_text_segment_transformer -j"$(nproc)"
```

### 2. Build the dynamic upstream collector

Requires Go 1.25+ and Clang/LLVM 17 (`clang-17`, `llc-17`, `llvm-link-17`, `llvm-strip-17`). Building with `CGO_ENABLED=1` and `-linkmode=external` emits a dynamic ELF (`PT_INTERP`) so `LD_PRELOAD` runs on the unmodified upstream source:

```sh
git clone --depth 1 --branch v0.0.202632 \
  https://github.com/open-telemetry/opentelemetry-ebpf-profiler.git
cd opentelemetry-ebpf-profiler
make ebpf generate-collector
cd cmd/otelcol-ebpf-profiler
CGO_ENABLED=1 go build -tags "osusergo,netgo" \
  -ldflags "-linkmode=external" -o ../../otelcol-ebpf-profiler-dyn
readelf -l ../../otelcol-ebpf-profiler-dyn | grep INTERP
```

## Quick Start

Run from `example/otel-ebpf-profiler/`:

```sh
# Verify both uprobe and out-of-process C + Python CPU sampling
OTEL_COLLECTOR_BIN=/path/to/otelcol-ebpf-profiler-dyn ./scripts/run.sh --mode all

# Run a single mode
OTEL_COLLECTOR_BIN=/path/to/otelcol-ebpf-profiler-dyn ./scripts/run.sh --mode cpu
OTEL_COLLECTOR_BIN=/path/to/otelcol-ebpf-profiler-dyn ./scripts/run.sh --mode probe
```

Both modes run as an unprivileged user and verify exported OpenTelemetry `Profiles` payloads before exiting `0`.

| Mode | Target `LD_PRELOAD` | Config | Verified End-to-End Checks |
| --- | --- | --- | --- |
| `cpu` | None | `config/otelcol-cpu.yaml` | Rootless seccomp active, `Attached tracer program`, exported `Profiles` with `cpu_victim` frames and symbolized Python frames (`py_hot_leaf`–`py_main`) |
| `probe` | `libbpftime-agent.so` | `config/otelcol.yaml` | Rootless seccomp active, `malloc`/`free` uprobe handlers on `libc.so.6`, `Attached probes`, agent attach banner, exported `Profiles` for `victim` |

Logs are saved under `.run-logs/<timestamp>/<mode>/`.

## Requirements & Options

- **System**: Linux (`x86_64` or `aarch64`), unprivileged user. CPU mode requires `kernel.perf_event_paranoid <= 2` for per-thread `exclude_kernel=1` software `perf_event_open`.
  - For out-of-process CPU symbolization of sibling processes (e.g. Python targets under `run.sh --mode cpu`), `kernel.yama.ptrace_scope=0` is required so `process_vm_readv` can inspect non-descendant target processes.
- **Python**: Standard dynamically linked system Python 3 (for example Debian/Ubuntu `/usr/bin/python3` or Conda Python).
- **Overrides**: `MODE` (`probe`, `cpu`, `all`), `BUILD_DIR`, `RUN_SECONDS` (default `12`), `LOG_DIR`, `LIBC_PATH`, `PYTHON_BIN`, and `BPFTIME_SHM_MEMORY_MB` (default `512`).
- **CI**: `.github/workflows/test-otel-ebpf-profiler.yml` builds tag `v0.0.202632` and runs `./scripts/run.sh --mode all` on every relevant change.
