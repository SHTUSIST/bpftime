#!/usr/bin/env bash
# SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
# Runs the unmodified upstream OpenTelemetry eBPF profiler (pinned tag v0.0.202632)
# in rootless pure-userspace mode via seccomp USER_NOTIF:
#   - probe mode: attaches malloc/free uprobes to a C victim via libbpftime-agent.so
#   - cpu mode:   runs default out-of-process On-CPU sampling against C and Python
#                 targets with zero LD_PRELOAD on the targets
#   - all mode:   runs both probe and cpu modes sequentially

set -euo pipefail

OTEL_PROFILER_TAG="v0.0.202632"
MODE="${MODE:-probe}"
RUN_SECONDS="${RUN_SECONDS:-12}"

while [[ $# -gt 0 ]]; do
	case "$1" in
		--mode)
			[[ $# -ge 2 ]] || { echo "missing argument for --mode" >&2; exit 2; }
			MODE="$2"
			shift 2
			;;
		--mode=*)
			MODE="${1#--mode=}"
			shift
			;;
		-h|--help)
			cat <<EOF
Usage: OTEL_COLLECTOR_BIN=/path/to/otelcol-ebpf-profiler-dyn $0 [--mode probe|cpu|all]

Pinned upstream OpenTelemetry eBPF profiler tag: ${OTEL_PROFILER_TAG}
Environment overrides: MODE (default: probe), RUN_SECONDS (default: 12),
BUILD_DIR, LOG_DIR, LIBC_PATH, PYTHON_BIN, BPFTIME_SHM_MEMORY_MB.
EOF
			exit 0
			;;
		*)
			echo "unknown argument: $1" >&2
			exit 2
			;;
	esac
done

case "${MODE}" in
	probe|cpu|all) ;;
	*)
		echo "unsupported mode '${MODE}' (expected: probe, cpu, or all)" >&2
		exit 2
		;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${BPFTIME_REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}/build}"
SERVER_SO="${BUILD_DIR}/runtime/syscall-server/libbpftime-syscall-server.so"
AGENT_SO="${BUILD_DIR}/runtime/agent/libbpftime-agent.so"
COLLECTOR="${OTEL_COLLECTOR_BIN:-}"
PROBE_CONFIG="${EXAMPLE_DIR}/config/otelcol.yaml"
CPU_CONFIG="${EXAMPLE_DIR}/config/otelcol-cpu.yaml"
VICTIM="${EXAMPLE_DIR}/victim"
CPU_VICTIM="${EXAMPLE_DIR}/cpu_victim"
CPU_PY_VICTIM="${EXAMPLE_DIR}/victim-src/cpu_victim.py"
LOG_ROOT="${LOG_DIR:-${EXAMPLE_DIR}/.run-logs/$(date +%Y%m%d-%H%M%S)}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
	PYTHON_CMD="${PYTHON_BIN}"
elif [[ -x /usr/bin/python3 ]]; then
	PYTHON_CMD="/usr/bin/python3"
else
	PYTHON_CMD="$(command -v python3 || true)"
fi

[[ -x "${COLLECTOR}" ]] || {
	echo "set OTEL_COLLECTOR_BIN to the dynamic otelcol-ebpf-profiler executable built from tag ${OTEL_PROFILER_TAG}" >&2
	exit 1
}

for f in "${SERVER_SO}" "${AGENT_SO}" "${PROBE_CONFIG}" "${CPU_CONFIG}"; do
	[[ -e "${f}" ]] || { echo "required build artifact not found: ${f}" >&2; exit 1; }
done

LD_PATH="${BUILD_DIR}/runtime/syscall-server:${BUILD_DIR}/runtime/agent:${BUILD_DIR}/attach/text_segment_transformer${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# Locate the victim glibc: LIBC_PATH override, then ldd, then per-arch paths.
detect_libc() {
	[[ -n "${LIBC_PATH:-}" && -e "${LIBC_PATH}" ]] && { echo "${LIBC_PATH}"; return; }
	local p
	p="$(ldd "${VICTIM}" 2>/dev/null | awk '/libc\.so\.6 =>/{print $3; exit}')"
	[[ -n "${p}" && -e "${p}" ]] && { echo "${p}"; return; }
	case "$(uname -m)" in
		x86_64 | amd64) set -- /lib/x86_64-linux-gnu/libc.so.6 /usr/lib64/libc.so.6 ;;
		aarch64 | arm64) set -- /lib/aarch64-linux-gnu/libc.so.6 /usr/lib/aarch64-linux-gnu/libc.so.6 /usr/lib64/libc.so.6 ;;
		*) set -- /usr/lib64/libc.so.6 /usr/lib/libc.so.6 ;;
	esac
	local c
	for c in "$@"; do [[ -e "${c}" ]] && { echo "${c}"; return; }; done
	return 1
}

ACTIVE_PIDS=()
ACTIVE_SHM=""

cleanup_phase() {
	local pid
	for pid in "${ACTIVE_PIDS[@]:-}"; do
		[[ -n "${pid}" ]] && kill "${pid}" 2>/dev/null || true
	done
	for pid in "${ACTIVE_PIDS[@]:-}"; do
		[[ -n "${pid}" ]] && wait "${pid}" 2>/dev/null || true
		[[ -n "${pid}" ]] && rm -rf "${TMPDIR:-/tmp}"/bpftime-synthetic-fs-"${pid}"-* 2>/dev/null || true
	done
	if [[ -n "${ACTIVE_SHM}" ]]; then
		rm -f "/dev/shm/${ACTIVE_SHM}" "/dev/shm/sem.${ACTIVE_SHM}" "/tmp/bpftime-shm-${ACTIVE_SHM}.lock"
	fi
	ACTIVE_PIDS=()
	ACTIVE_SHM=""
}

on_exit() {
	local status=$?
	trap - EXIT INT TERM
	cleanup_phase
	echo "logs: ${LOG_ROOT}" >&2
	exit "${status}"
}
trap on_exit EXIT INT TERM

run_probe_mode() {
	local log_dir="${LOG_ROOT}/probe"
	local shm_name="bpftime_otel_probe_$$"
	mkdir -p "${log_dir}"
	ACTIVE_SHM="${shm_name}"

	[[ -x "${VICTIM}" ]] || cc -O2 -g -Wall -Wextra "${EXAMPLE_DIR}/victim-src/victim.c" -o "${VICTIM}"
	local libc
	libc="$(detect_libc)" || { echo "could not locate libc.so.6; set LIBC_PATH=/path/to/libc.so.6" >&2; exit 1; }

	echo "mode=probe tag=${OTEL_PROFILER_TAG} libc=${libc} shm=${shm_name} log_dir=${log_dir}" >&2

	BPFTIME_GO_SECCOMP=1 BPFTIME_GLOBAL_SHM_NAME="${shm_name}" \
	BPFTIME_SHM_MEMORY_MB="${BPFTIME_SHM_MEMORY_MB:-512}" BPFTIME_MAX_FD_COUNT=65536 \
	BPFTIME_LOG_OUTPUT="${log_dir}/bpftime-collector.log" SPDLOG_LEVEL=info \
	LD_LIBRARY_PATH="${LD_PATH}" LD_PRELOAD="${SERVER_SO}" \
	OTEL_MALLOC_PROBE="uprobe:${libc}:malloc" OTEL_FREE_PROBE="uprobe:${libc}:free" \
		"${COLLECTOR}" --feature-gates=+service.profilesSupport \
			--set=receivers.profiling.no_kernel_version_check=true \
			--config "${PROBE_CONFIG}" >"${log_dir}/collector.log" 2>&1 &
	local collector_pid=$!
	ACTIVE_PIDS=("${collector_pid}")

	local ready=0
	for ((i = 0; i < 20; i++)); do
		kill -0 "${collector_pid}" 2>/dev/null || {
			tail -n 80 "${log_dir}/collector.log" >&2 || true
			echo "OpenTelemetry collector exited during probe startup" >&2
			exit 1
		}
		if grep -Fq "Using rootless seccomp notification for Go syscalls" "${log_dir}/bpftime-collector.log" 2>/dev/null &&
			[[ "$(grep -Ec 'Created uprobe/uretprobe perf event handler, module name .*libc\.so\.6,' "${log_dir}/bpftime-collector.log" 2>/dev/null || true)" -ge 2 ]] &&
			grep -Fq "Attached probes" "${log_dir}/collector.log" 2>/dev/null; then
			ready=1
			break
		fi
		sleep 1
	done
	[[ "${ready}" -eq 1 ]] || {
		tail -n 60 "${log_dir}/collector.log" >&2 || true
		echo "collector did not publish both probes in rootless seccomp mode before timeout" >&2
		exit 1
	}

	timeout "${RUN_SECONDS}" env BPFTIME_GLOBAL_SHM_NAME="${shm_name}" \
		BPFTIME_SHM_MEMORY_MB="${BPFTIME_SHM_MEMORY_MB:-512}" \
		BPFTIME_LOG_OUTPUT="${log_dir}/bpftime-victim.log" SPDLOG_LEVEL=info \
		LD_LIBRARY_PATH="${LD_PATH}" LD_PRELOAD="${AGENT_SO}" \
		"${VICTIM}" >"${log_dir}/victim.log" 2>&1 &
	local victim_pid=$!
	ACTIVE_PIDS=("${collector_pid}" "${victim_pid}")

	local agent_attached=0
	for ((i = 0; i < 25; i++)); do
		if grep -Eq 'Attach (successfully|finished with)' "${log_dir}"/bpftime-*log* 2>/dev/null; then
			agent_attached=1
			break
		fi
		kill -0 "${victim_pid}" 2>/dev/null || break
		sleep 0.2
	done

	local victim_rc=0
	wait "${victim_pid}" || victim_rc=$?
	[[ "${victim_rc}" -eq 0 || "${victim_rc}" -eq 124 ]] || {
		echo "victim exited with unexpected status ${victim_rc}" >&2
		exit 1
	}
	[[ "${agent_attached}" -eq 1 ]] || grep -Eq 'Attach (successfully|finished with)' "${log_dir}"/bpftime-*log* 2>/dev/null || {
		echo "bpftime agent did not attach inside the victim" >&2
		exit 1
	}
	sleep 6

	kill -0 "${collector_pid}" 2>/dev/null || { echo "collector exited before exporting a probe profile" >&2; exit 1; }
	grep -Fq "Profiles" "${log_dir}/collector.log" && grep -Fq "process.executable.name: Str(victim)" "${log_dir}/collector.log" || {
		tail -n 80 "${log_dir}/collector.log" >&2 || true
		echo "collector did not export a probe profile for victim" >&2
		exit 1
	}
	cleanup_phase
	echo "PASS (probe): bpftime ran OpenTelemetry eBPF profiler ${OTEL_PROFILER_TAG} uprobes and exported a victim profile"
}

run_cpu_mode() {
	local log_dir="${LOG_ROOT}/cpu"
	local shm_name="bpftime_otel_cpu_$$"
	mkdir -p "${log_dir}"
	ACTIVE_SHM="${shm_name}"

	[[ -n "${PYTHON_CMD}" && -x "${PYTHON_CMD}" ]] || {
		echo "python3 is required for cpu mode; set PYTHON_BIN=/path/to/python3" >&2
		exit 1
	}
	[[ -x "${CPU_VICTIM}" ]] || cc -O2 -g -Wall -Wextra "${EXAMPLE_DIR}/victim-src/cpu_victim.c" -o "${CPU_VICTIM}"

	if [[ -r /proc/sys/kernel/perf_event_paranoid ]]; then
		local paranoid
		paranoid="$(cat /proc/sys/kernel/perf_event_paranoid)"
		if [[ "${paranoid}" -gt 2 ]]; then
			echo "kernel.perf_event_paranoid=${paranoid} blocks unprivileged software perf_event_open (requires <= 2)" >&2
			exit 1
		fi
	fi

	echo "mode=cpu tag=${OTEL_PROFILER_TAG} python=${PYTHON_CMD} shm=${shm_name} log_dir=${log_dir}" >&2

	BPFTIME_GO_SECCOMP=1 BPFTIME_GLOBAL_SHM_NAME="${shm_name}" \
	BPFTIME_SHM_MEMORY_MB="${BPFTIME_SHM_MEMORY_MB:-512}" BPFTIME_MAX_FD_COUNT=65536 \
	BPFTIME_LOG_OUTPUT="${log_dir}/bpftime-collector.log" SPDLOG_LEVEL=info \
	LD_LIBRARY_PATH="${LD_PATH}" LD_PRELOAD="${SERVER_SO}" \
		"${COLLECTOR}" --feature-gates=+service.profilesSupport \
			--set=receivers.profiling.no_kernel_version_check=true \
			--config "${CPU_CONFIG}" >"${log_dir}/collector.log" 2>&1 &
	local collector_pid=$!
	ACTIVE_PIDS=("${collector_pid}")

	local ready=0
	for ((i = 0; i < 20; i++)); do
		kill -0 "${collector_pid}" 2>/dev/null || {
			tail -n 80 "${log_dir}/collector.log" >&2 || true
			echo "OpenTelemetry collector exited during cpu startup" >&2
			exit 1
		}
		if grep -Fq "Using rootless seccomp notification for Go syscalls" "${log_dir}/bpftime-collector.log" 2>/dev/null &&
			grep -Fq "Attached tracer program" "${log_dir}/collector.log" 2>/dev/null; then
			ready=1
			break
		fi
		sleep 1
	done
	[[ "${ready}" -eq 1 ]] || {
		tail -n 60 "${log_dir}/collector.log" >&2 || true
		echo "collector did not attach the CPU tracer in rootless seccomp mode before timeout" >&2
		exit 1
	}

	# Pure out-of-process sampling: neither target carries LD_PRELOAD.
	timeout "${RUN_SECONDS}" "${CPU_VICTIM}" >"${log_dir}/cpu-victim.log" 2>&1 &
	local c_pid=$!
	timeout "${RUN_SECONDS}" "${PYTHON_CMD}" "${CPU_PY_VICTIM}" >"${log_dir}/py-victim.log" 2>&1 &
	local py_pid=$!
	ACTIVE_PIDS=("${collector_pid}" "${c_pid}" "${py_pid}")

	local rc=0
	wait "${c_pid}" || rc=$?
	[[ "${rc}" -eq 0 || "${rc}" -eq 124 ]] || { echo "cpu_victim exited with status ${rc}" >&2; exit 1; }
	rc=0
	wait "${py_pid}" || rc=$?
	[[ "${rc}" -eq 0 || "${rc}" -eq 124 ]] || { echo "cpu_victim.py exited with status ${rc}" >&2; exit 1; }
	sleep 6

	kill -0 "${collector_pid}" 2>/dev/null || { echo "collector exited before exporting CPU profiles" >&2; exit 1; }
	grep -Fq "Profiles" "${log_dir}/collector.log" && grep -Fq "process.executable.name: Str(cpu_victim)" "${log_dir}/collector.log" || {
		tail -n 80 "${log_dir}/collector.log" >&2 || true
		echo "collector did not export a CPU profile for cpu_victim" >&2
		exit 1
	}
	grep -Eq "py_hot_leaf|py_mid_compute|py_outer_dispatch|py_main" "${log_dir}/collector.log" || {
		tail -n 80 "${log_dir}/collector.log" >&2 || true
		echo "collector did not symbolize Python frames from cpu_victim.py" >&2
		exit 1
	}
	cleanup_phase
	echo "PASS (cpu): bpftime ran OpenTelemetry eBPF profiler ${OTEL_PROFILER_TAG} out-of-process CPU sampling and exported C + Python stacks"
}

case "${MODE}" in
	probe)
		run_probe_mode
		;;
	cpu)
		run_cpu_mode
		;;
	all)
		run_probe_mode
		run_cpu_mode
		;;
esac
