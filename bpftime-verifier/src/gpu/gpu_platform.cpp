#include "gpu_platform.hpp"

#include "crab_verifier.hpp"
#include "linux/linux_platform.hpp"
#include "spec_type_descriptors.hpp"

#include <linux/bpf.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace
{

using bpftime::GpuHelperArgumentSemantics;
using bpftime::GpuHelperBehavior;
using bpftime::GpuHelperEffectClass;
using bpftime::GpuHelperPrototype;
using bpftime::GpuHelperUniformity;
using U = GpuHelperUniformity;
using E = GpuHelperEffectClass;
using B = GpuHelperBehavior;
using Arg = std::array<ebpf_argument_type_t, 5>;
using Sem = std::array<GpuHelperArgumentSemantics, 5>;

constexpr ebpf_context_descriptor_t GPU_NO_CONTEXT = { 0, -1, -1, -1 };
constexpr Arg ARGS_NONE{};
constexpr Arg ARGS_MAP_KEY{ EBPF_ARGUMENT_TYPE_PTR_TO_MAP,
			    EBPF_ARGUMENT_TYPE_PTR_TO_MAP_KEY };
constexpr Sem SEM_NONE{};
constexpr Sem SEM_OUT3{ GpuHelperArgumentSemantics::PTR_TO_U64_OUT,
			GpuHelperArgumentSemantics::PTR_TO_U64_OUT,
			GpuHelperArgumentSemantics::PTR_TO_U64_OUT };

struct HelperEntry {
	int32_t id;
	GpuHelperPrototype proto;
};

constexpr std::array<HelperEntry, 17> GPU_HELPERS{ {
	{ 1, { "bpf_map_lookup_elem", EBPF_RETURN_TYPE_PTR_TO_MAP_VALUE_OR_NULL, ARGS_MAP_KEY, U::UNIFORM, SEM_NONE, E::NONE, B::MAP_LOOKUP } },
	{ 2, { "bpf_map_update_elem", EBPF_RETURN_TYPE_INTEGER, { EBPF_ARGUMENT_TYPE_PTR_TO_MAP, EBPF_ARGUMENT_TYPE_PTR_TO_MAP_KEY, EBPF_ARGUMENT_TYPE_PTR_TO_MAP_VALUE, EBPF_ARGUMENT_TYPE_ANYTHING }, U::VARYING, SEM_NONE, E::NONE, B::MAP_UPDATE } },
	{ 3, { "bpf_map_delete_elem", EBPF_RETURN_TYPE_INTEGER, ARGS_MAP_KEY, U::VARYING, SEM_NONE, E::NONE, B::MAP_DELETE } },
	{ 6, { "trace_printk", EBPF_RETURN_TYPE_INTEGER, { EBPF_ARGUMENT_TYPE_PTR_TO_READABLE_MEM, EBPF_ARGUMENT_TYPE_CONST_SIZE }, U::VARYING } },
	{ 14, { "bpf_get_current_pid_tgid", EBPF_RETURN_TYPE_INTEGER, ARGS_NONE, U::UNIFORM } },
	{ 25, { "perf_event_output", EBPF_RETURN_TYPE_INTEGER, { EBPF_ARGUMENT_TYPE_ANYTHING, EBPF_ARGUMENT_TYPE_PTR_TO_MAP, EBPF_ARGUMENT_TYPE_ANYTHING, EBPF_ARGUMENT_TYPE_PTR_TO_READABLE_MEM, EBPF_ARGUMENT_TYPE_CONST_SIZE_OR_ZERO }, U::VARYING } },
	{ 501, { "ebpf_puts", EBPF_RETURN_TYPE_INTEGER, { EBPF_ARGUMENT_TYPE_PTR_TO_READABLE_MEM }, U::UNIFORM, SEM_NONE, E::PROHIBITED } },
	{ 502, { "bpf_get_globaltimer", EBPF_RETURN_TYPE_INTEGER, ARGS_NONE, U::UNIFORM } },
	{ 503, { "bpf_get_block_idx", EBPF_RETURN_TYPE_INTEGER, ARGS_NONE, U::UNIFORM, SEM_OUT3 } },
	{ 504, { "bpf_get_block_dim", EBPF_RETURN_TYPE_INTEGER, ARGS_NONE, U::UNIFORM, SEM_OUT3 } },
	{ 505, { "bpf_get_thread_idx", EBPF_RETURN_TYPE_INTEGER, ARGS_NONE, U::VARYING, SEM_OUT3 } },
	{ 506, { "bpf_gpu_membar", EBPF_RETURN_TYPE_INTEGER, ARGS_NONE, U::UNIFORM, SEM_NONE, E::PROHIBITED } },
	{ 507, { "bpf_cuda_exit", EBPF_RETURN_TYPE_INTEGER_OR_NO_RETURN_IF_SUCCEED, ARGS_NONE, U::UNIFORM } },
	{ 508, { "bpf_get_grid_dim", EBPF_RETURN_TYPE_INTEGER, ARGS_NONE, U::UNIFORM, SEM_OUT3 } },
	{ 509, { "bpf_get_sm_id", EBPF_RETURN_TYPE_INTEGER, ARGS_NONE, U::VARYING } },
	{ 510, { "bpf_get_warp_id", EBPF_RETURN_TYPE_INTEGER, ARGS_NONE, U::UNIFORM } },
	{ 511, { "bpf_get_lane_id", EBPF_RETURN_TYPE_INTEGER, ARGS_NONE, U::VARYING } },
} };

EbpfProgramType gpu_get_program_type(const std::string &sec,
				     const std::string &)
{
	if (!bpftime::is_gpu_section(sec))
		throw std::runtime_error("Unsupported GPU section: " + sec);
	auto t = g_ebpf_platform_linux.get_program_type("kprobe/__gpu__", "");
	t.name = "bpftime_gpu";
	t.context_descriptor = &GPU_NO_CONTEXT;
	return t;
}

EbpfHelperPrototype gpu_get_helper_prototype(int32_t id)
{
	const auto *h = bpftime::find_gpu_helper_prototype(id);
	if (!h)
		throw std::runtime_error("Unusable GPU helper: " +
					 std::to_string(id));
	EbpfHelperPrototype p{ h->name, h->return_type, {}, false, nullptr };
	std::copy(h->prevail_argument_types.begin(),
		  h->prevail_argument_types.end(), p.argument_type);
	return p;
}

bool gpu_is_helper_usable(int32_t id)
{
	return bpftime::find_gpu_helper_prototype(id) != nullptr;
}

EbpfMapDescriptor &gpu_get_map_descriptor(int fd)
{
	for (auto &d : global_program_info->map_descriptors)
		if (d.original_fd == fd)
			return d;
	throw std::runtime_error("Invalid map fd: " + std::to_string(fd));
}

EbpfMapType gpu_get_map_type(uint32_t type)
{
	if (auto m = bpftime::try_get_gpu_map_type(type))
		return *m;
	if (type >= 1500 && type < 1600)
		throw std::runtime_error("Unsupported GPU map type: " +
					 std::to_string(type));
	return g_ebpf_platform_linux.get_map_type(type);
}

void gpu_resolve_inner_maps(std::vector<EbpfMapDescriptor> &maps)
{
	g_ebpf_platform_linux.resolve_inner_map_references(maps);
}

} // namespace

namespace bpftime
{

bool is_gpu_section(std::string_view s)
{
	return s.find("cuda__") != std::string_view::npos ||
	       s.find("__memcapture") != std::string_view::npos;
}

std::optional<EbpfMapType> try_get_gpu_map_type(uint32_t type)
{
	switch (type) {
	case 1501: return g_ebpf_platform_linux.get_map_type(BPF_MAP_TYPE_HASH);
	case 1502: case 1503: case 1504: case 1512: case 1513:
		return g_ebpf_platform_linux.get_map_type(BPF_MAP_TYPE_ARRAY);
	case 1527: return g_ebpf_platform_linux.get_map_type(BPF_MAP_TYPE_RINGBUF);
	default: return std::nullopt;
	}
}

const GpuHelperPrototype *find_gpu_helper_prototype(int32_t id)
{
	for (const auto &e : GPU_HELPERS)
		if (e.id == id)
			return &e.proto;
	return nullptr;
}

GpuHelperPrototype get_gpu_helper_effects(int32_t id)
{
	if (const auto *h = find_gpu_helper_prototype(id))
		return *h;
	throw std::runtime_error("Missing GPU helper effects: " +
				 std::to_string(id));
}

ebpf_platform_t gpu_platform_spec{
	&gpu_get_program_type,
	&gpu_get_helper_prototype,
	&gpu_is_helper_usable,
	g_ebpf_platform_linux.map_record_size,
	g_ebpf_platform_linux.parse_maps_section,
	&gpu_get_map_descriptor,
	&gpu_get_map_type,
	&gpu_resolve_inner_maps,
};

} // namespace bpftime
