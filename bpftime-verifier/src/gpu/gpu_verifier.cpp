#include "gpu_verifier.hpp"

#include "asm_unmarshal.hpp"
#include "crab_verifier.hpp"
#include "ebpf_vm_isa.hpp"
#include "gpu_platform.hpp"
#include "simt_safety_check.hpp"
#include "spec_type_descriptors.hpp"
#include "uniformity_analysis.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <sstream>
#include <type_traits>
#include <variant>

namespace bpftime::verifier::gpu
{
namespace
{

ebpf_verifier_options_t gpu_verifier_options = [] {
	ebpf_verifier_options_t o{};
	o.check_termination = o.assume_assertions = o.print_failures = true;
	o.no_simplify = o.print_line_info = true;
	return o;
}();

bool has_outparams(int32_t id)
{
	const auto *h = find_gpu_helper_prototype(id);
	return h && std::any_of(h->semantic_argument_types.begin(),
				h->semantic_argument_types.end(), [](auto s) {
					return s == GpuHelperArgumentSemantics::
							    PTR_TO_U64_OUT;
				});
}

void model_prevail_outparams(InstructionSeq &instructions)
{
	for (auto &labeled : instructions) {
		auto *call = std::get_if<Call>(&std::get<1>(labeled));
		const auto *h = call ? find_gpu_helper_prototype(call->func) :
				       nullptr;
		if (!h)
			continue;
		for (size_t i = 0; i < h->semantic_argument_types.size(); ++i)
			if (h->semantic_argument_types[i] ==
			    GpuHelperArgumentSemantics::PTR_TO_U64_OUT)
				call->pairs.push_back(
					{ ArgPair::Kind::PTR_TO_WRITABLE_MEM,
					  Reg{ static_cast<uint8_t>(i + 1) },
					  Reg{ 0 }, false });
	}
}

std::vector<ebpf_inst> build_prevail_shadow_program(const ebpf_inst *insns,
						    size_t count)
{
	std::vector<size_t> entry(count + 1, 0);
	for (size_t pc = 0; pc < count; ++pc)
		entry[pc + 1] = entry[pc] +
				(insns[pc].opcode == INST_OP_CALL &&
						 has_outparams(insns[pc].imm) ?
					 2 :
					 1);
	if (entry.back() == count)
		return std::vector<ebpf_inst>(insns, insns + count);

	std::vector<ebpf_inst> shadow;
	shadow.reserve(entry.back());
	for (size_t pc = 0; pc < count; ++pc) {
		if (entry[pc + 1] - entry[pc] > 1)
			// Helper overwrites R0, so R0 carries the 8-byte out width.
			shadow.push_back({ INST_CLS_ALU64 | INST_SRC_IMM |
						   INST_ALU_OP_MOV,
					   0, 0, 0, sizeof(uint64_t) });
		ebpf_inst insn = insns[pc];
		if (insn.opcode == INST_OP_JA || is_conditional_jump(insn)) {
			const int64_t target =
				static_cast<int64_t>(pc) + 1 + insn.offset;
			if (target < 0 || target > static_cast<int64_t>(count))
				throw std::runtime_error(
					"Invalid jump target while building PREVAIL shadow program");
			const int64_t off =
				static_cast<int64_t>(
					entry[static_cast<size_t>(target)]) -
				static_cast<int64_t>(entry[pc + 1]);
			if (off < std::numeric_limits<int16_t>::min() ||
			    off > std::numeric_limits<int16_t>::max())
				throw std::runtime_error(
					"PREVAIL shadow jump offset overflow");
			insn.offset = static_cast<int16_t>(off);
		}
		shadow.push_back(insn);
	}
	return shadow;
}

std::optional<std::string>
run_prevail(const ebpf_inst *insns, size_t count,
	    const std::string &section_name,
	    const std::map<int, BpftimeMapDescriptor> &maps)
{
	ebpf_verifier_stats_t stats{};
	try {
		std::vector<EbpfMapDescriptor> pmaps;
		pmaps.reserve(maps.size());
		for (const auto &[fd, m] : maps) {
			(void)fd;
			pmaps.push_back({ m.original_fd, m.type, m.key_size,
					  m.value_size, m.max_entries,
					  m.inner_map_fd });
		}
		raw_program program{
			"BPFTIME_GPU_VERIFIER",
			section_name,
			build_prevail_shadow_program(insns, count),
			{ &gpu_platform_spec, std::move(pmaps),
			  gpu_platform_spec.get_program_type(section_name, "") },
		};
		std::vector<std::vector<std::string>> notes;
		auto unmarshaled = unmarshal(program, notes);
		if (auto *err = std::get_if<std::string>(&unmarshaled))
			return *err;
		auto seq = std::get<InstructionSeq>(std::move(unmarshaled));
		model_prevail_outparams(seq);

		std::ostringstream msg;
		if (!ebpf_verify_program(msg, seq, program.info,
					 &gpu_verifier_options, &stats))
			return msg.str();
	} catch (const std::exception &ex) {
		return ex.what();
	} catch (...) {
		return "unknown PREVAIL exception";
	}
	return std::nullopt;
}

} // namespace

std::optional<std::string>
verify_gpu_program(const void *raw_instructions, size_t num_instructions,
		   const std::string &section_name,
		   const std::map<int, BpftimeMapDescriptor> &maps)
{
	static_assert(sizeof(ebpf_inst) == sizeof(uint64_t));
	static_assert(std::is_trivially_copyable_v<ebpf_inst>);
	try {
		if (num_instructions == 0)
			return "empty instruction stream";
		if (!raw_instructions)
			return "null instruction stream";

		std::vector<ebpf_inst> insns;
		if (num_instructions > insns.max_size())
			return "instruction count exceeds verifier capacity";
		insns.resize(num_instructions);
		std::memcpy(insns.data(), raw_instructions,
			    num_instructions * sizeof(ebpf_inst));

		for (const auto &[fd, map] : maps) {
			(void)fd;
			if (map.type >= 1500 && map.type < 1600 &&
			    !try_get_gpu_map_type(map.type))
				return "unsupported GPU map type " +
				       std::to_string(map.type);
		}
		if (auto err = run_prevail(insns.data(), insns.size(),
					   section_name, maps))
			return err;
		const auto uniformity =
			analyze_uniformity(insns.data(), insns.size(), maps);
		if (!uniformity.success)
			return uniformity.error_message;
		const auto simt = check_simt_safety(insns.data(), insns.size(),
						    uniformity, maps);
		return simt.passed ? std::nullopt :
				     std::optional<std::string>{ simt.summary() };
	} catch (const std::exception &ex) {
		return "GPU verifier exception: " + std::string(ex.what());
	} catch (...) {
		return "unknown GPU verifier exception";
	}
}

} // namespace bpftime::verifier::gpu
