#pragma once

#include "bpftime-verifier.hpp"
#include "ebpf_vm_isa.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace bpftime::verifier::gpu
{

enum class Uniformity { UNKNOWN = 0, UNIFORM, VARYING };
enum class PointerRegion { NONE = 0, UNKNOWN, STACK, MAP_VALUE };

struct PointerProvenance {
	PointerRegion region = PointerRegion::NONE;
	std::optional<int32_t> constant_offset{};
	Uniformity offset_uniformity = Uniformity::UNKNOWN;
	Uniformity pointee_uniformity = Uniformity::UNKNOWN;
	bool may_target_shared_map = false;

	bool operator==(const PointerProvenance &) const = default;
};

struct UniformityState {
	std::array<Uniformity, 11> regs{};
	std::array<PointerProvenance, 11> pointers{};
	std::array<std::optional<int32_t>, 11> map_fds{};
	std::array<Uniformity, 512> stack_bytes{};
	std::map<int32_t, PointerProvenance> stack_pointer_slots{};

	bool operator==(const UniformityState &) const = default;
};

struct UniformityAnalysisResult {
	bool success = false;
	std::string error_message;
	std::vector<UniformityState> states;
	std::vector<bool> reachable;
};

inline bool is_lddw_continuation(const ebpf_inst *insns, size_t pc)
{
	return pc > 0 && insns[pc - 1].opcode == INST_OP_LDDW_IMM;
}

inline bool is_conditional_jump(const ebpf_inst &insn)
{
	const uint8_t cls = insn.opcode & INST_CLS_MASK;
	return (cls == INST_CLS_JMP || cls == INST_CLS_JMP32) &&
	       insn.opcode != INST_OP_CALL && insn.opcode != INST_OP_EXIT &&
	       insn.opcode != INST_OP_JA;
}

inline bool is_atomic(const ebpf_inst &insn)
{
	return (insn.opcode & INST_CLS_MASK) == INST_CLS_STX &&
	       (insn.opcode & INST_MODE_MASK) == (INST_XADD << 5);
}

Uniformity join_uniformity(Uniformity lhs, Uniformity rhs);
Uniformity query_stack_uniformity(const UniformityState &state,
				  int32_t start_offset, size_t width);
Uniformity query_pointer_uniformity(const UniformityState &state, uint8_t reg,
				    size_t width);
size_t infer_pointer_access_width(const UniformityState &state, uint8_t reg);
Uniformity query_map_arg_uniformity(
	const UniformityState &state,
	const std::map<int, BpftimeMapDescriptor> &maps,
	std::optional<int32_t> map_fd, uint8_t reg, bool use_value_size = false);
UniformityAnalysisResult
analyze_uniformity(const ebpf_inst *instructions, size_t num_instructions,
		   const std::map<int, BpftimeMapDescriptor> &maps);

} // namespace bpftime::verifier::gpu
