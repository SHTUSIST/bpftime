#include "simt_safety_check.hpp"

#include "gpu_platform.hpp"

#include <sstream>

namespace bpftime::verifier::gpu
{
namespace
{

using U = Uniformity;
using PR = PointerRegion;
using HB = GpuHelperBehavior;

constexpr const char *BRANCH_CHECK = "Warp-Uniform Branch Conditions";
constexpr const char *PROHIBITED_HELPER_CHECK = "Prohibited Helpers";
constexpr const char *ATOMIC_CHECK = "Atomic Operations on Uniform Addresses";
constexpr const char *MAP_KEY_CHECK = "Map Helper Key Uniformity";
constexpr const char *MAP_VALUE_CHECK = "Shared Map Value Uniformity";
constexpr const char *HOST_BRIDGE_CHECK = "Host Bridge Payload Uniformity";

bool is_uniform_operand(const UniformityState &s, uint8_t reg,
			bool allow_const_stack)
{
	if (s.regs[reg] != U::UNIFORM)
		return false;
	const auto &p = s.pointers[reg];
	if (p.region == PR::NONE)
		return true;
	if (p.region == PR::UNKNOWN || p.offset_uniformity != U::UNIFORM)
		return false;
	return p.region != PR::STACK ||
	       (allow_const_stack && p.constant_offset.has_value());
}

bool map_may_be_shared(const UniformityState &s,
		       const std::map<int, BpftimeMapDescriptor> &maps)
{
	if (!s.map_fds[1])
		return true;
	const auto it = maps.find(*s.map_fds[1]);
	return it == maps.end() || !is_per_thread_gpu_map(it->second.type);
}

} // namespace

std::string SimtSafetyResult::summary() const
{
	if (errors.empty())
		return "SIMT safety checks passed";
	std::ostringstream out;
	for (const auto &e : errors)
		out << e.check_name << " at instruction " << e.instruction_index
		    << ": " << e.message << '\n';
	return out.str();
}

SimtSafetyResult
check_simt_safety(const ebpf_inst *insns, size_t count,
		  const UniformityAnalysisResult &uniformity,
		  const std::map<int, BpftimeMapDescriptor> &maps)
{
	SimtSafetyResult result;
	auto fail = [&](size_t pc, const char *check, std::string msg) {
		result.passed = false;
		result.errors.push_back({ pc, check, std::move(msg) });
	};
	if (!uniformity.success) {
		fail(0, "Uniformity Analysis",
		     uniformity.error_message.empty() ?
			     "uniformity analysis failed" :
			     uniformity.error_message);
		return result;
	}

	for (size_t pc = 0; pc < count; ++pc) {
		if (pc >= uniformity.states.size() ||
		    is_lddw_continuation(insns, pc) ||
		    (!uniformity.reachable.empty() &&
		     (pc >= uniformity.reachable.size() ||
		      !uniformity.reachable[pc])))
			continue;

		const auto &insn = insns[pc];
		const auto &st = uniformity.states[pc];

		if (is_conditional_jump(insn) &&
		    (st.regs[insn.dst] != U::UNIFORM ||
		     ((insn.opcode & INST_SRC_REG) != 0 &&
		      st.regs[insn.src] != U::UNIFORM)))
			fail(pc, BRANCH_CHECK, "branch predicate is lane-varying");

		if (is_atomic(insn) && !is_uniform_operand(st, insn.dst, true))
			fail(pc, ATOMIC_CHECK,
			     "atomic target address is not warp-uniform");

		if ((insn.opcode & INST_CLS_MASK) == INST_CLS_STX &&
		    !is_atomic(insn) &&
		    st.pointers[insn.dst].may_target_shared_map &&
		    st.regs[insn.src] != U::UNIFORM)
			fail(pc, MAP_VALUE_CHECK,
			     "shared map store value is lane-varying");

		if (insn.opcode != INST_OP_CALL)
			continue;

		const auto h = get_gpu_helper_effects(insn.imm);
		for (size_t i = 0; i < h.semantic_argument_types.size(); ++i)
			if (h.semantic_argument_types[i] ==
				    GpuHelperArgumentSemantics::PTR_TO_U64_OUT &&
			    st.pointers[i + 1].may_target_shared_map &&
			    h.return_uniformity == GpuHelperUniformity::VARYING)
				fail(pc, MAP_VALUE_CHECK,
				     "shared map helper output is lane-varying");

		if (h.effect_class == GpuHelperEffectClass::PROHIBITED)
			fail(pc, PROHIBITED_HELPER_CHECK,
			     std::string("helper ") + h.name +
				     " is prohibited in SIMT mode");

		const auto b = h.behavior;
		if ((b == HB::MAP_LOOKUP || b == HB::MAP_UPDATE ||
		     b == HB::MAP_DELETE) &&
		    query_map_arg_uniformity(st, maps, st.map_fds[1], 2) !=
			    U::UNIFORM)
			fail(pc, MAP_KEY_CHECK, "map key bytes are lane-varying");

		if (b == HB::MAP_UPDATE) {
			if (!is_uniform_operand(st, 4, false))
				fail(pc, MAP_KEY_CHECK,
				     "map update flags are lane-varying");
			if (map_may_be_shared(st, maps) &&
			    query_map_arg_uniformity(st, maps, st.map_fds[1], 3,
						     true) != U::UNIFORM)
				fail(pc, MAP_VALUE_CHECK,
				     "shared map update value is lane-varying");
		}

		if (insn.imm == 6 &&
		    (query_map_arg_uniformity(st, maps, std::nullopt, 1) !=
			     U::UNIFORM ||
		     !is_uniform_operand(st, 2, false) ||
		     !is_uniform_operand(st, 3, false) ||
		     !is_uniform_operand(st, 4, false) ||
		     !is_uniform_operand(st, 5, false)))
			fail(pc, HOST_BRIDGE_CHECK,
			     "trace_printk payload is lane-varying");
	}
	return result;
}

} // namespace bpftime::verifier::gpu
