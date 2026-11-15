#include "uniformity_analysis.hpp"

#include "gpu_platform.hpp"

#include <algorithm>
#include <deque>
#include <limits>

namespace bpftime::verifier::gpu
{
namespace
{

using U = Uniformity;
using PR = PointerRegion;
using HB = GpuHelperBehavior;

constexpr int STACK_SIZE = 512;
constexpr int32_t ATOMIC_FETCH = 0x01;
constexpr int32_t ATOMIC_CMPXCHG = 0xf1;

constexpr size_t access_width(uint8_t opcode)
{
	constexpr size_t widths[4] = { 4, 2, 1, 8 }; // W, H, B, DW
	return widths[(opcode & INST_SIZE_MASK) >> 3];
}

constexpr bool in_stack_bounds(int32_t off, size_t width)
{
	return width > 0 && off >= -STACK_SIZE && off <= -1 &&
	       width <= static_cast<size_t>(-off);
}

std::optional<int32_t> add_offset(int32_t off, int64_t delta)
{
	const int64_t r = static_cast<int64_t>(off) + delta;
	if (r < std::numeric_limits<int32_t>::min() ||
	    r > std::numeric_limits<int32_t>::max())
		return std::nullopt;
	return static_cast<int32_t>(r);
}

constexpr size_t stack_idx(int32_t off)
{
	return static_cast<size_t>(STACK_SIZE + off);
}

constexpr U to_uniformity(GpuHelperUniformity u)
{
	return u == GpuHelperUniformity::VARYING ? U::VARYING : U::UNIFORM;
}

void clear_reg(UniformityState &s, uint8_t r)
{
	s.regs[r] = U::UNKNOWN;
	s.pointers[r] = {};
	s.map_fds[r].reset();
}

void write_stack_slot(UniformityState &s, int32_t off, size_t width, U val)
{
	const int64_t end = static_cast<int64_t>(off) + width;
	for (auto it = s.stack_pointer_slots.begin();
	     it != s.stack_pointer_slots.end();) {
		const int64_t slot = it->first;
		it = (slot < end && off < slot + 8) ?
			     s.stack_pointer_slots.erase(it) :
			     std::next(it);
	}
	if (in_stack_bounds(off, width))
		std::fill_n(s.stack_bytes.begin() +
				    static_cast<ptrdiff_t>(stack_idx(off)),
			    width, val);
}

void invalidate_stack(UniformityState &s)
{
	s.stack_pointer_slots.clear();
	s.stack_bytes.fill(U::VARYING);
}

std::optional<int32_t> resolved_stack_offset(const PointerProvenance &p,
					     int16_t insn_off, size_t width)
{
	if (p.region != PR::STACK || !p.constant_offset ||
	    p.offset_uniformity != U::UNIFORM)
		return std::nullopt;
	const auto off = add_offset(*p.constant_offset, insn_off);
	return off && in_stack_bounds(*off, width) ? off : std::nullopt;
}

PointerProvenance join_pointer(const PointerProvenance &a,
			       const PointerProvenance &b)
{
	if (a.region == PR::NONE)
		return b;
	if (b.region == PR::NONE)
		return a;
	PointerProvenance r{
		a.region == b.region ? a.region : PR::UNKNOWN,
		std::nullopt,
		join_uniformity(a.offset_uniformity, b.offset_uniformity),
		join_uniformity(a.pointee_uniformity, b.pointee_uniformity),
		a.may_target_shared_map || b.may_target_shared_map,
	};
	if (a.constant_offset && a.constant_offset == b.constant_offset &&
	    r.offset_uniformity != U::VARYING)
		r.constant_offset = a.constant_offset;
	else if (a.constant_offset != b.constant_offset)
		r.offset_uniformity = U::VARYING;
	return r;
}

bool merge_state(UniformityState &dst, const UniformityState &src)
{
	bool changed = false;
	auto update = [&](auto &cur, auto next) {
		if (cur != next) {
			cur = std::move(next);
			changed = true;
		}
	};
	for (size_t i = 0; i < dst.regs.size(); ++i) {
		update(dst.regs[i], join_uniformity(dst.regs[i], src.regs[i]));
		update(dst.pointers[i],
		       join_pointer(dst.pointers[i], src.pointers[i]));
		if (dst.map_fds[i] != src.map_fds[i] && dst.map_fds[i]) {
			dst.map_fds[i].reset();
			changed = true;
		}
	}
	for (size_t i = 0; i < dst.stack_bytes.size(); ++i)
		update(dst.stack_bytes[i],
		       join_uniformity(dst.stack_bytes[i], src.stack_bytes[i]));
	for (auto it = dst.stack_pointer_slots.begin();
	     it != dst.stack_pointer_slots.end();) {
		auto sit = src.stack_pointer_slots.find(it->first);
		auto joined = sit == src.stack_pointer_slots.end() ?
				      PointerProvenance{} :
				      join_pointer(it->second, sit->second);
		if (joined.region == PR::NONE) {
			it = dst.stack_pointer_slots.erase(it);
			changed = true;
		} else {
			update(it->second, joined);
			++it;
		}
	}
	return changed;
}

UniformityState transfer(const ebpf_inst *insns, size_t count, size_t pc,
			 const UniformityState &in,
			 const std::map<int, BpftimeMapDescriptor> &maps)
{
	UniformityState out = in;
	if (pc >= count || is_lddw_continuation(insns, pc))
		return out;

	const auto &insn = insns[pc];
	const uint8_t cls = insn.opcode & INST_CLS_MASK;
	const uint8_t dst = insn.dst, src = insn.src;

	if (insn.opcode == INST_OP_LDDW_IMM) {
		clear_reg(out, dst);
		out.regs[dst] = U::UNIFORM;
		if (src == 1)
			out.map_fds[dst] = insn.imm;
		return out;
	}

	if (cls == INST_CLS_ALU || cls == INST_CLS_ALU64) {
		const uint8_t op = insn.opcode & INST_ALU_OP_MASK;
		const bool is_reg = (insn.opcode & INST_SRC_REG) != 0;
		if (op == INST_ALU_OP_MOV) {
			if (!is_reg) {
				clear_reg(out, dst);
				out.regs[dst] = U::UNIFORM;
			} else {
				out.regs[dst] = in.regs[src];
				out.pointers[dst] = in.pointers[src];
				out.map_fds[dst] = in.map_fds[src];
			}
			return out;
		}
		out.map_fds[dst].reset();
		const bool ptr_arith =
			(op == INST_ALU_OP_ADD || op == INST_ALU_OP_SUB) &&
			in.pointers[dst].region != PR::NONE;
		out.pointers[dst] = ptr_arith ? in.pointers[dst] :
						PointerProvenance{};
		auto &p = out.pointers[dst];
		if (is_reg) {
			out.regs[dst] = join_uniformity(in.regs[dst],
							in.regs[src]);
			if (ptr_arith) {
				p.constant_offset.reset();
				p.offset_uniformity = join_uniformity(
					p.offset_uniformity, in.regs[src]);
				out.regs[dst] = p.offset_uniformity;
			}
		} else if (ptr_arith && p.constant_offset) {
			const int64_t d = op == INST_ALU_OP_SUB ?
						  -int64_t{ insn.imm } :
						  int64_t{ insn.imm };
			p.constant_offset = add_offset(*p.constant_offset, d);
		}
		return out;
	}

	if (cls == INST_CLS_ST || cls == INST_CLS_STX) {
		const size_t w = access_width(insn.opcode);
		const bool stx = cls == INST_CLS_STX, atomic = is_atomic(insn);
		const auto &base = in.pointers[dst];
		if (auto off = resolved_stack_offset(base, insn.offset, w)) {
			const U val = !stx ? U::UNIFORM :
					     (atomic ? U::VARYING : in.regs[src]);
			write_stack_slot(out, *off, w, val);
			if (stx && !atomic && w == 8 &&
			    in.pointers[src].region != PR::NONE)
				out.stack_pointer_slots[*off] = in.pointers[src];
		} else if (base.region == PR::STACK ||
			   base.region == PR::UNKNOWN) {
			invalidate_stack(out);
		}
		if (atomic) {
			const uint8_t target =
				insn.imm == ATOMIC_CMPXCHG ? 0 : src;
			if (insn.imm == ATOMIC_CMPXCHG ||
			    (insn.imm & ATOMIC_FETCH) != 0) {
				clear_reg(out, target);
				out.regs[target] = U::VARYING;
			}
		}
		return out;
	}

	if (cls == INST_CLS_LDX) {
		const size_t w = access_width(insn.opcode);
		const auto &base = in.pointers[src];
		clear_reg(out, dst);
		out.regs[dst] = U::VARYING;
		if (base.region == PR::STACK &&
		    base.offset_uniformity != U::VARYING) {
			auto off = base.constant_offset ?
					   add_offset(*base.constant_offset,
						      insn.offset) :
					   std::nullopt;
			out.regs[dst] = off ? query_stack_uniformity(in, *off, w) :
					      U::UNKNOWN;
			if (off && w == 8)
				if (auto it = in.stack_pointer_slots.find(*off);
				    it != in.stack_pointer_slots.end())
					out.pointers[dst] = it->second;
		} else if (base.region == PR::MAP_VALUE &&
			   base.offset_uniformity == U::UNIFORM &&
			   base.pointee_uniformity != U::UNKNOWN) {
			out.regs[dst] = base.pointee_uniformity;
		}
		return out;
	}

	if (insn.opcode == INST_OP_CALL) {
		const auto h = get_gpu_helper_effects(insn.imm);
		const U ret_u = h.behavior == HB::MAP_LOOKUP ?
					query_map_arg_uniformity(
						in, maps, in.map_fds[1], 2) :
					to_uniformity(h.return_uniformity);
		for (uint8_t r = 0; r <= 5; ++r)
			clear_reg(out, r);
		out.regs[0] = ret_u;

		if (h.behavior == HB::MAP_LOOKUP) {
			const auto it = in.map_fds[1] ?
						maps.find(*in.map_fds[1]) :
						maps.end();
			const bool known = it != maps.end();
			const bool per_thread =
				!known || is_per_thread_gpu_map(it->second.type);
			out.pointers[0] = {
				PR::MAP_VALUE,
				0,
				per_thread ? U::VARYING : U::UNIFORM,
				per_thread ? U::VARYING : ret_u,
				!known || !is_per_thread_gpu_map(it->second.type),
			};
		}

		for (size_t i = 0; i < h.semantic_argument_types.size(); ++i) {
			if (h.semantic_argument_types[i] !=
			    GpuHelperArgumentSemantics::PTR_TO_U64_OUT)
				continue;
			const auto &p = in.pointers[i + 1];
			if (p.region != PR::STACK && p.region != PR::UNKNOWN)
				continue;
			if (!p.constant_offset ||
			    p.offset_uniformity != U::UNIFORM)
				invalidate_stack(out);
			else
				write_stack_slot(
					out, *p.constant_offset, 8,
					to_uniformity(h.return_uniformity));
		}
	}

	return out;
}

} // namespace

Uniformity join_uniformity(Uniformity lhs, Uniformity rhs)
{
	if (lhs == U::UNKNOWN)
		return rhs;
	return (rhs == U::UNKNOWN || lhs == rhs) ? lhs : U::VARYING;
}

Uniformity query_stack_uniformity(const UniformityState &state,
				  int32_t start_offset, size_t width)
{
	if (!in_stack_bounds(start_offset, width))
		return U::UNKNOWN;
	U r = U::UNIFORM;
	const size_t base = stack_idx(start_offset);
	for (size_t i = 0; i < width; ++i)
		r = join_uniformity(r, state.stack_bytes[base + i]);
	return r;
}

Uniformity query_pointer_uniformity(const UniformityState &state, uint8_t reg,
				    size_t width)
{
	if (reg >= state.pointers.size())
		return U::UNKNOWN;
	const auto &p = state.pointers[reg];
	if (p.region == PR::NONE)
		return state.regs[reg];
	if (p.offset_uniformity == U::VARYING)
		return U::VARYING;
	if (p.region == PR::STACK)
		return p.constant_offset ?
			       query_stack_uniformity(state, *p.constant_offset,
						      width) :
			       U::UNKNOWN;
	return p.region == PR::UNKNOWN ? U::UNKNOWN : state.regs[reg];
}

size_t infer_pointer_access_width(const UniformityState &state, uint8_t reg)
{
	if (reg >= state.pointers.size())
		return 1;
	const auto &p = state.pointers[reg];
	if (p.region != PR::STACK || p.offset_uniformity != U::UNIFORM ||
	    !p.constant_offset)
		return 1;
	size_t width = 0;
	for (int32_t off = *p.constant_offset;
	     in_stack_bounds(off, 1) &&
	     state.stack_bytes[stack_idx(off)] != U::UNKNOWN;
	     ++off)
		++width;
	return std::max<size_t>(1, width);
}

Uniformity query_map_arg_uniformity(
	const UniformityState &state,
	const std::map<int, BpftimeMapDescriptor> &maps,
	std::optional<int32_t> map_fd, uint8_t reg, bool use_value_size)
{
	size_t width = 0;
	if (map_fd)
		if (auto it = maps.find(*map_fd); it != maps.end())
			width = use_value_size ? it->second.value_size :
						 it->second.key_size;
	if (width == 0)
		width = infer_pointer_access_width(state, reg);
	return query_pointer_uniformity(state, reg, width);
}

UniformityAnalysisResult
analyze_uniformity(const ebpf_inst *insns, size_t count,
		   const std::map<int, BpftimeMapDescriptor> &maps)
{
	UniformityAnalysisResult res;
	res.states.resize(count);
	res.reachable.resize(count, false);
	if (!insns) {
		res.error_message = "null instruction stream";
		return res;
	}
	if (count == 0) {
		res.success = true;
		return res;
	}

	std::vector<bool> queued(count, false);
	std::deque<size_t> worklist{ 0 };
	res.states[0].regs[10] = U::UNIFORM;
	res.states[0].pointers[10] = { PR::STACK, 0, U::UNIFORM, U::UNKNOWN,
				       false };
	res.reachable[0] = queued[0] = true;

	while (!worklist.empty()) {
		const size_t pc = worklist.front();
		worklist.pop_front();
		queued[pc] = false;
		if (!res.reachable[pc] || is_lddw_continuation(insns, pc))
			continue;

		const UniformityState out =
			transfer(insns, count, pc, res.states[pc], maps);
		auto visit = [&](size_t succ) {
			bool changed = !res.reachable[succ];
			if (changed) {
				res.states[succ] = out;
				res.reachable[succ] = true;
			} else {
				changed = merge_state(res.states[succ], out);
			}
			if (changed && !queued[succ]) {
				queued[succ] = true;
				worklist.push_back(succ);
			}
		};
		auto visit_jump = [&](int16_t off) {
			const int64_t t = static_cast<int64_t>(pc) + 1 + off;
			if (t >= 0 && t < static_cast<int64_t>(count))
				visit(static_cast<size_t>(t));
		};

		const auto &insn = insns[pc];
		if (insn.opcode == INST_OP_LDDW_IMM) {
			if (pc + 2 < count)
				visit(pc + 2);
		} else if (insn.opcode == INST_OP_JA) {
			visit_jump(insn.offset);
		} else if (insn.opcode != INST_OP_EXIT) {
			if (pc + 1 < count)
				visit(pc + 1);
			if (is_conditional_jump(insn))
				visit_jump(insn.offset);
		}
	}

	res.success = true;
	return res;
}

} // namespace bpftime::verifier::gpu
