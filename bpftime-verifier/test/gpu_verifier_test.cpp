#include <bpftime-verifier.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <ebpf_vm_isa.hpp>
#include <gpu_platform.hpp>
#include <gpu_verifier.hpp>
#include <simt_safety_check.hpp>
#include <uniformity_analysis.hpp>

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace bpftime;
using namespace bpftime::verifier;
using namespace bpftime::verifier::gpu;

namespace
{

using Prog = std::vector<ebpf_inst>;
using Maps = std::map<int, BpftimeMapDescriptor>;

constexpr ebpf_inst insn(uint8_t op, uint8_t d = 0, uint8_t s = 0,
			 int16_t off = 0, int32_t imm = 0)
{
	return { op, d, s, off, imm };
}
constexpr ebpf_inst alu(uint8_t op, uint8_t sf, uint8_t d, uint8_t s, int32_t v)
{
	return insn(INST_CLS_ALU64 | sf | op, d, s, 0, v);
}
constexpr ebpf_inst movi(uint8_t d, int32_t v) { return alu(INST_ALU_OP_MOV, INST_SRC_IMM, d, 0, v); }
constexpr ebpf_inst movr(uint8_t d, uint8_t s) { return alu(INST_ALU_OP_MOV, INST_SRC_REG, d, s, 0); }
constexpr ebpf_inst addi(uint8_t d, int32_t v) { return alu(INST_ALU_OP_ADD, INST_SRC_IMM, d, 0, v); }
constexpr ebpf_inst addr(uint8_t d, uint8_t s) { return alu(INST_ALU_OP_ADD, INST_SRC_REG, d, s, 0); }
constexpr ebpf_inst andi(uint8_t d, int32_t v) { return alu(INST_ALU_OP_AND, INST_SRC_IMM, d, 0, v); }
constexpr ebpf_inst subi(uint8_t d, int32_t v) { return alu(INST_ALU_OP_SUB, INST_SRC_IMM, d, 0, v); }
constexpr ebpf_inst call(int32_t id) { return insn(INST_OP_CALL, 0, 0, 0, id); }
constexpr ebpf_inst atomic(uint8_t d, uint8_t s, int32_t op) { return insn(INST_CLS_STX | INST_SIZE_DW | (INST_XADD << 5), d, s, 0, op); }
constexpr ebpf_inst stdw(uint8_t d, int16_t off, int32_t v) { return insn(INST_CLS_ST | INST_SIZE_DW | (INST_MEM << 5), d, 0, off, v); }
constexpr ebpf_inst stxdw(uint8_t d, uint8_t s, int16_t off = 0) { return insn(INST_CLS_STX | INST_SIZE_DW | (INST_MEM << 5), d, s, off); }
constexpr ebpf_inst ldmap(uint8_t d, int32_t fd) { return insn(INST_OP_LDDW_IMM, d, 1, 0, fd); }
constexpr ebpf_inst jeqi(uint8_t d, int32_t v, int16_t off) { return insn(INST_CLS_JMP | INST_SRC_IMM | 0x10, d, 0, off, v); }
constexpr ebpf_inst ja(int16_t off) { return insn(INST_OP_JA, 0, 0, off); }
constexpr ebpf_inst ldxdw(uint8_t d, uint8_t s, int16_t off) { return insn(INST_CLS_LDX | INST_SIZE_DW | (INST_MEM << 5), d, s, off); }
constexpr ebpf_inst exit_op() { return insn(INST_OP_EXIT); }

Prog concat(Prog head, std::initializer_list<ebpf_inst> tail)
{
	head.insert(head.end(), tail.begin(), tail.end());
	return head;
}
Prog with_out3(std::initializer_list<ebpf_inst> tail)
{
	return concat({ movr(1, 10), addi(1, -8), movr(2, 10), addi(2, -16),
			movr(3, 10), addi(3, -24) },
		      tail);
}
Prog with_map_lookup(int32_t fd, std::initializer_list<ebpf_inst> tail)
{
	return concat({ ldmap(1, fd), {}, stdw(10, -8, 0), movr(2, 10),
			addi(2, -8), call(1) },
		      tail);
}
BpftimeMapDescriptor make_map(int fd, uint32_t type)
{
	return { fd, type, 4, 8, 16, static_cast<unsigned int>(-1) };
}
UniformityAnalysisResult analyze(const Prog &p, const Maps &maps = {})
{
	return analyze_uniformity(p.data(), p.size(), maps);
}
SimtSafetyResult run_simt(const Prog &p, const Maps &maps = {})
{
	const auto u = analyze(p, maps);
	REQUIRE(u.success);
	return check_simt_safety(p.data(), p.size(), u, maps);
}
std::optional<std::string> verify(const Prog &p,
				  const std::string &sec = "cuda__integration",
				  const Maps &maps = {})
{
	return verify_gpu_program(p.data(), p.size(), sec, maps);
}
void require_simt_fails(const Prog &p, const char *needle = nullptr,
			const Maps &maps = {})
{
	const auto s = run_simt(p, maps);
	INFO(s.summary());
	REQUIRE_FALSE(s.passed);
	if (needle)
		REQUIRE(s.summary().find(needle) != std::string::npos);
}
void require_verify_fails(const Prog &p, const char *needle = nullptr,
			  const Maps &maps = {},
			  const std::string &sec = "cuda__integration")
{
	const auto r = verify(p, sec, maps);
	INFO(r.value_or(""));
	REQUIRE(r);
	REQUIRE_FALSE(r->empty());
	if (needle)
		REQUIRE(r->find(needle) != std::string::npos);
}

} // namespace

TEST_CASE("GPU platform accepts only supported map types", "[gpu][platform]")
{
	for (uint32_t t : { 1501, 1502, 1503, 1504, 1512, 1513, 1527 })
		REQUIRE(try_get_gpu_map_type(t).has_value());
	REQUIRE_FALSE(try_get_gpu_map_type(1505).has_value());
	require_verify_fails({ movi(0, 0), exit_op() }, nullptr,
			     { { 1, make_map(1, 1505) } }, "cuda__unknown_map");
}

TEST_CASE("GPU verifier matches the no-context execution ABI", "[gpu][prevail]")
{
	require_verify_fails({ ldxdw(0, 1, 0), exit_op() }, nullptr, {},
			     "cuda__no_context");
	require_verify_fails({ stdw(10, -8, 0), movr(1, 10), addi(1, -8),
			       call(501), exit_op() },
			     nullptr, {}, "cuda__puts");
}

TEST_CASE("Uniformity analysis classifies constants and GPU helpers",
	  "[gpu][uniformity]")
{
	const std::pair<ebpf_inst, Uniformity> cases[] = {
		{ movi(0, 7), Uniformity::UNIFORM },
		{ call(505), Uniformity::VARYING },
		{ call(503), Uniformity::UNIFORM },
		{ call(25), Uniformity::VARYING },
		{ call(2), Uniformity::VARYING },
		{ call(3), Uniformity::VARYING },
	};
	for (const auto &[op, expected] : cases) {
		const auto r = analyze({ op, exit_op() });
		REQUIRE(r.success);
		REQUIRE(r.states.size() == 2);
		REQUIRE(r.states[1].regs[0] == expected);
	}
}

TEST_CASE("Per-thread map values are lane-varying", "[gpu][uniformity]")
{
	const Maps maps{ { 1, make_map(1, 1502) } };
	const Prog p = with_map_lookup(
		1, { jeqi(0, 0, 2), ldxdw(3, 0, 0), jeqi(3, 0, 0), exit_op() });
	const auto u = analyze(p, maps);
	REQUIRE(u.success);
	REQUIRE(u.states[6].regs[0] == Uniformity::UNIFORM);
	REQUIRE(u.states[6].pointers[0].offset_uniformity ==
		Uniformity::VARYING);
	REQUIRE(u.states[8].regs[3] == Uniformity::VARYING);
	REQUIRE_FALSE(check_simt_safety(p.data(), p.size(), u, maps).passed);
}

TEST_CASE("Uniformity analysis handles extreme stack widths and offsets",
	  "[gpu][uniformity]")
{
	UniformityState state;
	state.stack_bytes.fill(Uniformity::UNIFORM);
	for (size_t w : { size_t{ 513 },
			  static_cast<size_t>(
				  std::numeric_limits<unsigned int>::max()) })
		REQUIRE(query_stack_uniformity(state, -512, w) ==
			Uniformity::UNKNOWN);

	const auto r1 = analyze({ movr(1, 10),
				  subi(1, std::numeric_limits<int32_t>::min()),
				  exit_op() });
	REQUIRE(r1.success);
	REQUIRE(r1.states[2].pointers[1].region == PointerRegion::STACK);
	REQUIRE_FALSE(r1.states[2].pointers[1].constant_offset);

	const auto r2 = analyze(
		{ movr(1, 10), addi(1, std::numeric_limits<int32_t>::max()),
		  ldxdw(0, 1, std::numeric_limits<int16_t>::max()), exit_op() });
	REQUIRE(r2.success);
	REQUIRE(r2.states[3].regs[0] == Uniformity::UNKNOWN);
}

TEST_CASE("Variable stack stores invalidate possible targets",
	  "[gpu][uniformity]")
{
	const Prog p{ stdw(10, -8, 0), stdw(10, -16, 0), call(511),
		      andi(0, 8),      movr(1, 10),	 addi(1, -16),
		      addr(1, 0),      movi(2, 1),	 stxdw(1, 2),
		      ldxdw(2, 10, -8), jeqi(2, 0, 1),	 movi(0, 0),
		      exit_op() };
	const auto u = analyze(p);
	REQUIRE(u.success);
	REQUIRE(u.states[10].regs[2] == Uniformity::VARYING);
	require_verify_fails(p, "Warp-Uniform Branch Conditions", {},
			     "cuda__variable_stack_store");
}

TEST_CASE("Unknown map identity is conservatively lane-varying",
	  "[gpu][uniformity]")
{
	const Maps maps{ { 1, make_map(1, 1503) } };
	const auto u = analyze(
		{ ldmap(1, 1), {}, stxdw(10, 1, -16), ldxdw(1, 10, -16),
		  stdw(10, -8, 0), movr(2, 10), addi(2, -8), call(1),
		  jeqi(0, 0, 2), ldxdw(3, 0, 0), jeqi(3, 0, 0), exit_op() },
		maps);
	REQUIRE(u.success);
	REQUIRE(u.states[8].pointers[0].offset_uniformity ==
		Uniformity::VARYING);
	REQUIRE(u.states[10].regs[3] == Uniformity::VARYING);
}

TEST_CASE("Shared map writes require lane-uniform values", "[gpu][simt]")
{
	const Maps maps{ { 1, make_map(1, 1503) } };
	for (const Prog &p : std::vector<Prog>{
		     with_map_lookup(1, { jeqi(0, 0, 6), movr(6, 0), call(511),
					  stxdw(6, 0), ldxdw(3, 6, 0),
					  jeqi(3, 0, 1), movi(0, 0),
					  exit_op() }),
		     { call(511), stxdw(10, 0, -16), ldmap(1, 1), {},
		       stdw(10, -8, 0), movr(2, 10), addi(2, -8), movr(3, 10),
		       addi(3, -16), movi(4, 0), call(2), exit_op() },
		     { call(511), stxdw(10, 0, -24), ldmap(1, 1), {},
		       stxdw(10, 1, -16), ldxdw(1, 10, -16), stdw(10, -8, 0),
		       movr(2, 10), addi(2, -8), call(1), jeqi(0, 0, 2),
		       ldxdw(3, 10, -24), stxdw(0, 3, 0), exit_op() },
	     })
		require_simt_fails(p, "Shared Map Value Uniformity", maps);
}

TEST_CASE("Pointer joins retain shared-map provenance", "[gpu][simt]")
{
	const Maps maps{ { 1, make_map(1, 1501) }, { 2, make_map(2, 1502) } };
	// 3-way join into R6: shared map (R7), stack (R10-16), per-thread (R8).
	const Prog p = with_map_lookup(
		1, { jeqi(0, 0, 21), movr(7, 0), ldmap(1, 2), {}, movr(2, 10),
		     addi(2, -8), call(1), jeqi(0, 0, 14), movr(8, 0),
		     call(502), jeqi(0, 0, 8), call(502), jeqi(0, 0, 3),
		     movr(6, 10), addi(6, -16), ja(4), movr(6, 8), movr(0, 0),
		     ja(1), movr(6, 7), call(511), stxdw(6, 0), movi(0, 0),
		     exit_op() });
	const auto u = analyze(p, maps);
	REQUIRE(u.success);
	REQUIRE(u.states[27].pointers[6].may_target_shared_map);
	require_simt_fails(p, "Shared Map Value Uniformity", maps);
}

TEST_CASE("Atomic fetch results are lane-varying", "[gpu][uniformity]")
{
	REQUIRE(analyze({ movr(1, 10), addi(1, -8), movi(2, 1),
			  atomic(1, 2, 0x01), exit_op() })
			.states[4].regs[2] == Uniformity::VARYING);
	REQUIRE(analyze({ movr(1, 10), addi(1, -8), movi(0, 0), movi(2, 1),
			  atomic(1, 2, 0xf1), exit_op() })
			.states[5].regs[0] == Uniformity::VARYING);
	REQUIRE(analyze({ call(511), stxdw(10, 0, -8), movr(1, 10), addi(1, -8),
			  movi(2, 1), atomic(1, 2, 0), ldxdw(0, 10, -8),
			  exit_op() })
			.states[7].regs[0] == Uniformity::VARYING);
}

TEST_CASE("SIMT safety enforces uniform branches and helper restrictions",
	  "[gpu][simt]")
{
	REQUIRE(run_simt({ movi(0, 1), jeqi(0, 1, 1), movi(0, 0), exit_op() })
			.passed);
	const std::pair<Prog, const char *> cases[] = {
		{ { call(505), jeqi(0, 0, 1), movi(0, 1), exit_op() },
		  "Warp-Uniform Branch Conditions" },
		{ { call(506), exit_op() }, "Prohibited Helpers" },
		{ { call(505), movr(1, 0), atomic(1, 0, 0), exit_op() }, nullptr },
		{ { call(511), movr(3, 0), stdw(10, -8, 0), movr(1, 10),
		    addi(1, -8), movi(2, 8), movi(4, 0), movi(5, 0), call(6),
		    exit_op() },
		  "Host Bridge Payload Uniformity" },
		{ { stdw(10, -8, 0), movr(2, 10), addi(2, -8), movr(3, 2),
		    movr(4, 10), call(2), exit_op() },
		  "map update flags are lane-varying" },
		{ { stdw(10, -8, 0), movr(1, 10), addi(1, -8), movi(2, 8),
		    movr(3, 10), movi(4, 0), movi(5, 0), call(6), exit_op() },
		  "Host Bridge Payload Uniformity" },
	};
	for (const auto &[prog, needle] : cases)
		require_simt_fails(prog, needle);
	for (int32_t helper : { 1, 2, 3 })
		require_simt_fails({ call(505), movr(2, 0), movi(4, 0),
				     call(helper), exit_op() });
}

TEST_CASE("GPU verifier integrates SIMT phases with optional PREVAIL",
	  "[gpu][integration]")
{
	const ebpf_inst sentinel{};
	REQUIRE(verify_gpu_program(&sentinel, 0, "cuda__empty") ==
		"empty instruction stream");
	REQUIRE(verify_gpu_program(&sentinel,
				   std::numeric_limits<size_t>::max(),
				   "cuda__oversized") ==
		"instruction count exceeds verifier capacity");

	for (const Prog &ok : std::vector<Prog>{
		     { movi(0, 0), exit_op() },
		     with_out3({ call(503), movr(1, 10), addi(1, -8),
				 ldxdw(0, 1, 0), exit_op() }),
		     with_out3({ ja(1), call(503), call(503), exit_op() }),
	     }) {
		const auto r = verify(ok);
		INFO(r.value_or(""));
		REQUIRE_FALSE(r);
	}

	struct RejectCase {
		Prog prog;
		const char *needle;
		Maps maps{};
	};
	for (const auto &c : std::vector<RejectCase>{
		     { with_out3({ call(505), movr(1, 10), addi(1, -8),
				   ldxdw(0, 1, 0), jeqi(0, 0, 1), movi(0, 1),
				   exit_op() }),
		       "Warp-Uniform Branch Conditions" },
		     { with_out3({ call(505), ldxdw(4, 10, -8), movr(6, 10),
				   addr(6, 4), ldxdw(5, 6, -8), movi(0, 0),
				   exit_op() }),
		       nullptr },
		     { { stdw(10, -8, 0), call(511), movr(4, 0), andi(4, 7),
			 movr(1, 10), addi(1, -15), addr(1, 4), movr(2, 10),
			 addi(2, -24), movr(3, 10), addi(3, -32), call(505),
			 ldxdw(0, 10, -8), jeqi(0, 0, 1), movi(0, 0),
			 exit_op() },
		       "Warp-Uniform Branch Conditions" },
		     { with_map_lookup(1, { jeqi(0, 0, 6), movr(1, 0),
					    movr(2, 10), addi(2, -16),
					    movr(3, 10), addi(3, -24),
					    call(505), movi(0, 0), exit_op() }),
		       "Shared Map Value Uniformity",
		       { { 1, make_map(1, 1501) } } },
		     { { movi(1, 0), ldxdw(0, 1, 0), exit_op() }, nullptr },
	     })
		require_verify_fails(c.prog, c.needle, c.maps);

	const auto bad_out = verify(
		{ movi(1, 0), movi(2, 0), movi(3, 0), call(505), exit_op() });
	INFO(bad_out.value_or(""));
	REQUIRE(bad_out);
	REQUIRE(bad_out->find("r1.type in {stack, packet, shared}") !=
		std::string::npos);
	REQUIRE(bad_out->find("bad optional access") == std::string::npos);

	set_available_helpers({ 7 });
	const auto cpu_res = verify({ call(7), exit_op() }, "cuda__cpu_helper");
	set_available_helpers({});
	REQUIRE(cpu_res);

	set_available_helpers({ 1 });
	set_non_kernel_helpers(
		{ { 1,
		    { "ambient_override",
		      bpftime::verifier::EBPF_RETURN_TYPE_INTEGER, {} } } });
	const auto amb_res = verify({ call(1), exit_op() }, "cuda__prototype");
	set_available_helpers({});
	set_non_kernel_helpers({});
	REQUIRE(amb_res);
}
