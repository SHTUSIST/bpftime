/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_internal.h"
#include <bpftime_shm_internal.hpp>
#include "bpf_attach_ctx.hpp"
#include "ebpf_inst.h"
#include "handler/handler_manager.hpp"
#include "handler/link_handler.hpp"
#include "common_def.hpp"
#include "handler/perf_event_handler.hpp"
#include "handler/prog_handler.hpp"
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <sstream>
#include <string>
#include <unistd.h>

using namespace bpftime;
using namespace boost::interprocess;

namespace {
// Restores the process-wide default logger even when a REQUIRE aborts the
// test with an exception, so later tests never log through a dead sink.
struct logger_restore_guard {
	std::shared_ptr<spdlog::logger> previous;
	explicit logger_restore_guard(std::shared_ptr<spdlog::logger> logger)
		: previous(std::move(logger))
	{
	}
	~logger_restore_guard() { spdlog::set_default_logger(previous); }
};

struct attach_failure_harness {
	std::string shm_name;
	::shm_remove remover;
	managed_shared_memory segment;
	handler_manager *manager;
	runtime_config config;
	std::ostringstream logs;
	logger_restore_guard restore_logger;

	attach_failure_harness(const char *prefix, size_t capacity,
			       const char *logger_name)
		: shm_name(std::string(prefix) + std::to_string(getpid())),
		  remover{ shm_name },
		  segment(create_only, shm_name.c_str(), 1 << 20),
		  manager(segment.construct<handler_manager>("manager")(
			  segment, capacity)),
		  restore_logger(spdlog::default_logger())
	{
		REQUIRE(segment.get_segment_manager() != nullptr);
		REQUIRE(manager != nullptr);
		config.set_vm_name(DEFAULT_VM_NAME);
		runtime_config global_config;
		global_config.set_vm_name(DEFAULT_VM_NAME);
		bpftime::shm_holder.global_shared_memory.set_runtime_config(
			std::move(global_config));
		auto logger = std::make_shared<spdlog::logger>(
			logger_name,
			std::make_shared<spdlog::sinks::ostream_sink_mt>(logs));
		logger->set_level(spdlog::level::warn);
		logger->set_pattern("%v");
		spdlog::set_default_logger(logger);
	}
	~attach_failure_harness()
	{
		manager->clear_all(segment);
		segment.destroy_ptr(manager);
	}
	void add_prog(int id, const char *name)
	{
		const ebpf_inst code[] = { { 0xb7, 0, 0, 0, 0 },
					   { 0x95, 0, 0, 0, 0 } };
		REQUIRE(manager->set_handler(
				id, bpf_prog_handler(segment, code, 2, name, 0),
				segment) == id);
	}
};
} // namespace

// A handler that cannot be instantiated (here: a uprobe whose attach type
// has no registered implementation) used to be reported by one DEBUG line
// per handler while init_attach_ctx_from_handlers still returned 0, so a
// probe that never got attached looked like a successful session. The scan
// now returns the distinct failed handler count through an optional output
// argument and warns once, with the ids, only when the scan is stable.
TEST_CASE("Failed handler instantiation is reported, not swallowed")
{
	attach_failure_harness h("bpftime_attach_failures_", 8,
				 "attach_failures");
	h.add_prog(0, "prog");
	// A uprobe perf event with no attach implementation registered on the
	// context: instantiation fails with -ENOENT.
	bpf_perf_event_handler event(false, 0, -1, "", 0, h.segment);
	event.enable();
	REQUIRE(h.manager->set_handler(1, std::move(event), h.segment) == 1);
	REQUIRE(h.manager->set_handler(2, bpf_link_handler(0, 1), h.segment) ==
		2);

	const std::string aggregate_warning =
		"bpftime: 2 handler(s) could not be instantiated: 1 (-2), 2 (-2)";
	auto count_aggregate_warnings = [&]() {
		const std::string text = h.logs.str();
		size_t count = 0;
		for (size_t pos = 0;
		     (pos = text.find(aggregate_warning, pos)) !=
		     std::string::npos;
		     pos += aggregate_warning.size())
			++count;
		return count;
	};

	bpf_attach_ctx ctx;
	int failed = -1;
	REQUIRE(ctx.init_attach_ctx_from_handlers(h.manager, h.config,
						  &failed) == 0);
	REQUIRE(failed == 2);
	REQUIRE(ctx.find_instantiated_prog(0) != nullptr);
	REQUIRE(count_aggregate_warnings() == 1);

	h.manager->clear_id_at(1, h.segment);
	h.manager->clear_id_at(2, h.segment);
	ctx.reset_instantiated_state();
	failed = -1;
	REQUIRE(ctx.init_attach_ctx_from_handlers(h.manager, h.config,
						  &failed) == 0);
	REQUIRE(failed == 0);
	REQUIRE(count_aggregate_warnings() == 1);

	REQUIRE(ctx.init_attach_ctx_from_handlers(h.manager, h.config) == 0);
	REQUIRE(count_aggregate_warnings() == 1);

	ctx.destroy_all_attach_links();
	ctx.reset_instantiated_state();
}

#if defined(BPFTIME_ENABLE_CUDA_ATTACH)
#include <nv_attach_private_data.hpp>

namespace {
constexpr int TEST_GPU_REJECT_ATTACH_TYPE = 9101;
constexpr int TEST_GPU_PASS_ATTACH_TYPE = 9102;

struct test_stub_private_data final : attach::attach_private_data {
	std::string marker;
	int initialize_from_string(const std::string_view &sv) override
	{
		return (marker = std::string(sv), 0);
	}
	std::string to_string() const override { return marker; }
};

class test_gpu_reject_stub final : public attach::base_attach_impl {
      public:
	int successful_attaches = 0, detach_calls = 0;
	int detach_by_id(int) override { return (++detach_calls, 0); }
	int create_attach_with_ebpf_callback(
		attach::ebpf_run_callback &&,
		const attach::attach_private_data &pd, int) override
	{
		if (pd.to_string() == "reject")
			return attach::GPU_VERIFIER_REJECTED;
		return (++successful_attaches, allocate_id());
	}
};

// With CUDA attach enabled, bpf_attach_ctx builds a CUDAContext that reads
// the global shm segment's base and size, so it must outlive the context.
struct global_shm_guard {
	global_shm_guard()
	{
		bpftime_initialize_global_shm(
			shm_open_type::SHM_REMOVE_AND_CREATE);
	}
	~global_shm_guard() { bpftime_destroy_global_shm(); }
};
} // namespace

TEST_CASE("GPU verifier rejection skips only the rejected handler")
{
	::shm_remove global_remover{ std::string(get_global_shm_name()) };
	global_shm_guard global_shm;
	attach_failure_harness h("bpftime_attach_gpu_reject_", 16,
				 "attach_gpu_reject");
	h.add_prog(0, "prog_a");
	h.add_prog(3, "prog_b");

	auto add_link = [&](int ev_id, int link_id, int prog_id, int type,
			    const char *marker) {
		bpf_perf_event_handler ev(type, marker, h.segment);
		ev.enable();
		REQUIRE(h.manager->set_handler(ev_id, std::move(ev),
					       h.segment) == ev_id);
		REQUIRE(h.manager->set_handler(link_id,
					       bpf_link_handler(prog_id, ev_id),
					       h.segment) == link_id);
	};
	add_link(1, 2, 0, TEST_GPU_REJECT_ATTACH_TYPE, "reject");
	add_link(4, 5, 3, TEST_GPU_PASS_ATTACH_TYPE, "ok");

	auto stub = std::make_unique<test_gpu_reject_stub>();
	auto *stub_ptr = stub.get();
	bpf_attach_ctx ctx;
	ctx.register_attach_impl(
		{ TEST_GPU_REJECT_ATTACH_TYPE, TEST_GPU_PASS_ATTACH_TYPE },
		std::move(stub),
		[](const std::string_view &sv, int &err)
			-> std::unique_ptr<attach::attach_private_data> {
			auto d = std::make_unique<test_stub_private_data>();
			err = d->initialize_from_string(sv);
			return d;
		});

	// Pass 0: initial scan rejects only handler 2 and keeps sibling link 5.
	// Pass 1: stable re-scan keeps link 5 attached without detach/re-attach.
	for (int pass = 0; pass < 2; ++pass) {
		int failed = -1;
		REQUIRE(ctx.init_attach_ctx_from_handlers(h.manager, h.config,
							  &failed) == 0);
		REQUIRE(failed == 1);
		REQUIRE(ctx.find_instantiated_prog(0) != nullptr);
		REQUIRE(ctx.find_instantiated_prog(3) != nullptr);
		REQUIRE(stub_ptr->successful_attaches == 1);
		REQUIRE(stub_ptr->detach_calls == 0);
	}
	REQUIRE(h.logs.str().find("GPU verifier rejected handler 2") !=
		std::string::npos);
	REQUIRE(h.logs.str().find(
			"2 (" + std::to_string(attach::GPU_VERIFIER_REJECTED) +
			")") != std::string::npos);

	ctx.destroy_all_attach_links();
	ctx.reset_instantiated_state();
}
#endif // BPFTIME_ENABLE_CUDA_ATTACH
