#include "bpf_map/userspace/stack_trace_map.hpp"
#include "catch2/catch_test_macros.hpp"
#include "spdlog/cfg/env.h"
#include "spdlog/spdlog.h"
#include "unit-test/common_def.hpp"
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cerrno>
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <thread>
#include <vector>
static const test_shm_name SHM_NAME("BPFTIME_TEST_STACK_TRACE_MAP");
using namespace bpftime;
using namespace boost::interprocess;

TEST_CASE("Test stack trace map 1")
{
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);

	stack_trace_map_impl impl(mem, 4, 255 * 8, 10000);
	std::vector<uint64_t> test_stack{ 1, 2, 3, 4, 5 };

	int id1 = impl.fill_stack_trace(test_stack.data(), test_stack.size(), false, false);
	REQUIRE(id1 >= 0);
	{
		uint64_t *query_result = (uint64_t *)impl.elem_lookup(&id1);
		REQUIRE(query_result != nullptr);
		for (size_t i = 0; i < test_stack.size(); i++)
			REQUIRE(query_result[i] == test_stack[i]);
	}
	REQUIRE(impl.elem_delete(&id1) == 0);
	REQUIRE((impl.elem_lookup(&id1) == nullptr && errno == ENOENT));
}
static std::map<int, std::vector<std::vector<uint64_t> > >
make_collision(int max_entries, int total_count, int vector_size)
{
	std::mt19937 gen(12345);
	std::uniform_int_distribution<uint32_t> rand(1, 1000);
	std::map<int, std::vector<std::vector<uint64_t> > > result;
	for (int i = 0; i < total_count; i++) {
		while (true) {
			std::vector<uint64_t> curr;
			for (int j = 0; j < vector_size; j++) {
				curr.push_back(rand(gen));
			}
			int hash = stack_trace_map::hash_stack_frames(curr.data(), curr.size()) %
				   max_entries;
			result[hash].push_back(curr);
			if (result[hash].size() >= 5)
				break;
		}
	}
	return result;
}
TEST_CASE("Test stack trace map 2")
{
	spdlog::cfg::load_env_levels();

	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);

	stack_trace_map_impl impl(mem, 4, 255 * 8, 1000);

	auto generated = make_collision(1000, 10000, 3);
	{
		bool has_collision = false;
		for (const auto &item : generated)
			if (item.second.size() > 1)
				has_collision = true;
		REQUIRE(has_collision);
	}
	auto stk1 = generated[100].at(0);
	int id1 = impl.fill_stack_trace(stk1.data(), stk1.size(), false, false);
	REQUIRE(id1 >= 0);
	// Make some collision
	auto stk2 = generated[100].at(1);

	int id2 = impl.fill_stack_trace(stk2.data(), stk2.size(), false, true);
	REQUIRE(id1 == id2);
	// The query result should be the same as id1
	{
		auto result = (uint64_t *)impl.elem_lookup(&id2);
		REQUIRE(std::equal(stk1.begin(), stk1.end(), result));
	}
	SPDLOG_INFO("Checking insertion for two same stack trace..");
	// Put two same entries into the map
	auto stk3 = generated[233].at(2);
	int id3 = impl.fill_stack_trace(stk3.data(), stk3.size(), true, false);

	auto stk4 = generated[233].at(2);
	int id4 = impl.fill_stack_trace(stk4.data(), stk4.size(), true, false);

	// The query result should be the same as id4
	{
		REQUIRE(id3 == id4);
		auto result = (uint64_t *)impl.elem_lookup(&id3);
		REQUIRE(std::equal(stk4.begin(), stk4.end(), result));
	}
}

// Search for two distinct stacks (with the given sizes) that hash into the
// same bucket. The search is deterministic through a fixed seed.
static bool
find_colliding_stacks(uint32_t max_entries, size_t size_a, size_t size_b,
		      std::vector<uint64_t> &stk_a,
		      std::vector<uint64_t> &stk_b, uint32_t seed)
{
	std::mt19937 gen(seed);
	std::uniform_int_distribution<uint64_t> rand(1, 1000);
	auto make_stack = [&](size_t n) {
		std::vector<uint64_t> v(n);
		for (auto &x : v)
			x = rand(gen);
		return v;
	};
	std::map<uint32_t, std::vector<uint64_t>> occupied;
	for (int i = 0; i < 20000; i++) {
		auto v = make_stack(size_a);
		occupied.emplace(
			stack_trace_map::hash_stack_frames(v.data(), v.size()) % max_entries, v);
	}
	for (int i = 0; i < 20000; i++) {
		auto v = make_stack(size_b);
		uint32_t bucket =
			stack_trace_map::hash_stack_frames(v.data(), v.size()) % max_entries;
		auto it = occupied.find(bucket);
		if (it != occupied.end() && it->second != v) {
			stk_a = it->second;
			stk_b = v;
			return true;
		}
	}
	return false;
}

TEST_CASE("Test stack trace map 3: equal-size different-content collision")
{
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	stack_trace_map_impl impl(mem, 4, 255 * 8, 1000);

	std::vector<uint64_t> stk1, stk2;
	REQUIRE(find_colliding_stacks(1000, 3, 3, stk1, stk2, 0x1234));
	REQUIRE(stk1.size() == stk2.size());
	REQUIRE(stk1 != stk2);
	REQUIRE(stack_trace_map::hash_stack_frames(stk1.data(), stk1.size()) % 1000 ==
		stack_trace_map::hash_stack_frames(stk2.data(), stk2.size()) % 1000);

	int id1 = impl.fill_stack_trace(stk1.data(), stk1.size(), false, false);
	REQUIRE(id1 >= 0);

	// Kernel semantics: without BPF_F_REUSE_STACKID, a collision with a
	// different stack returns -EEXIST and the original stack is kept.
	int id2 = impl.fill_stack_trace(stk2.data(), stk2.size(), false, false);
	REQUIRE(id2 == -EEXIST);
	{
		auto result = (uint64_t *)impl.elem_lookup(&id1);
		REQUIRE(result != nullptr);
		REQUIRE(std::equal(stk1.begin(), stk1.end(), result));
	}

	// With BPF_F_REUSE_STACKID the id is reused and the stack replaced.
	int id3 = impl.fill_stack_trace(stk2.data(), stk2.size(), true, false);
	REQUIRE(id3 == id1);
	{
		auto result = (uint64_t *)impl.elem_lookup(&id3);
		REQUIRE(result != nullptr);
		REQUIRE(std::equal(stk2.begin(), stk2.end(), result));
	}

	// Inserting the very same stack again deduplicates to the same id
	// instead of reporting a collision.
	int id4 = impl.fill_stack_trace(stk2.data(), stk2.size(), false, false);
	REQUIRE(id4 == id3);
}

TEST_CASE("Test stack trace map 4: different-size collision")
{
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	stack_trace_map_impl impl(mem, 4, 255 * 8, 1000);

	std::vector<uint64_t> stk1, stk2;
	REQUIRE(find_colliding_stacks(1000, 3, 5, stk1, stk2, 0x5678));
	REQUIRE(stk1.size() != stk2.size());
	REQUIRE(stack_trace_map::hash_stack_frames(stk1.data(), stk1.size()) % 1000 ==
		stack_trace_map::hash_stack_frames(stk2.data(), stk2.size()) % 1000);

	int id1 = impl.fill_stack_trace(stk1.data(), stk1.size(), false, false);
	REQUIRE(id1 >= 0);

	int id2 = impl.fill_stack_trace(stk2.data(), stk2.size(), false, false);
	REQUIRE(id2 == -EEXIST);
	{
		auto result = (uint64_t *)impl.elem_lookup(&id1);
		REQUIRE(result != nullptr);
		REQUIRE(std::equal(stk1.begin(), stk1.end(), result));
	}

	int id3 = impl.fill_stack_trace(stk2.data(), stk2.size(), true, false);
	REQUIRE(id3 == id1);
	{
		auto result = (uint64_t *)impl.elem_lookup(&id3);
		REQUIRE(result != nullptr);
		REQUIRE(std::equal(stk2.begin(), stk2.end(), result));
	}
}

TEST_CASE("Test stack trace map 5: fast hash comparison keeps legacy id reuse")
{
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	stack_trace_map_impl impl(mem, 4, 255 * 8, 1000);

	std::vector<uint64_t> stk1, stk2;
	REQUIRE(find_colliding_stacks(1000, 3, 3, stk1, stk2, 0x9abc));
	REQUIRE(stk1 != stk2);

	int id1 = impl.fill_stack_trace(stk1.data(), stk1.size(), false, false);
	REQUIRE(id1 >= 0);

	// BPF_F_FAST_STACK_CMP compares by hash/bucket only: distinct stacks
	// still share the id and never trigger -EEXIST.
	int id2 = impl.fill_stack_trace(stk2.data(), stk2.size(), false, true);
	REQUIRE(id2 == id1);
	int id3 = impl.fill_stack_trace(stk2.data(), stk2.size(), true, true);
	REQUIRE(id3 == id1);
}

// Real multi-thread exercise of the preallocated bucket table. Each worker
// owns a disjoint range of bucket ids, so correctness checks stay
// deterministic while fills, lock-free lookups and deletes run concurrently
// on shared stripe mutexes.
TEST_CASE("Test stack trace map 6: concurrent fill, lookup and delete")
{
	constexpr uint32_t max_entries = 256;
	constexpr uint32_t max_frames = 16;
	constexpr unsigned thread_count = 8;
	constexpr uint32_t per_thread = max_entries / thread_count;

	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	stack_trace_map_impl impl(mem, 4, max_frames * sizeof(uint64_t),
				  max_entries);

	// Stacks chosen so each hashes into its owner's partition; one unique
	// stack per bucket keeps later deletes unambiguous.
	std::vector<std::vector<std::vector<uint64_t>>> stacks(thread_count);
	for (unsigned t = 0; t < thread_count; ++t) {
		std::mt19937 gen(0xC0FFEEu + t);
		std::uniform_int_distribution<uint64_t> rand(1, UINT64_MAX);
		stacks[t].resize(per_thread);
		for (uint32_t k = 0; k < per_thread; ++k) {
			uint32_t id = t * per_thread + k;
			std::vector<uint64_t> s;
			do {
				s.clear();
				size_t len = 2 + (rand(gen) % 5);
				for (size_t j = 0; j < len; ++j)
					s.push_back(rand(gen));
			} while (static_cast<uint32_t>(
					 stack_trace_map::hash_stack_frames(
						 s.data(), s.size()) %
					 max_entries) != id);
			stacks[t][k] = std::move(s);
		}
	}

	std::barrier sync(thread_count);
	std::atomic<unsigned> busy_skips(0);
	auto worker = [&](unsigned t) {
		// Concurrent fill: trylock contention may return -EBUSY, in
		// which case the event is retried instead of blocking.
		for (uint32_t k = 0; k < per_thread; ++k) {
			uint32_t id = t * per_thread + k;
			int ret;
			do {
				ret = impl.fill_stack_trace(
					stacks[t][k].data(),
					stacks[t][k].size(), true, false);
				if (ret == -EBUSY) {
					busy_skips.fetch_add(1);
					std::this_thread::yield();
				}
			} while (ret == -EBUSY);
			REQUIRE(ret == static_cast<int>(id));
		}
		sync.arrive_and_wait();

		// Concurrent lock-free lookup: content and zero padding past
		// the recorded frames must stay intact under other workers.
		for (int round = 0; round < 100; ++round) {
			for (uint32_t k = 0; k < per_thread; ++k) {
				uint32_t id = t * per_thread + k;
				auto *got = static_cast<uint64_t *>(
					impl.elem_lookup(&id));
				REQUIRE(got != nullptr);
				const auto &s = stacks[t][k];
				for (size_t j = 0; j < s.size(); ++j)
					REQUIRE(got[j] == s[j]);
				for (size_t j = s.size(); j < max_frames; ++j)
					REQUIRE(got[j] == 0);
			}
		}
		sync.arrive_and_wait();

		// Concurrent delete on disjoint buckets.
		for (uint32_t k = 0; k < per_thread; ++k) {
			uint32_t id = t * per_thread + k;
			REQUIRE(impl.elem_delete(&id) == 0);
			errno = 0;
			REQUIRE(impl.elem_lookup(&id) == nullptr);
			REQUIRE(errno == ENOENT);
		}
	};
	std::vector<std::thread> threads;
	for (unsigned t = 0; t < thread_count; ++t)
		threads.emplace_back(worker, t);
	for (auto &th : threads)
		th.join();

	// Every bucket must be empty again after the concurrent deletes.
	for (uint32_t id = 0; id < max_entries; ++id) {
		errno = 0;
		REQUIRE(impl.elem_lookup(&id) == nullptr);
		REQUIRE(errno == ENOENT);
	}
	SPDLOG_INFO("Concurrent stack trace test saw {} -EBUSY skips",
		    busy_skips.load());
}

TEST_CASE("Test stack trace map 7: same-bucket reuse, lookup and non-blocking delete")
{
	constexpr uint32_t max_entries = 64;
	constexpr uint32_t max_frames = 8;
	shm_remove remover(SHM_NAME);
	managed_shared_memory mem(create_only, SHM_NAME, 20 << 20);
	stack_trace_map_impl impl(mem, 4, max_frames * sizeof(uint64_t),
				  max_entries);

	std::vector<uint64_t> stk1, stk2;
	REQUIRE(find_colliding_stacks(max_entries, 4, 4, stk1, stk2, 0x4242));
	uint32_t target_id = static_cast<uint32_t>(
		stack_trace_map::hash_stack_frames(stk1.data(), stk1.size()) %
		max_entries);
	REQUIRE(impl.fill_stack_trace(stk1.data(), stk1.size(), true, false) ==
		static_cast<int>(target_id));

	std::atomic<bool> stop(false);
	std::atomic<unsigned> busy_helper_deletes(0);
	std::thread writer([&]() {
		for (int i = 0; i < 4000; ++i) {
			const auto &stk = (i & 1) ? stk1 : stk2;
			int ret = impl.fill_stack_trace(stk.data(), stk.size(),
							true, false);
			REQUIRE((ret == static_cast<int>(target_id) ||
				 ret == -EBUSY));
		}
		stop.store(true, std::memory_order_release);
	});
	std::thread reader([&]() {
		while (!stop.load(std::memory_order_acquire)) {
			auto *ptr = static_cast<uint64_t *>(
				impl.elem_lookup(&target_id));
			if (ptr != nullptr) {
				// Unused trailing slots stay zeroed.
				REQUIRE(ptr[max_frames - 1] == 0);
			}
		}
	});
	std::thread helper_deleter([&]() {
		while (!stop.load(std::memory_order_acquire)) {
			long ret = impl.elem_delete(&target_id, false);
			if (ret == -EBUSY)
				busy_helper_deletes.fetch_add(1);
			else
				REQUIRE((ret == 0 ||
					 (ret == -1 && errno == ENOENT)));
		}
	});
	writer.join();
	reader.join();
	helper_deleter.join();

	// Bucket remains clean and reusable after heavy same-bucket contention.
	REQUIRE(impl.fill_stack_trace(stk2.data(), stk2.size(), true, false) ==
		static_cast<int>(target_id));
	auto *final_ptr = static_cast<uint64_t *>(impl.elem_lookup(&target_id));
	REQUIRE(final_ptr != nullptr);
	REQUIRE(std::equal(stk2.begin(), stk2.end(), final_ptr));
	SPDLOG_INFO("Same-bucket helper delete saw {} -EBUSY skips",
		    busy_helper_deletes.load());
}

#if defined(__linux__)
namespace bpftime
{
struct stack_trace_map_test_access {
	static robust_shm_recovering_mutex &stripe(stack_trace_map_impl &impl,
						   uint32_t id)
	{
		return impl.stripes[id % stack_trace_map_impl::LOCK_STRIPES];
	}
};
} // namespace bpftime

TEST_CASE("Test stack trace map 8: cross-process SIGKILL recovers stripe lock")
{
	constexpr uint32_t max_entries = 64;
	constexpr uint32_t max_frames = 8;
	const char *shm_name = "test_stack_trace_map_sigkill_shm";
	shm_remove remover(shm_name);
	managed_shared_memory mem(create_only, shm_name, 20 << 20);
	auto *impl = mem.construct<stack_trace_map_impl>("stack_map")(
		mem, 4, max_frames * sizeof(uint64_t), max_entries);

	std::vector<uint64_t> stk1, stk2;
	REQUIRE(find_colliding_stacks(max_entries, 4, 4, stk1, stk2, 0x7777));
	uint32_t target_id = static_cast<uint32_t>(
		stack_trace_map::hash_stack_frames(stk1.data(), stk1.size()) %
		max_entries);

	// Each round the child dies while it holds the target bucket's stripe.
	// The parent's hot-path fill (trylock) and syscall delete (blocking
	// lock) must both recover it instead of failing or deadlocking.
	for (int round = 0; round < 5; ++round) {
		int ready[2];
		REQUIRE(pipe(ready) == 0);
		pid_t pid = fork();
		REQUIRE(pid >= 0);
		if (pid == 0) {
			close(ready[0]);
			managed_shared_memory child_mem(open_only, shm_name);
			auto *child_impl =
				child_mem.find<stack_trace_map_impl>(
					"stack_map").first;
			child_impl->fill_stack_trace(
				round % 2 ? stk2.data() : stk1.data(),
				stk1.size(), true, false);
			if (!stack_trace_map_test_access::stripe(*child_impl,
								 target_id)
				     .lock())
				_exit(1);
			char c = 1;
			if (write(ready[1], &c, 1) != 1)
				_exit(1);
			for (;;)
				pause();
		}
		close(ready[1]);
		char c = 0;
		REQUIRE(read(ready[0], &c, 1) == 1);
		close(ready[0]);
		REQUIRE(kill(pid, SIGKILL) == 0);
		int status = 0;
		REQUIRE(waitpid(pid, &status, 0) == pid);
		REQUIRE(WIFSIGNALED(status));

		int ret = impl->fill_stack_trace(stk1.data(), stk1.size(), true,
						 false);
		REQUIRE(ret == static_cast<int>(target_id));
		REQUIRE(impl->elem_delete(&target_id, true) == 0);
	}
}
#endif
