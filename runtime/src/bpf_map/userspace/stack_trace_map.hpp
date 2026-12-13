/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _STACK_TRACE_MAP_HPP
#define _STACK_TRACE_MAP_HPP
#include <bpf_map/map_common_def.hpp>
#include <robust_shm_mutex.hpp>
#include <cstdint>
namespace bpftime
{
namespace stack_trace_map
{
static inline uint64_t hash_stack_frames(const uint64_t *frames, size_t count)
{
	using boost::hash_combine;
	size_t seed = 0;
	hash_combine(seed, count);
	for (size_t i = 0; i < count; ++i)
		hash_combine(seed, frames[i]);
	return seed;
}
} // namespace stack_trace_map
// Kernel-style (kernel/bpf/stackmap.c) preallocated table: one contiguous SHM
// buffer of fixed buckets; no allocation after construction, lock-free
// lookups, striped recoverable mutexes on writes (trylock, -EBUSY on
// contention).
class stack_trace_map_impl {
	static constexpr size_t LOCK_STRIPES = 64;
	static constexpr uint32_t STATE_FREE = 0, STATE_FILLED = 1;
	struct bucket_hdr { uint32_t state, count; };
	uint32_t max_entries, max_stack_entries;
	size_t bucket_stride;
	mutable robust_shm_recovering_mutex stripes[LOCK_STRIPES];
	bytes_vec buffer;
	bucket_hdr *bucket(uint32_t i) const noexcept
	{
		return reinterpret_cast<bucket_hdr *>(
		       const_cast<uint8_t *>(buffer.data()) +
		       size_t(i) * bucket_stride);
	}
	uint64_t *frame_area(uint32_t i) const noexcept
	{
		return reinterpret_cast<uint64_t *>(bucket(i) + 1);
	}
	long checked_index(const void *key) const
	{
		if (key == nullptr)
			return errno = EINVAL, -1;
		uint32_t index = *static_cast<const uint32_t *>(key);
		return index < max_entries ? index : (errno = ENOENT, -1);
	}
	int remove_locked(const void *key, void *value_out, bool from_syscall);
	// Unit tests hold a stripe directly to kill its owner inside the lock.
	friend struct stack_trace_map_test_access;
    public:
	// Per-bucket stripes replace the handler's global map_lock.
	static constexpr bool should_lock = false;
	stack_trace_map_impl(boost::interprocess::managed_shared_memory &memory,
			     uint32_t key_size, uint32_t value_size,
			     uint32_t max_entries);
	void *elem_lookup(const void *key);
	long elem_update(const void *, const void *, uint64_t)
	{
		SPDLOG_ERROR("You can't update a stack trace map");
		return -ENOTSUP;
	}
	long elem_delete(const void *key, bool from_syscall = true)
	{
		return remove_locked(key, nullptr, from_syscall);
	}
	int lookup_and_delete(const void *key, void *value_out,
			      bool from_syscall = false)
	{
		return remove_locked(key, value_out, from_syscall);
	}
	int map_get_next_key(const void *, void *)
	{
		SPDLOG_ERROR(
			"get_next_key is not supported by stack_trace_map");
		return errno = ENOTSUP, -1;
	}
	int fill_stack_trace(const uint64_t *frames, size_t count,
			     bool discard_old_one,
			     bool compare_only_by_hash) noexcept;
};
} // namespace bpftime
#endif
