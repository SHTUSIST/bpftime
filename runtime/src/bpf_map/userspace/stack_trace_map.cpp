/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "stack_trace_map.hpp"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
using namespace bpftime;

stack_trace_map_impl::stack_trace_map_impl(
	boost::interprocess::managed_shared_memory &memory, uint32_t key_size,
	uint32_t value_size, uint32_t max_entries)
	: max_entries(max_entries),
	  max_stack_entries(value_size / sizeof(uint64_t)),
	  bucket_stride(sizeof(bucket_hdr) +
			max_stack_entries * sizeof(uint64_t)),
	  buffer(memory.get_segment_manager())
{
	if (key_size != sizeof(uint32_t) ||
	    value_size % sizeof(uint64_t) != 0 || max_entries == 0) {
		SPDLOG_ERROR(
			"Invalid stack trace map key_size={} value_size={}",
			key_size, value_size);
		throw std::runtime_error("Invalid stack trace map dimensions");
	}
	// Sole SHM allocation: fixed zeroed buckets; later operations never
	// touch the segment allocator.
	buffer.resize(size_t(max_entries) * bucket_stride, 0);
}

void *stack_trace_map_impl::elem_lookup(const void *key)
{
	long index = checked_index(key);
	if (index < 0)
		return nullptr;
	if (__atomic_load_n(&bucket(index)->state, __ATOMIC_ACQUIRE) !=
	    STATE_FILLED)
		return errno = ENOENT, nullptr;
	// Frames stay zero-padded beyond the recorded count.
	return frame_area(index);
}

// Stripe-held delete; value_out applies the kernel bpf_stackmap_extract
// (delete=true) copy-and-zero-fill semantics when non-null.
int stack_trace_map_impl::remove_locked(const void *key, void *value_out,
					bool from_syscall)
{
	long index = checked_index(key);
	if (index < 0)
		return -1;
	return with_robust_shm_lock(
		true, from_syscall, stripes[index % LOCK_STRIPES],
		[&]() -> int {
			bucket_hdr *b = bucket(index);
			if (__atomic_load_n(&b->state, __ATOMIC_ACQUIRE) !=
			    STATE_FILLED)
				return errno = ENOENT, -1;
			uint64_t *src = frame_area(index);
			if (value_out) {
				uint32_t count =
					std::min(b->count, max_stack_entries);
				std::memcpy(value_out, src,
					    count * sizeof(uint64_t));
				std::memset(
					static_cast<uint8_t *>(value_out) +
						count * sizeof(uint64_t),
					0,
					(max_stack_entries - count) *
						sizeof(uint64_t));
			}
			__atomic_store_n(&b->state, STATE_FREE,
					 __ATOMIC_RELEASE);
			b->count = 0;
			std::memset(src, 0,
				    max_stack_entries * sizeof(uint64_t));
			return 0;
		},
		"stack_trace_map_delete");
}

int stack_trace_map_impl::fill_stack_trace(const uint64_t *frames,
					   size_t count, bool discard_old_one,
					   bool compare_only_by_hash) noexcept
{
	// No allocation here: every bucket is preallocated at map creation,
	// so nothing on this path throws across the JIT frames.
	uint32_t id = static_cast<uint32_t>(
		stack_trace_map::hash_stack_frames(frames, count) %
		max_entries);
	// Hot helper path: trylock only; contention fails open with -EBUSY.
	robust_shm_trylock_guard guard(stripes[id % LOCK_STRIPES]);
	if (!guard.owns_lock())
		return -EBUSY;
	bucket_hdr *b = bucket(id);
	uint64_t *dst = frame_area(id);
	uint32_t n = static_cast<uint32_t>(
		std::min(count, static_cast<size_t>(max_stack_entries)));
	if (__atomic_load_n(&b->state, __ATOMIC_ACQUIRE) == STATE_FILLED) {
		bool equals =
			compare_only_by_hash ||
			(b->count == n &&
			 (n == 0 || std::equal(frames, frames + n, dst)));
		if (equals)
			return id;
		// Kernel bpf_get_stackid(): no BPF_F_REUSE_STACKID on a
		// collision means -EEXIST and the original entry is kept.
		if (!discard_old_one)
			return -EEXIST;
	}
	__atomic_store_n(&b->state, STATE_FREE, __ATOMIC_RELEASE);
	std::memset(dst, 0, max_stack_entries * sizeof(uint64_t));
	for (uint32_t i = 0; i < n; ++i)
		__atomic_store_n(dst + i, frames[i], __ATOMIC_RELAXED);
	b->count = n;
	// One release store publishes a fully written bucket.
	__atomic_store_n(&b->state, STATE_FILLED, __ATOMIC_RELEASE);
	return id;
}
