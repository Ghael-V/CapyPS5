// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "kernel/memory.h"
#include "common/debugFlags.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "common/virtualMemory.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "libs/errno.h"
#include "libs/libs.h"

#if defined(__ANDROID__)
#include <android/log.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <magic_enum.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h> // IWYU pragma: keep
#ifndef MEM_RESERVE_PLACEHOLDER
#define MEM_RESERVE_PLACEHOLDER 0x00040000
#endif
#ifndef MEM_REPLACE_PLACEHOLDER
#define MEM_REPLACE_PLACEHOLDER 0x00004000
#endif
#ifndef MEM_PRESERVE_PLACEHOLDER
#define MEM_PRESERVE_PLACEHOLDER 0x00000002
#endif
#ifndef MEM_COALESCE_PLACEHOLDERS
#define MEM_COALESCE_PLACEHOLDERS 0x00000001
#endif
#elif KYTY_PLATFORM == KYTY_PLATFORM_LINUX
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace Libs::LibKernel::Memory {

namespace VirtualMemory = Common::VirtualMemory;

LIB_NAME("libkernel", "libkernel");

constexpr int PROT_CPU_READ  = 0x01;
constexpr int PROT_CPU_WRITE = 0x02;
constexpr int PROT_CPU_EXEC  = 0x04;
constexpr int PROT_GPU_READ  = 0x10;
constexpr int PROT_GPU_WRITE = 0x20;

enum class GpuAccessMode { NoAccess, Read, Write, ReadWrite };

constexpr uint64_t PAGE_TABLE_POOL_SIZE       = 4ull * 1024ull * 1024ull * 1024ull;
constexpr uint64_t PAGE_TABLE_GRANULARITY     = 2ull * 1024ull * 1024ull;
constexpr uint64_t PAGE_DIRECTORY_GRANULARITY = 1024ull * 1024ull * 1024ull;
constexpr int      PAGE_TABLE_POOL_ENTRIES =
    static_cast<int>(PAGE_TABLE_POOL_SIZE / PAGE_TABLE_GRANULARITY);
constexpr uint64_t DEFAULT_FLEXIBLE_MEMORY_SIZE = 1ull * 1024ull * 1024ull * 1024ull;

static uint64_t                      g_flexible_memory_size        = DEFAULT_FLEXIBLE_MEMORY_SIZE;
static bool                          g_flexible_memory_size_frozen = false;
// Direct memory reported to the game, 0 for all of the backing (see ConfigurePs4DirectMemory).
static uint64_t                      g_direct_memory_limit         = 0;
static Graphics::RenderContext*       g_gpu_resources               = nullptr;

static Graphics::RenderContext& GetGpuResources() {
	EXIT_IF(g_gpu_resources == nullptr);
	return *g_gpu_resources;
}

static bool IsGpuAddressRange(uint64_t vaddr, uint64_t size) {
	return Graphics::GuestRange {vaddr, size}.Valid();
}

// While KernelBatchMap2 runs on this thread: the host ranges it already took off the GPU in one
// batch and that nothing has mapped again since. Unmaps inside them have nothing left to do.
static thread_local Graphics::RangeSet* t_batch_gpu_unmapped = nullptr;

static void MapGpuRange(uint64_t vaddr, uint64_t size) {
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) {
		return;
	}
	if (t_batch_gpu_unmapped != nullptr) {
		t_batch_gpu_unmapped->Subtract(vaddr, size);
	}
	GetGpuResources().MapMemory(vaddr, size);
}

static void UnmapGpuRange(uint64_t vaddr, uint64_t size, bool discard = false, int caller = __builtin_LINE()) {
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) {
		return;
	}
	if (t_batch_gpu_unmapped != nullptr && t_batch_gpu_unmapped->Intersects(vaddr, size)) {
		// The batch unmap kept the contents, which also covers a discarding unmap.
		const bool done = t_batch_gpu_unmapped->Contains(vaddr, size);
		t_batch_gpu_unmapped->Subtract(vaddr, size);
		if (done) {
			return;
		}
	}
#if defined(__ANDROID__)
	{
		static Common::DebugFlags::CachedValue unmap_log("debug.capy.unmap_log", 0);
		if (unmap_log.Get() != 0) {
			__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Unmap", "gpu unmap 0x%llx+0x%llx from line %d",
			                    static_cast<unsigned long long>(vaddr), static_cast<unsigned long long>(size), caller);
		}
	}
#endif
	GetGpuResources().UnmapMemory(vaddr, size, discard);
}

static bool DecodeMemoryProtection(int prot, VirtualMemory::Mode* mode, GpuAccessMode* gpu_mode) {
	EXIT_IF(mode == nullptr);
	EXIT_IF(gpu_mode == nullptr);

	bool cpu_read  = (prot & PROT_CPU_READ) != 0;
	bool cpu_write = (prot & PROT_CPU_WRITE) != 0;
	bool cpu_exec  = (prot & PROT_CPU_EXEC) != 0;
	bool gpu_read  = (prot & PROT_GPU_READ) != 0;
	bool gpu_write = (prot & PROT_GPU_WRITE) != 0;

	if ((prot &
	     (PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC | PROT_GPU_READ | PROT_GPU_WRITE)) == 0 &&
	    prot != 0) {
		return false;
	}

	if (gpu_read && gpu_write) {
		*gpu_mode = GpuAccessMode::ReadWrite;
	} else if (gpu_read) {
		*gpu_mode = GpuAccessMode::Read;
	} else if (gpu_write) {
		*gpu_mode = GpuAccessMode::Write;
	} else {
		*gpu_mode = GpuAccessMode::NoAccess;
	}

	bool host_read  = cpu_read || gpu_read;
	bool host_write = cpu_write || gpu_write;

	if (host_write) {
		host_read = true;
	}

	*mode = VirtualMemory::Mode::NoAccess;
	if (cpu_exec) {
		*mode = (host_write ? VirtualMemory::Mode::ExecuteReadWrite
		                    : (host_read ? VirtualMemory::Mode::ExecuteRead
		                                 : VirtualMemory::Mode::Execute));
	} else if (host_write) {
		*mode = VirtualMemory::Mode::ReadWrite;
	} else if (host_read) {
		*mode = VirtualMemory::Mode::Read;
	}

	return true;
}

static void CopyVirtualRangeName(char* dst, const char* name) {
	EXIT_IF(dst == nullptr);

	std::memset(dst, 0, KERNEL_MAXIMUM_NAME_LENGTH);

	if (name != nullptr) {
		std::strncpy(dst, name, KERNEL_MAXIMUM_NAME_LENGTH - 1);
	}
}

static bool VirtualRangesOverlap(uint64_t left_start, uint64_t left_size, uint64_t right_start,
                                 uint64_t right_size) {
	if (left_size == 0 || right_size == 0) {
		return false;
	}

	auto left_end = (UINT64_MAX - left_start < left_size ? UINT64_MAX : left_start + left_size);
	auto right_end =
	    (UINT64_MAX - right_start < right_size ? UINT64_MAX : right_start + right_size);

	return left_start < right_end && right_start < left_end;
}

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
static uint32_t        g_test_backing_store_unmaps_before_failure = UINT32_MAX;
static callback_func_t g_test_before_backing_map                   = nullptr;
static callback_func_t g_test_backing_read                         = nullptr;
#endif

static void NotifyGuestProtection(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode);

// Guest address folding: a 48-bit guest layout (Unreal Engine 4 reserves 512 GiB and uses its last
// GiB) on a 39-bit host. While enabled, the JIT masks every guest data address with this mask and
// the memory calls below fold their addresses the same way; the guest keeps its unfolded pointers.
static std::atomic<uint64_t> g_address_fold_mask {0};
static AddressFoldHook       g_address_fold_hook = nullptr;
// Guest window remap for a 40-bit guest layout (see EnableGuestRemap): one int64 delta per 2 MiB
// chunk of the PS4 user space, which the JIT reads at the table's fixed address. Emulator blocks
// are handed out per 1 GiB window.
static constexpr uint32_t   RemapShift       = 30;
static constexpr uint64_t   RemapWindowSize  = 1ull << RemapShift;
static constexpr uint32_t   RemapWindows     = 1024;
static constexpr uint32_t   RemapChunkShift  = 21;
static constexpr uint32_t   RemapChunks      = 1u << (40u - RemapChunkShift);
// Windows from here on (0x4000000000) lie outside the guest-owned space and get emulator blocks.
static constexpr uint32_t   RemapFirstWindow = 0x100;
static std::atomic<int64_t*> g_remap_table {nullptr};
static AddressFoldHook       g_remap_hook = nullptr;

static uint64_t RemapDelta(uint64_t vaddr) {
	auto* table = g_remap_table.load(std::memory_order_acquire);
	return table == nullptr ? 0u
	                        : static_cast<uint64_t>(__atomic_load_n(
	                              &table[(vaddr >> RemapChunkShift) & (RemapChunks - 1u)], __ATOMIC_RELAXED));
}

static uint64_t FoldWithMask(uint64_t vaddr, uint64_t mask) {
	return g_remap_table.load(std::memory_order_relaxed) != nullptr ? vaddr + RemapDelta(vaddr)
	                                                                : vaddr & mask;
}

uint64_t FoldGuestAddress(uint64_t vaddr) {
	const auto mask = g_address_fold_mask.load(std::memory_order_relaxed);
	if (mask == 0) {
		return vaddr;
	}
	if (g_remap_table.load(std::memory_order_relaxed) != nullptr) {
		return vaddr < (1ull << 40u) ? vaddr + RemapDelta(vaddr) : vaddr & mask;
	}
	return vaddr > mask ? vaddr & mask : vaddr;
}

void SetGuestRemapHook(AddressFoldHook hook) {
	g_remap_hook = hook;
}

void SetAddressFoldHook(AddressFoldHook hook) {
	g_address_fold_hook = hook;
}

void SetAddressFoldMask(uint64_t mask) {
	g_address_fold_mask.store(mask, std::memory_order_relaxed);
}

static constexpr uint32_t                                 MaxFoldWindows = 16;
static std::array<std::pair<uint64_t, uint64_t>, MaxFoldWindows> g_fold_windows {};
static std::atomic<uint32_t>                              g_fold_window_count {0};

void RegisterFoldWindow(uint64_t start, uint64_t size) {
	const auto index = g_fold_window_count.load(std::memory_order_relaxed);
	if (index >= MaxFoldWindows) {
		return;
	}
	g_fold_windows[index] = {start, size};
	g_fold_window_count.store(index + 1u, std::memory_order_release);
}

bool HasFoldWindows() {
	return g_fold_window_count.load(std::memory_order_relaxed) != 0 ||
	       g_remap_table.load(std::memory_order_relaxed) != nullptr;
}

static uint64_t RemapHleArgument(uint64_t value);

uint64_t FoldHleArgument(uint64_t value) {
	if (g_remap_table.load(std::memory_order_relaxed) != nullptr) {
		return RemapHleArgument(value);
	}
	// Every window lies above the mask, so most arguments (small values, folded pointers) leave
	// at once; this runs for all 16 argument slots of every emulator call.
	const auto mask = g_address_fold_mask.load(std::memory_order_relaxed);
	if (value <= mask) {
		return value;
	}
	const auto count = g_fold_window_count.load(std::memory_order_acquire);
	for (uint32_t i = 0; i < count; i++) {
		const auto& [start, size] = g_fold_windows[i];
		if (value - start < size) {
			return FoldWithMask(value, mask);
		}
	}
	return value;
}

// ReadGuestMemory checks readability with process_vm_readv, one syscall per read; the shader
// resource walker reads small descriptors thousands of times per frame (27 % of the GPU thread
// in Castlevania). Pages that read fine are remembered per thread and read with memcpy until the
// guest unmaps or reprotects memory. Tracker protections need no invalidation: a cached page the
// tracker made no-access faults into the GPU fault handler, as the fallback below already does.
static std::atomic<uint64_t> g_guest_read_generation {1};

static void InvalidateGuestReadCache() {
	g_guest_read_generation.fetch_add(1, std::memory_order_release);
}

namespace {
struct GuestReadCache {
	static constexpr uint32_t Slots = 512;
	uint64_t                  generation = 0;
	std::array<uint64_t, Slots> pages {};
};
thread_local GuestReadCache t_guest_read_cache;
} // namespace

#include "memoryAddressSpace.inc"

enum class VirtualRangeType {
	Reserved,
	PoolReserved,
	Direct,
	Flexible,
	Pooled,
	Stack,
	Code,
	Runtime,
};

static bool IsReservedRangeType(VirtualRangeType type) {
	return type == VirtualRangeType::Reserved || type == VirtualRangeType::PoolReserved;
}

static bool IsPooledRangeType(VirtualRangeType type) {
	return type == VirtualRangeType::Pooled || type == VirtualRangeType::PoolReserved;
}

static bool IsCommittedRangeType(VirtualRangeType type) {
	return !IsReservedRangeType(type);
}

static bool IsPrivateCommittedRangeType(VirtualRangeType type) {
	return type == VirtualRangeType::Stack || type == VirtualRangeType::Code ||
	       type == VirtualRangeType::Runtime;
}

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
static bool g_test_fail_next_range_replace = false;
#endif

class VirtualRanges {
public:
	struct Range {
		uint64_t         start          = 0;
		uint64_t         size           = 0;
		uint64_t         offset         = 0;
		int              protection     = 0;
		int              memory_type    = 0;
		VirtualRangeType type           = VirtualRangeType::Reserved;
		bool             disallow_merge = false;
		char             name[KERNEL_MAXIMUM_NAME_LENGTH];
	};

	bool Add(uint64_t start, uint64_t size, uint64_t offset, int protection, int memory_type,
	         VirtualRangeType type, const char* name, bool disallow_merge = false) {
		Common::LockGuard lock(m_mutex);

		if (start == 0 || size == 0) {
			return false;
		}
		auto position = LowerBound(start);
		if ((position != m_ranges.end() &&
		     VirtualRangesOverlap(start, size, position->start, position->size)) ||
		    (position != m_ranges.begin() &&
		     VirtualRangesOverlap(start, size, std::prev(position)->start,
		                          std::prev(position)->size))) {
			return false;
		}

		Range r {};
		r.start          = start;
		r.size           = size;
		r.offset         = offset;
		r.protection     = protection;
		r.memory_type    = memory_type;
		r.type           = type;
		r.disallow_merge = disallow_merge;
		CopyVirtualRangeName(r.name, name);
		const auto index = static_cast<size_t>(position - m_ranges.begin());
		m_ranges.insert(position, r);
		MergeAroundUnlocked(index);
		return true;
	}

	bool Remove(uint64_t start, uint64_t size) {
		Common::LockGuard lock(m_mutex);

		auto position = LowerBound(start);
		if (position != m_ranges.end() && position->start == start && position->size == size) {
			m_ranges.erase(position);
			return true;
		}
		auto removed = RemoveUnlocked(start, size);
		MergeUnlocked();
		return removed;
	}

	bool HasOverlap(uint64_t start, uint64_t size) {
		Common::LockGuard lock(m_mutex);

		return FindOverlap(start, size) != nullptr;
	}

	// Like HasOverlap, but ignores the emulator's own "remap" reservations: a guest window above
	// the guest-owned space keeps its host block reserved while the guest has nothing mapped there,
	// so it must not count as a guest mapping for MAP_NO_OVERWRITE.
	bool HasGuestOverlap(uint64_t start, uint64_t size) {
		Common::LockGuard lock(m_mutex);

		for (const auto& range: m_ranges) {
			if (!VirtualRangesOverlap(start, size, range.start, range.size)) {
				continue;
			}
			if (range.type != VirtualRangeType::Reserved ||
			    std::strncmp(range.name, "remap", KERNEL_MAXIMUM_NAME_LENGTH) != 0) {
				return true;
			}
		}
		return false;
	}

	bool QueryOverlap(uint64_t start, uint64_t size, Range* out) {
		EXIT_IF(out == nullptr);
		Common::LockGuard lock(m_mutex);

		const auto* overlap = FindOverlap(start, size);
		if (overlap == nullptr) {
			return false;
		}
		*out = *overlap;
		return true;
	}

	bool ReleaseReserved(uint64_t start, uint64_t size) {
		Common::LockGuard lock(m_mutex);

		for (size_t index = 0; index < m_ranges.size(); index++) {
			auto& r = m_ranges[index];
			if (r.start == start && r.size == size && IsReservedRangeType(r.type)) {
				m_ranges.erase(m_ranges.begin() + static_cast<std::ptrdiff_t>(index));
				return true;
			}
		}
		return true;
	}

	bool ReplaceSpan(uint64_t start, uint64_t size, VirtualRangeType expected_type,
	                 uint64_t offset, int protection, int memory_type, VirtualRangeType type,
	                 const char* name, bool disallow_merge = false) {
		Common::LockGuard lock(m_mutex);

		if (start == 0 || size == 0 || size > UINT64_MAX - start) {
			return false;
		}

		auto current = start;
		const auto end = start + size;
		while (current < end) {
			const Range* candidate = nullptr;
			for (const auto& r: m_ranges) {
				if (r.type == expected_type && current >= r.start &&
				    current < End(r.start, r.size)) {
					candidate = &r;
					break;
				}
			}
			if (candidate == nullptr) {
				return false;
			}
			current = std::min(end, End(candidate->start, candidate->size));
		}

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
		if (g_test_fail_next_range_replace) {
			g_test_fail_next_range_replace = false;
			return false;
		}
#endif
		Range replacement {};
		replacement.start          = start;
		replacement.size           = size;
		replacement.offset         = offset;
		replacement.protection     = protection;
		replacement.memory_type    = memory_type;
		replacement.type           = type;
		replacement.disallow_merge = disallow_merge;
		CopyVirtualRangeName(replacement.name, name);
		RemoveUnlocked(start, size);
		auto position = LowerBound(start);
		const auto index = static_cast<size_t>(position - m_ranges.begin());
		m_ranges.insert(position, replacement);
		MergeAroundUnlocked(index);
		return true;
	}

	void Rename(uint64_t start, uint64_t size, const char* name) {
		Common::LockGuard lock(m_mutex);

		auto position = LowerBound(start);
		if (position != m_ranges.end() && position->start == start && position->size == size) {
			CopyVirtualRangeName(position->name, name);
			MergeAroundUnlocked(static_cast<size_t>(position - m_ranges.begin()));
			return;
		}
		EditUnlocked(start, size, [name](Range* r) { CopyVirtualRangeName(r->name, name); });
	}

	void Protect(uint64_t start, uint64_t size, int protection) {
		Common::LockGuard lock(m_mutex);

		EditUnlocked(start, size, [protection](Range* r) { r->protection = protection; });
	}

	bool Query(uint64_t addr, int flags, Range* out) {
		EXIT_IF(out == nullptr);

		Common::LockGuard lock(m_mutex);

		auto next = std::upper_bound(
		    m_ranges.begin(), m_ranges.end(), addr,
		    [](uint64_t value, const Range& range) { return value < range.start; });
		if (next != m_ranges.begin()) {
			auto current = std::prev(next);
			if (addr < End(current->start, current->size)) {
				*out = *current;
				return true;
			}
		}
		if (flags != 1 || next == m_ranges.end()) {
			return false;
		}

		*out = *next;
		return true;
	}

	// Ranges overlapping the span, clipped to it; holes are skipped. Returns the bytes covered.
	uint64_t QueryFragments(uint64_t start, uint64_t size, std::vector<Range>* out) {
		EXIT_IF(out == nullptr);

		Common::LockGuard lock(m_mutex);
		out->clear();
		if (start == 0 || size == 0 || size > UINT64_MAX - start) {
			return 0;
		}
		const auto end     = start + size;
		uint64_t   covered = 0;
		for (const auto& range: m_ranges) {
			const auto range_end = End(range.start, range.size);
			if (range_end <= start) {
				continue;
			}
			if (range.start >= end) {
				break;
			}
			Range part = range;
			part.start = std::max(start, range.start);
			part.size  = std::min(end, range_end) - part.start;
			if (part.type == VirtualRangeType::Direct) {
				part.offset += part.start - range.start;
			}
			covered += part.size;
			out->push_back(part);
		}
		return covered;
	}

	bool QuerySpan(uint64_t start, uint64_t size, std::vector<Range>* out) {
		EXIT_IF(out == nullptr);

		Common::LockGuard lock(m_mutex);
		out->clear();
		if (start == 0 || size == 0 || size > UINT64_MAX - start) {
			return false;
		}

		const auto end     = start + size;
		auto       current = start;
		for (const auto& range: m_ranges) {
			const auto range_end = End(range.start, range.size);
			if (range_end <= current) {
				continue;
			}
			if (range.start > current) {
				break;
			}

			Range part = range;
			part.start = current;
			part.size  = std::min(end, range_end) - current;
			if (part.type == VirtualRangeType::Direct) {
				part.offset += current - range.start;
			}
			out->push_back(part);
			current += part.size;
			if (current == end) {
				return true;
			}
		}

		out->clear();
		return false;
	}

	uint64_t ClampRangeSize(uint64_t virtual_addr, uint64_t size) {
		Common::LockGuard lock(m_mutex);

		if (virtual_addr == 0 || size == 0 || size > UINT64_MAX - virtual_addr) {
			return 0;
		}

		auto vma = std::upper_bound(
		    m_ranges.begin(), m_ranges.end(), virtual_addr,
		    [](uint64_t value, const Range& range) { return value < range.start; });
		if (vma == m_ranges.begin()) {
			return 0;
		}
		--vma;

		const auto vma_end = End(vma->start, vma->size);
		if (virtual_addr < vma->start || virtual_addr >= vma_end ||
		    !IsCommittedRangeType(vma->type)) {
			return 0;
		}

		uint64_t clamped_size = std::min(size, vma_end - virtual_addr);
		uint64_t expected     = virtual_addr + clamped_size;
		++vma;

		while (vma != m_ranges.end() && vma->start == expected && IsCommittedRangeType(vma->type) &&
		       clamped_size < size) {
			const auto chunk = std::min(size - clamped_size, vma->size);
			clamped_size += chunk;
			expected += chunk;
			++vma;
		}

		return clamped_size;
	}

	struct PageTables {
		uint64_t cpu = 0;
		uint64_t gpu = 0;
	};

	// Counted the way a PS5 does (firmware 13.60): one CPU table per 2 MiB block that holds a
	// committed mapping, whatever its protection; one GPU table per 1 GiB region that holds a GPU
	// mapping plus one per 2 MiB block of it, except blocks that lie inside direct memory at a
	// 2 MiB aligned physical address (large pages). Several ranges in one block count it once.
	PageTables CountPageTables() {
		Common::LockGuard lock(m_mutex);

		PageTables tables;
		Range      direct {};
		uint64_t   next_cpu       = 0;
		uint64_t   next_gpu       = 0;
		uint64_t   next_directory = 0;
		const auto count_new      = [](const Range& range, uint64_t granularity, uint64_t& next) {
			const auto first = std::max(range.start / granularity, next);
			next             = std::max(next, (End(range.start, range.size) - 1) / granularity + 1);
			return next - first;
		};
		for (const auto& range: m_ranges) {
			if (!IsCommittedRangeType(range.type) || range.size == 0) {
				continue;
			}
			tables.cpu += count_new(range, PAGE_TABLE_GRANULARITY, next_cpu);
			if ((range.protection & (PROT_GPU_READ | PROT_GPU_WRITE)) == 0) {
				continue;
			}
			tables.gpu += count_new(range, PAGE_DIRECTORY_GRANULARITY, next_directory) +
			              count_new(range, PAGE_TABLE_GRANULARITY, next_gpu);
			if (ContinuesDirectMemory(direct, range)) {
				direct.size += range.size;
			} else {
				tables.gpu -= CountLargePages(direct);
				direct = range;
			}
		}
		tables.gpu -= CountLargePages(direct);
		return tables;
	}

private:
	static uint64_t End(uint64_t start, uint64_t size) {
		return (UINT64_MAX - start < size ? UINT64_MAX : start + size);
	}

	static bool ContinuesDirectMemory(const Range& left, const Range& right) {
		constexpr int gpu_access = PROT_GPU_READ | PROT_GPU_WRITE;
		return left.type == VirtualRangeType::Direct && right.type == VirtualRangeType::Direct &&
		       End(left.start, left.size) == right.start &&
		       left.offset + left.size == right.offset && left.memory_type == right.memory_type &&
		       (left.protection & gpu_access) == (right.protection & gpu_access);
	}

	static uint64_t CountLargePages(const Range& range) {
		if (range.type != VirtualRangeType::Direct ||
		    range.start % PAGE_TABLE_GRANULARITY != range.offset % PAGE_TABLE_GRANULARITY) {
			return 0;
		}
		const auto first = (range.start + PAGE_TABLE_GRANULARITY - 1) / PAGE_TABLE_GRANULARITY;
		const auto end   = End(range.start, range.size) / PAGE_TABLE_GRANULARITY;
		return end > first ? end - first : 0;
	}

	static bool SameMergeKey(const Range& left, const Range& right) {
		if (left.disallow_merge || right.disallow_merge || left.type == VirtualRangeType::Direct ||
		    right.type == VirtualRangeType::Direct) {
			return false;
		}

		return left.type == right.type && left.protection == right.protection &&
		       left.memory_type == right.memory_type &&
		       std::strncmp(left.name, right.name, KERNEL_MAXIMUM_NAME_LENGTH) == 0;
	}

	static void AddPiece(std::vector<Range>* ranges, const Range& source, uint64_t start,
	                     uint64_t end) {
		EXIT_IF(ranges == nullptr);

		if (end <= start) {
			return;
		}

		Range piece = source;
		piece.start = start;
		piece.size  = end - start;
		if (piece.type == VirtualRangeType::Direct) {
			piece.offset += start - source.start;
		}
		ranges->push_back(piece);
	}

	std::vector<Range>::iterator LowerBound(uint64_t start) {
		return std::lower_bound(
		    m_ranges.begin(), m_ranges.end(), start,
		    [](const Range& range, uint64_t value) { return range.start < value; });
	}

	void MergeAroundUnlocked(size_t index) {
		if (index >= m_ranges.size()) {
			return;
		}
		if (index != 0) {
			auto& previous = m_ranges[index - 1];
			auto& current  = m_ranges[index];
			if (End(previous.start, previous.size) == current.start &&
			    SameMergeKey(previous, current)) {
				previous.size += current.size;
				m_ranges.erase(m_ranges.begin() + static_cast<std::ptrdiff_t>(index));
				index--;
			}
		}
		while (index + 1 < m_ranges.size()) {
			auto& current = m_ranges[index];
			auto& next    = m_ranges[index + 1];
			if (End(current.start, current.size) != next.start || !SameMergeKey(current, next)) {
				break;
			}
			current.size += next.size;
			m_ranges.erase(m_ranges.begin() + static_cast<std::ptrdiff_t>(index + 1));
		}
	}

	template <typename EditFunc>
	void EditUnlocked(uint64_t start, uint64_t size, EditFunc edit) {
		if (size == 0) {
			return;
		}

		std::vector<Range> out;
		auto               edit_end = End(start, size);

		for (const auto& r: m_ranges) {
			auto r_end = End(r.start, r.size);
			if (!VirtualRangesOverlap(start, size, r.start, r.size)) {
				out.push_back(r);
				continue;
			}

			auto mid_start = std::max(start, r.start);
			auto mid_end   = std::min(edit_end, r_end);

			AddPiece(&out, r, r.start, mid_start);

			Range mid = r;
			mid.start = mid_start;
			mid.size  = mid_end - mid_start;
			if (mid.type == VirtualRangeType::Direct) {
				mid.offset += mid_start - r.start;
			}
			edit(&mid);
			out.push_back(mid);

			AddPiece(&out, r, mid_end, r_end);
		}

		m_ranges = out;
		MergeUnlocked();
	}

	bool RemoveUnlocked(uint64_t start, uint64_t size) {
		if (size == 0) {
			return false;
		}

		std::vector<Range> out;
		bool               removed = false;
		auto               rem_end = End(start, size);

		for (const auto& r: m_ranges) {
			auto r_end = End(r.start, r.size);
			if (!VirtualRangesOverlap(start, size, r.start, r.size)) {
				out.push_back(r);
				continue;
			}

			removed = true;
			AddPiece(&out, r, r.start, std::max(start, r.start));
			AddPiece(&out, r, std::min(rem_end, r_end), r_end);
		}

		m_ranges = out;
		return removed;
	}

	void MergeUnlocked() {
		if (m_ranges.size() < 2) {
			return;
		}

		std::sort(m_ranges.begin(), m_ranges.end(),
		          [](const Range& left, const Range& right) { return left.start < right.start; });

		std::vector<Range> merged;
		for (const auto& r: m_ranges) {
			if (!merged.empty()) {
				auto& last = merged[merged.size() - 1];
				if (End(last.start, last.size) == r.start && SameMergeKey(last, r)) {
					last.size += r.size;
					continue;
				}
			}
			merged.push_back(r);
		}
		m_ranges = merged;
	}

	Range* FindOverlap(uint64_t start, uint64_t size) {
		auto position = LowerBound(start);
		if (position != m_ranges.end() &&
		    VirtualRangesOverlap(start, size, position->start, position->size)) {
			return &*position;
		}
		if (position != m_ranges.begin()) {
			auto previous = std::prev(position);
			if (VirtualRangesOverlap(start, size, previous->start, previous->size)) {
				return &*previous;
			}
		}
		return nullptr;
	}

	std::vector<Range> m_ranges;
	Common::Mutex      m_mutex;
};

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
static uint32_t g_test_physical_memory_unmaps_before_failure = UINT32_MAX;
static bool     g_test_fail_next_fixed_reserve_range_add     = false;
#endif

class PhysicalMemory {
public:
	enum class AllocationKind { Direct, Pooled, Automatic };
	using PhysicalRanges = std::vector<std::pair<uint64_t, uint64_t>>;

	struct AllocatedBlock {
		uint64_t            start_addr;
		uint64_t            size;
		uint64_t            map_vaddr;
		uint64_t            map_size;
		uint64_t            host_vaddr;
		uint64_t            host_size;
		int                 prot;
		VirtualMemory::Mode mode;
		GpuAccessMode       gpu_mode;
		int                 memory_type;
		AllocationKind      kind;
		char                name[KERNEL_MAXIMUM_NAME_LENGTH];
	};

	PhysicalMemory() {
		EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
		m_free.emplace(0, Size());
	}
	virtual ~PhysicalMemory() = default;

	KYTY_CLASS_NO_COPY(PhysicalMemory);

#if defined(__ANDROID__) || defined(ANDROID) || defined(KYTY_PLATFORM_ANDROID)
	// Same size as the PS5: Asterix & Obelix XXL2 allocates 8.5 GiB of direct memory and crashed
	// with the 8 GiB used before. The backing is a sparse memfd, so only touched pages cost RAM.
	// `setprop debug.capy.direct_mem_mb N` overrides it (read once at start).
	static uint64_t TotalSize() {
		static const uint64_t size = [] {
			Common::DebugFlags::CachedValue mb("debug.capy.direct_mem_mb", 13824);
			return static_cast<uint64_t>(std::clamp<int64_t>(mb.Get(), 4096, 13824)) * 1024 * 1024;
		}();
		return size;
	}
#else
	static constexpr uint64_t TotalSize() { return static_cast<uint64_t>(13824) * 1024 * 1024; }
#endif
	static uint64_t           Size() {
		EXIT_IF(g_flexible_memory_size >= TotalSize());
		const uint64_t size = TotalSize() - g_flexible_memory_size;
		return g_direct_memory_limit != 0 ? std::min(size, g_direct_memory_limit) : size;
	}

	bool Alloc(uint64_t search_start, uint64_t search_end, size_t len, size_t alignment,
	           uint64_t* phys_addr_out, int memory_type,
	           AllocationKind kind = AllocationKind::Direct);
	bool ReserveAutomatic(uint64_t size, PhysicalRanges* ranges);
	void RestoreAutomatic(const PhysicalRanges& ranges);
	bool Available(uint64_t search_start, uint64_t search_end, size_t alignment,
	               uint64_t* phys_addr_out, uint64_t* size_out);
	bool Release(uint64_t start, size_t len, uint64_t* vaddr, uint64_t* size,
	             GpuAccessMode* gpu_mode);
	bool Map(uint64_t vaddr, uint64_t phys_addr, size_t len, int prot, VirtualMemory::Mode mode,
	         GpuAccessMode gpu_mode, const char* name, int memory_type);
	bool Unmap(uint64_t vaddr, uint64_t size, GpuAccessMode* gpu_mode,
	           uint64_t* host_vaddr_to_release = nullptr);
	bool Find(uint64_t vaddr, uint64_t* base_addr, size_t* len, int* prot,
	          VirtualMemory::Mode* mode, GpuAccessMode* gpu_mode);
	bool Find(uint64_t phys_addr, bool next, PhysicalMemory::AllocatedBlock* out);
	bool CanMapDirect(uint64_t phys_addr, size_t len);
	// Lowers Size() to `size`; fails if anything is allocated above it.
	bool Shrink(uint64_t size);
	// The allocations around [phys_addr, phys_addr + len), for failure reports.
	std::string DescribeSpan(uint64_t phys_addr, uint64_t len);
	bool ReleasePoolExpansion(uint64_t phys_addr, size_t len);
	bool GetAllocatedSpan(uint64_t phys_addr, size_t len, bool skip_gaps,
	                      std::vector<AllocatedBlock>* blocks, bool allow_pooled = false);
	std::vector<AllocatedBlock> FindMappings(uint64_t phys_addr, size_t len);
	void ProtectMapping(uint64_t vaddr, uint64_t size, int prot, VirtualMemory::Mode mode,
	                    GpuAccessMode gpu_mode);
	void SetVirtualRangeName(uint64_t vaddr, uint64_t len, const char* name);

	[[nodiscard]] Common::Mutex&                            GetMutex() { return m_mutex; }
	[[nodiscard]] const std::map<uint64_t, AllocatedBlock>& GetPhysicalBlocks() const {
		return m_physical;
	}
	[[nodiscard]] const std::vector<AllocatedBlock>& GetMappings() const { return m_mappings; }

private:
	static void RemoveFreeRange(std::map<uint64_t, uint64_t>& ranges, uint64_t start,
	                            uint64_t size);
	static void AddFreeRange(std::map<uint64_t, uint64_t>& ranges, uint64_t start, uint64_t size);
	void        ReclaimAutomatic(uint64_t start, uint64_t size);

	std::map<uint64_t, AllocatedBlock> m_physical;
	std::map<uint64_t, uint64_t>       m_free;
	std::map<uint64_t, uint64_t>       m_automatic_free;
	std::vector<AllocatedBlock>        m_mappings;
	Common::Mutex                      m_mutex;
};

class FlexibleMemory {
public:
	struct AllocatedBlock {
		uint64_t            map_vaddr;
		uint64_t            map_size;
		uint64_t            backing_offset;
		uint64_t            host_vaddr;
		uint64_t            host_size;
		int                 prot;
		VirtualMemory::Mode mode;
		GpuAccessMode       gpu_mode;
		char                name[KERNEL_MAXIMUM_NAME_LENGTH];
	};

	FlexibleMemory() {
		EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
		m_free.emplace(PhysicalMemory::Size(), Size());
	}
	virtual ~FlexibleMemory() = default;

	KYTY_CLASS_NO_COPY(FlexibleMemory);

	static uint64_t Size() { return g_flexible_memory_size; }
	uint64_t        Available();

	bool Map(uint64_t vaddr, size_t len, int prot, VirtualMemory::Mode mode, GpuAccessMode gpu_mode,
	         const char* name);
	bool Unmap(uint64_t vaddr, uint64_t size, GpuAccessMode* gpu_mode,
	           uint64_t* host_vaddr_to_release = nullptr);
	bool Find(uint64_t vaddr, uint64_t* base_addr, size_t* len, int* prot,
	          VirtualMemory::Mode* mode, GpuAccessMode* gpu_mode);
	bool Snapshot(uint64_t vaddr, uint64_t size, std::vector<AllocatedBlock>* blocks);
	bool Restore(const std::vector<AllocatedBlock>& blocks);
	void Protect(uint64_t vaddr, uint64_t size, int prot, VirtualMemory::Mode mode,
	             GpuAccessMode gpu_mode);
	void SetVirtualRangeName(uint64_t vaddr, uint64_t len, const char* name);

	[[nodiscard]] Common::Mutex&                     GetMutex() { return m_mutex; }
	[[nodiscard]] const std::vector<AllocatedBlock>& GetBlocks() const { return m_allocated; }

private:
	void ConsumeFreeRange(std::map<uint64_t, uint64_t>::iterator range, uint64_t start,
	                      uint64_t size);
	void AddFreeRange(uint64_t start, uint64_t size);

	std::vector<AllocatedBlock>  m_allocated;
	std::map<uint64_t, uint64_t> m_free;
	uint64_t                     m_allocated_total = 0;
	Common::Mutex                m_mutex;
};

class PooledMemory {
public:
	struct Mapping {
		uint64_t      vaddr;
		uint64_t      size;
		uint64_t      phys_addr;
		GpuAccessMode gpu_mode;
	};

	void                   Expand(uint64_t phys_addr, uint64_t size);
	bool                   ReleaseExpansion(uint64_t phys_addr, uint64_t size);
	bool                   Allocate(uint64_t vaddr, uint64_t size, GpuAccessMode gpu_mode,
	                                std::vector<Mapping>* mappings);
	bool                   Query(uint64_t vaddr, uint64_t size, std::vector<Mapping>* mappings);
	bool                   Release(uint64_t vaddr, uint64_t size, GpuAccessMode* gpu_mode);
	bool                   CanConsumeDirect(uint64_t phys_addr, uint64_t size);
	bool                   ConsumeDirect(uint64_t phys_addr, uint64_t size);
	void                   ReleaseDirect(uint64_t phys_addr, uint64_t size);
	[[nodiscard]] uint64_t Available();
	[[nodiscard]] std::vector<Mapping> GetMappings();

private:
	struct PhysicalRange {
		uint64_t start;
		uint64_t size;
	};

	void AddFreeUnlocked(uint64_t start, uint64_t size);
	void RemoveFreeUnlocked(uint64_t start, uint64_t size);
	bool IsPhysicallyCommittedUnlocked(uint64_t phys_addr, uint64_t size) const;
	bool QueryUnlocked(uint64_t vaddr, uint64_t size, std::vector<Mapping>* mappings) const;

	std::vector<PhysicalRange> m_free;
	std::vector<PhysicalRange> m_expansions;
	std::vector<Mapping>       m_mappings;
	Common::Mutex              m_mutex;
};

static std::unique_ptr<PhysicalMemory>    g_physical_memory;
static std::unique_ptr<FlexibleMemory>    g_flexible_memory;
static std::unique_ptr<PooledMemory>      g_pooled_memory;
static std::unique_ptr<VirtualRanges>     g_virtual_ranges;
static std::unique_ptr<GuestAddressSpace> g_guest_address_space;
static callback_func_t                    g_alloc_callback        = nullptr;
static callback_func_t                    g_free_callback         = nullptr;
static std::atomic<uint64_t>              g_memory_pool_committed = 0;
static void                               MemoryPoolSubtractCommitted(uint64_t len);
// Keep host mappings, physical blocks, placeholders, and virtual ranges in step.
static std::recursive_mutex g_memory_operation_mutex;

// The base address the PS5 kernel hands out for hint-less user mappings. Guest code can
// assume mappings it did not place explicitly are at or above this (Sony's libc rejects a
// heap below it), so hint-less searches must not fall back to the low system-managed range.
static constexpr uint64_t GUEST_DEFAULT_MAP_BASE = 0x200000000ull;

static uint64_t FindGuestFreeRange(uint64_t search_addr, uint64_t size, uint64_t alignment) {
	EXIT_IF(g_guest_address_space == nullptr || g_virtual_ranges == nullptr);

	auto find_in = [&](uint64_t begin, uint64_t end) {
		auto current = begin;
		while (current < end && size <= end - current) {
			const auto candidate =
			    g_guest_address_space->FindFreeAligned(current, end, size, alignment);
			if (candidate == 0) {
				return uint64_t {0};
			}
			VirtualRanges::Range overlap {};
			if (!g_virtual_ranges->QueryOverlap(candidate, size, &overlap)) {
				return candidate;
			}
			const auto overlap_end = overlap.start + overlap.size;
			if (overlap_end <= current) {
				return uint64_t {0};
			}
			current = overlap_end;
		}
		return uint64_t {0};
	};

	if (search_addr != 0) {
		// A hint is only a hint: with no room above it (a PS4 game hints 0x9900000000, beyond the
		// guest window) search like a hint-less call instead of failing. The game ignored that
		// ENOMEM and put every fiber stack at its hint.
		if (const auto hinted = find_in(search_addr, HOST_USER_MAX + 1u); hinted != 0) {
			return hinted;
		}
	}
	auto addr = find_in(GUEST_DEFAULT_MAP_BASE, HOST_SYSTEM_MANAGED_MAX + 1u);
	if (addr == 0) {
		addr = find_in(HOST_USER_MIN, HOST_USER_MAX + 1u);
	}
	return addr;
}

// Guest memory seen by emulator code (the renderer's caches, HLE readers): with the PS4 window
// remap a guest range can live in several emulator blocks, so accesses go chunk run by chunk run
// at the address the JIT would use. `f(host, offset, length)`.
template <typename F>
static bool ForGuestSpans(uint64_t vaddr, uint64_t size, F&& f) {
	constexpr uint64_t ChunkSize = 1ull << RemapChunkShift;
	if (g_remap_table.load(std::memory_order_relaxed) == nullptr || size == 0 || vaddr >= (1ull << 40u) ||
	    size > (1ull << 40u) - vaddr) {
		return f(vaddr, 0, size);
	}
	uint64_t offset = 0;
	while (offset < size) {
		const uint64_t addr  = vaddr + offset;
		const uint64_t delta = RemapDelta(addr);
		uint64_t       end   = std::min<uint64_t>(size, offset + (ChunkSize - (addr & (ChunkSize - 1u))));
		while (end < size && RemapDelta(vaddr + end) == delta) {
			end = std::min<uint64_t>(size, end + ChunkSize);
		}
		if (!f(addr + delta, offset, end - offset)) {
			return false;
		}
		offset = end;
	}
	return true;
}

uint64_t GuestHostSpan(uint64_t vaddr, uint64_t size, uint64_t* contiguous) {
	constexpr uint64_t ChunkSize = 1ull << RemapChunkShift;
	if (g_remap_table.load(std::memory_order_relaxed) == nullptr || size == 0 ||
	    vaddr >= (1ull << 40u) || size > (1ull << 40u) - vaddr) {
		*contiguous = size;
		return FoldGuestAddress(vaddr);
	}
	const uint64_t delta = RemapDelta(vaddr);
	uint64_t       end   = std::min<uint64_t>(size, ChunkSize - (vaddr & (ChunkSize - 1u)));
	while (end < size && RemapDelta(vaddr + end) == delta) {
		end = std::min<uint64_t>(size, end + ChunkSize);
	}
	*contiguous = end;
	return vaddr + delta;
}

namespace {

struct EmulatorWrite {
	uint64_t start = 0;
	uint64_t end   = 0;
	uint64_t epoch = 0;
};

constexpr uint32_t                        EmulatorWriteSlots = 4096;
std::atomic<bool>                         g_write_log_enabled {false};
std::atomic<uint64_t>                     g_write_epoch {1};
std::mutex                                g_write_log_mutex;
std::array<EmulatorWrite, EmulatorWriteSlots> g_write_log {};
uint64_t                                  g_write_log_count = 0;

} // namespace

void EnableEmulatorWriteLog(bool enable) {
	g_write_log_enabled.store(enable, std::memory_order_release);
}

bool EmulatorWriteLogEnabled() {
	return g_write_log_enabled.load(std::memory_order_acquire);
}

void NoteEmulatorGuestWrite(uint64_t vaddr, uint64_t size) {
	if (!g_write_log_enabled.load(std::memory_order_acquire) || size == 0) {
		return;
	}
	std::lock_guard lock(g_write_log_mutex);
	const auto epoch = g_write_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
	g_write_log[g_write_log_count % EmulatorWriteSlots] = {vaddr, vaddr + size, epoch};
	g_write_log_count++;
}

uint64_t EmulatorGuestWriteEpoch() {
	return g_write_epoch.load(std::memory_order_acquire);
}

bool EmulatorGuestWrittenSince(uint64_t epoch, std::span<const std::pair<uint64_t, uint64_t>> sorted_ranges) {
	if (g_write_epoch.load(std::memory_order_acquire) == epoch || sorted_ranges.empty()) {
		return false;
	}
	std::lock_guard lock(g_write_log_mutex);
	const auto kept = std::min<uint64_t>(g_write_log_count, EmulatorWriteSlots);
	for (uint64_t i = 0; i < kept; i++) {
		const auto& write = g_write_log[(g_write_log_count - 1 - i) % EmulatorWriteSlots];
		if (write.epoch <= epoch) {
			return false;
		}
		// The first range ending after the write's start: the only one that can overlap it first.
		const auto it = std::lower_bound(sorted_ranges.begin(), sorted_ranges.end(), write.start,
		                                 [](const auto& range, uint64_t start) { return range.first + range.second <= start; });
		if (it != sorted_ranges.end() && it->first < write.end) {
			return true;
		}
	}
	return g_write_log_count > EmulatorWriteSlots;
}

bool EmulatorGuestWrittenSince(uint64_t epoch, uint64_t vaddr, uint64_t size) {
	std::lock_guard lock(g_write_log_mutex);
	const auto end = vaddr + size;
	const auto kept = std::min<uint64_t>(g_write_log_count, EmulatorWriteSlots);
	for (uint64_t i = 0; i < kept; i++) {
		const auto& write = g_write_log[(g_write_log_count - 1 - i) % EmulatorWriteSlots];
		if (write.epoch <= epoch) {
			return false;
		}
		if (write.start < end && vaddr < write.end) {
			return true;
		}
	}
	// Every kept write is newer than `epoch`: older ones may have been dropped.
	return g_write_log_count > EmulatorWriteSlots;
}

bool HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size) &&
	       GetGpuResources().GetBufferCache().HasGpuDirtyBytes(vaddr, size);
}

bool TryWriteBacking(uint64_t vaddr, const void* data, uint64_t size) {
	NoteEmulatorGuestWrite(vaddr, size);
	return g_guest_address_space != nullptr &&
	       ForGuestSpans(vaddr, size, [&](uint64_t host, uint64_t offset, uint64_t length) {
		       return g_guest_address_space->TryWriteBacking(
		           host, static_cast<const uint8_t*>(data) + offset, length);
	       });
}

bool TryReadBacking(uint64_t vaddr, void* data, uint64_t size) {
	return g_guest_address_space != nullptr &&
	       ForGuestSpans(vaddr, size, [&](uint64_t host, uint64_t offset, uint64_t length) {
		       return g_guest_address_space->TryReadBacking(host, static_cast<uint8_t*>(data) + offset,
		                                                    length);
	       });
}

bool TryReadBufferBacking(uint64_t vaddr, void* data, uint64_t size) {
	if (g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size)) {
		if (!Graphics::GuestGpu::IsGpuThread()) {
			return false;
		}
		auto& textures = GetGpuResources().GetTextureCache();
		if (textures.HasGpuDirtyBytes(vaddr, size)) {
			(void)textures.ReadMemory(vaddr, size);
		}
		auto& buffers = GetGpuResources().GetBufferCache();
		if (buffers.HasGpuDirtyBytes(vaddr, size)) {
			buffers.ReadMemory(vaddr, size);
		}
	}
	return TryReadBacking(vaddr, data, size);
}

void CopyGuestMemory(uint64_t vaddr, void* data, uint64_t size) {
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size) ||
	    !Graphics::GuestGpu::IsGpuThread() ||
	    (!GetGpuResources().GetBufferCache().IsRegionGpuModified(vaddr, size) &&
	     !GetGpuResources().GetTextureCache().IsRegionGpuModified(vaddr, size)) ||
	    !TryReadBufferBacking(vaddr, data, size)) {
		std::memcpy(data, reinterpret_cast<const void*>(vaddr), size);
	}
}

uint64_t ClampRangeSize(uint64_t vaddr, uint64_t size) {
	EXIT_IF(g_virtual_ranges == nullptr);

	const auto clamped_size = g_virtual_ranges->ClampRangeSize(vaddr, size);
	if (clamped_size == 0) {
		Common::DebugFlags::NoteOnce("CapyPS5-Vtx", vaddr >> 12u ^ 0x2000000000ull,
		                             "range 0x%llx size=0x%llx is not guest memory",
		                             static_cast<unsigned long long>(vaddr),
		                             static_cast<unsigned long long>(size));
		static uint64_t s_last_bad_addr = 0;
		if (s_last_bad_addr != vaddr) {
			s_last_bad_addr = vaddr;
			LOGF("Memory: attempted to access invalid address 0x%016" PRIx64 " with size 0x%016" PRIx64 "\n",
			     vaddr, size);
		}
		return 0;
	}
	if (clamped_size != size) {
		Common::DebugFlags::NoteOnce("CapyPS5-Vtx", vaddr >> 12u ^ 0x4000000000ull,
		                             "range 0x%llx size=0x%llx clamped to 0x%llx",
		                             static_cast<unsigned long long>(vaddr),
		                             static_cast<unsigned long long>(size),
		                             static_cast<unsigned long long>(clamped_size));
	}
	return clamped_size;
}

void WriteBacking(uint64_t vaddr, const void* data, uint64_t size) noexcept {
	if (!TryWriteBacking(vaddr, data, size)) {
		EXIT("Memory: required direct-backing write failed, addr=0x%016" PRIx64
		     " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
}

void InvalidateMemory(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return;
	}
	(void)GetGpuResources().InvalidateMemory(vaddr, size);
}

bool IsGuestWritable(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return true;
	}
	std::vector<VirtualRanges::Range> ranges;
	return g_virtual_ranges != nullptr && g_virtual_ranges->QuerySpan(vaddr, size, &ranges) &&
	       std::all_of(ranges.begin(), ranges.end(), [](const VirtualRanges::Range& range) {
		       return IsCommittedRangeType(range.type) &&
		              (range.protection & (PROT_CPU_WRITE | PROT_GPU_WRITE)) != 0;
	       });
}

void InstallGpuResources(Graphics::RenderContext* resources) noexcept {
	EXIT_IF(resources != nullptr && g_gpu_resources != nullptr);
	g_gpu_resources = resources;
}

bool HandleGpuFault(Graphics::PageFaultAccess access, uint64_t fault_vaddr) noexcept {
	return g_gpu_resources != nullptr && g_gpu_resources->HandleFault(access, fault_vaddr);
}

struct PrtAperture {
	uint64_t address = 0;
	uint64_t size    = 0;
};

constexpr int      PRT_APERTURE_MAX_INDEX = 2;
constexpr uint64_t PRT_PAGE_SIZE          = 0x4000;
constexpr uint64_t PRT_APERTURE_START     = 0x0f00000000ull;
constexpr uint64_t PRT_APERTURE_END       = 0xfc00000000ull;

static std::array<PrtAperture, PRT_APERTURE_MAX_INDEX + 1> g_prt_apertures {};
static Common::Mutex                                       g_prt_aperture_mutex;

static bool IsInPrtAperture(uint64_t address, uint64_t size = 1) {
	if (size == 0 || UINT64_MAX - address < size) {
		return false;
	}
	Common::LockGuard lock(g_prt_aperture_mutex);

	for (const auto& aperture: g_prt_apertures) {
		if (address >= aperture.address) {
			const auto offset = address - aperture.address;
			if (offset < aperture.size && size <= aperture.size - offset) {
				return true;
			}
		}
	}

	return false;
}

bool TryReadSparseBacking(uint64_t vaddr, void* data, uint64_t size) {
	return ForGuestSpans(vaddr, size, [&](uint64_t host, uint64_t offset, uint64_t length) {
		return g_guest_address_space->TryReadSparseBacking(host, static_cast<uint8_t*>(data) + offset,
		                                                   length);
	});
}

bool TryWriteSparseBacking(uint64_t vaddr, const void* data, uint64_t size) {
	return ForGuestSpans(vaddr, size, [&](uint64_t host, uint64_t offset, uint64_t length) {
		return g_guest_address_space->TryWriteSparseBacking(
		    host, static_cast<const uint8_t*>(data) + offset, length);
	});
}

static bool ReadHostMemory(uint64_t vaddr, void* data, uint64_t size);

bool ReadGuestMemory(uint64_t vaddr, void* data, uint64_t size) {
	if (data == nullptr || size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}
	return ForGuestSpans(vaddr, size, [&](uint64_t host, uint64_t offset, uint64_t length) {
		return ReadHostMemory(host, static_cast<uint8_t*>(data) + offset, length);
	});
}

static bool ReadHostMemory(uint64_t vaddr, void* data, uint64_t size) {
	if (data == nullptr || size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	constexpr uint64_t CachePage     = 4096;
	constexpr uint64_t MaxCachedRead = 16 * CachePage;
	static Common::DebugFlags::CachedValue read_cache("debug.capy.guest_read_cache", 1);
	const bool use_cache = size <= MaxCachedRead && read_cache.Get() != 0;
	auto&      cache      = t_guest_read_cache;
	const auto generation = g_guest_read_generation.load(std::memory_order_acquire);
	const auto first_page = vaddr / CachePage;
	const auto last_page  = (vaddr + size - 1) / CachePage;
	if (use_cache) {
		if (cache.generation != generation) {
			cache.pages.fill(0);
			cache.generation = generation;
		}
		bool hit = true;
		for (auto page = first_page; page <= last_page && hit; page++) {
			hit = cache.pages[page % GuestReadCache::Slots] == page + 1;
		}
		if (hit) {
			std::memcpy(data, reinterpret_cast<const void*>(vaddr), size);
			return true;
		}
	}
	// Read what the guest actually sees at vaddr. process_vm_readv on ourselves returns EFAULT
	// for unmapped or no-access pages instead of raising SIGSEGV, which makes it safe for
	// addresses taken from guest command streams.
	struct iovec local {data, static_cast<size_t>(size)};
	struct iovec remote {reinterpret_cast<void*>(vaddr), static_cast<size_t>(size)};
	if (::process_vm_readv(::getpid(), &local, 1, &remote, 1, 0) == static_cast<ssize_t>(size)) {
		// Only guest-owned mappings are remembered: their unmaps and reprotects invalidate the
		// cache, host memory freed elsewhere would not.
		if (use_cache && g_guest_address_space != nullptr &&
		    g_guest_address_space->BackingContains(first_page * CachePage, (last_page - first_page + 1) * CachePage)) {
			for (auto page = first_page; page <= last_page; page++) {
				cache.pages[page % GuestReadCache::Slots] = page + 1;
			}
		}
		return true;
	}
#else
	// Upstream behaviour on platforms without process_vm_readv.
	std::memcpy(data, reinterpret_cast<const void*>(vaddr), size);
	return true;
#endif
	// process_vm_readv also fails on pages the GPU memory tracker made no-access. Inside a valid
	// guest range read through the mapping as upstream does: the fault handler downloads the GPU
	// data and unprotects the page. Reading zeros instead dropped geometry (Dead Cells passage).
	if (g_virtual_ranges != nullptr && g_virtual_ranges->ClampRangeSize(vaddr, size) == size) {
		Common::DebugFlags::NoteOnce("CapyPS5-Mem", vaddr >> 12u,
		                             "protected guest read 0x%llx size=%llu: reading through the fault handler",
		                             static_cast<unsigned long long>(vaddr),
		                             static_cast<unsigned long long>(size));
		// Only GPU-written bytes need the fault handler. Anything else here is memory the game
		// itself made unreadable (or released) while the GPU still references it: nothing would
		// service that fault, so read what backs it instead of taking the process down.
		// GPU texels of a read-watched image (image_readback) are downloaded by the fault too.
		if (g_gpu_resources != nullptr && !GetGpuResources().GetBufferCache().HasGpuDirtyBytes(vaddr, size) &&
		    !GetGpuResources().GetTextureCache().HasGpuDirtyBytes(vaddr, size)) {
			if (!TryReadBacking(vaddr, data, size)) {
				std::memset(data, 0, size);
			}
			return true;
		}
		std::memcpy(data, reinterpret_cast<const void*>(vaddr), size);
		return true;
	}
	// Sparse regions without a host mapping read as zero.
	return g_guest_address_space->TryReadSparseBacking(vaddr, data, size);
}

static bool IsHostRangeMappedUnfolded(uint64_t vaddr, uint64_t size);

bool IsHostRangeMapped(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0 || size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}
	return ForGuestSpans(vaddr, size, [](uint64_t host, uint64_t, uint64_t length) {
		return IsHostRangeMappedUnfolded(host, length);
	});
}

static bool IsHostRangeMappedUnfolded(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0 || size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	// Probe one byte per page; process_vm_readv fails instead of faulting on unmapped pages.
	constexpr uint64_t page = 4096;
	for (uint64_t addr = vaddr & ~(page - 1); addr < vaddr + size; addr += page) {
		uint8_t      byte = 0;
		const auto   probe = std::max(addr, vaddr);
		struct iovec local {&byte, 1};
		struct iovec remote {reinterpret_cast<void*>(probe), 1};
		if (::process_vm_readv(::getpid(), &local, 1, &remote, 1, 0) != 1) {
			return false;
		}
	}
#endif
	return true;
}

static bool SelfTestSub64SharedPlaceholderAlias() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	constexpr uint64_t PageSize    = 0x4000;
	const auto         granularity = g_guest_address_space->GetGranularity();
	if (granularity < PageSize * 2u) {
		LOGF_COLOR(
		    Log::Color::Yellow,
		    "\t direct-memory sub-64K placeholder self-test skipped: granularity too small\n");
		return true;
	}

	const auto base = FindGuestFreeRange(0, granularity, granularity);
	if (base == 0) {
		LOGF_COLOR(Log::Color::Red,
		           "\t direct-memory sub-64K placeholder self-test: reserve unavailable\n");
		return false;
	}

	const auto alias          = base + PageSize;
	bool       ok             = false;
	auto       failure_reason = GuestBackingStore::FailureReason::None;
	if (g_guest_address_space->MapBacking(alias, PageSize, PageSize, VirtualMemory::Mode::ReadWrite,
	                                      &failure_reason)) {
		auto* ptr = reinterpret_cast<uint64_t*>(alias);
		*ptr      = 0x4b59545953553634ull; // "KYTYSU64"
		ok        = (*ptr == 0x4b59545953553634ull);
		std::memset(ptr, 0, PageSize);

		ok = g_guest_address_space->UnmapBacking(alias, PageSize) && ok;
	}

	LOGF_COLOR(
	    ok ? Log::Color::Green : Log::Color::Red,
	    "\t direct-memory sub-64K placeholder self-test: %s%s%s\n", ok ? "ok" : "failed",
	    ok ? "" : ", reason = ", ok ? "" : GuestBackingStore::GetFailureReasonName(failure_reason));
	return ok;
#else
	return true;
#endif
}

static bool ReplaceFixedRangeWithReserved(uint64_t start, uint64_t size);

// Reservations clipped below what the game asked for (Unreal reserves 512 GiB): base and the
// requested length. A fixed mapping into a free part of that logical range reserves it then
// (Guri maps 128 GiB above its base, past the 64 GiB actually reserved).
static std::mutex                                 g_clipped_reservations_mutex;
static std::vector<std::pair<uint64_t, uint64_t>> g_clipped_reservations;

static void RecordClippedReservation(uint64_t base, uint64_t requested_len) {
	std::lock_guard lock(g_clipped_reservations_mutex);
	g_clipped_reservations.emplace_back(base, requested_len);
}

static bool ReserveInsideClippedReservation(uint64_t addr, uint64_t len) {
	bool inside = false;
	{
		std::lock_guard lock(g_clipped_reservations_mutex);
		for (const auto& [base, size]: g_clipped_reservations) {
			if (addr >= base && len <= size && addr - base <= size - len) {
				inside = true;
				break;
			}
		}
	}
	// Only space the guest address space owns: a folded address above HOST_USER_MAX lies in
	// the host half, where the caller adopts a host window instead (a PS4 title maps at
	// 0xfaaaa00000, which folds into its own clipped 472 GiB reservation).
	if (!inside || addr > HOST_USER_MAX || len > HOST_USER_MAX + 1u - addr ||
	    g_virtual_ranges->HasOverlap(addr, len)) {
		return false;
	}
	return g_virtual_ranges->Add(addr, len, 0, 0, 0, VirtualRangeType::Reserved, "clip");
}

// ---- Guest window remap (PS4) ----
// A PS4 game owns a 40-bit user space and uses all of it (a 472 GiB PRT aperture whose pages are
// mapped at fixed addresses, fixed maps at 0xfaaaa00000). On a 39-bit host the upper half of the
// guest-visible range is the host's own (libraries, the ART heap, the GPU driver), so a mask cannot
// place those pages. Instead each 1 GiB guest window above the guest-owned space gets an emulator
// block on first use, and the JIT adds the window's delta to every guest address. Contiguity holds
// within a window and across windows allocated next to each other.
static std::mutex                         g_remap_mutex;
static std::vector<bool>                  g_remap_chunk_owned(RemapChunks);
static uint64_t                           g_remap_backed_bytes = 0;
static constexpr uint32_t                 RemapPageShift      = 16;
static constexpr uint64_t                 RemapPagesPerWindow = RemapWindowSize >> RemapPageShift;
// Per window: which 64 KiB pages the guest mapped, so HLE arguments there are translated while
// host handles that happen to fall in the same window are left alone.
static std::array<std::atomic<std::atomic<uint64_t>*>, RemapWindows> g_remap_pages {};

bool EnableGuestRemap() {
	if (g_address_fold_mask.load(std::memory_order_relaxed) == 0 ||
	    g_remap_table.load(std::memory_order_relaxed) != nullptr) {
		return false;
	}
	// The backend ORs `window * 8` into the address: it must be a logical immediate above bit 12.
	constexpr std::array<uint64_t, 5> candidates {0x3f00000000ull, 0x3e00000000ull, 0x3c00000000ull,
	                                              0x3800000000ull, 0x3000000000ull};
	constexpr uint64_t                TableBytes = uint64_t {RemapChunks} * sizeof(int64_t);
	for (const auto address: candidates) {
		if (!g_guest_address_space->Commit(address, TableBytes, VirtualMemory::Mode::ReadWrite)) {
			continue;
		}
		auto* table = reinterpret_cast<int64_t*>(address);
		// Until a chunk is mapped, behave like the 39-bit mask (0x80.. and 0xc0.. -> 0x00..);
		// below 0x8000000000 addresses stay as they are (host data the guest reads lives there).
		constexpr uint32_t PerWindow = 1u << (RemapShift - RemapChunkShift);
		for (uint32_t chunk = 0; chunk < RemapChunks; chunk++) {
			table[chunk] = chunk >= 0x300u * PerWindow   ? -static_cast<int64_t>(3ull << 38u)
			               : chunk >= 0x200u * PerWindow ? -static_cast<int64_t>(1ull << 39u)
			                                             : 0;
		}
		g_remap_table.store(table, std::memory_order_release);
		if (g_remap_hook != nullptr) {
			g_remap_hook(address);
		}
#if defined(__ANDROID__)
		__android_log_print(ANDROID_LOG_INFO, "CapyPS5-Mem", "guest window remap table at 0x%llx",
		                    static_cast<unsigned long long>(address));
#endif
		return true;
	}
#if defined(__ANDROID__)
	__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Mem", "guest window remap: no room for the table");
#endif
	return false;
}

// Gives guest chunks [first, last] emulator memory: one contiguous block for the chunks not yet
// backed, placed next to the backed ones so the range stays contiguous. Returns the host address
// of chunk `first`, 0 if that cannot be done. Caller holds g_remap_mutex.
static uint64_t OwnRemapChunksLocked(uint64_t first, uint64_t last) {
	constexpr uint64_t ChunkSize = 1ull << RemapChunkShift;
	auto*              table     = g_remap_table.load(std::memory_order_relaxed);
	uint64_t           base      = 0; // host address of chunk `first`, once known
	for (uint64_t chunk = first; chunk <= last; chunk++) {
		if (g_remap_chunk_owned[chunk]) {
			const uint64_t host = (chunk << RemapChunkShift) + static_cast<uint64_t>(table[chunk]);
			const uint64_t at   = host - (chunk - first) * ChunkSize;
			if (base != 0 && base != at) {
				return 0;
			}
			base = at;
		}
	}
	// Claim the unbacked chunks: as runs placed relative to `base`, or as one new block.
	const uint64_t count = last - first + 1u;
	if (base == 0) {
		base = FindGuestFreeRange(0, count * ChunkSize, ChunkSize);
		if (base == 0) {
			return 0;
		}
	}
	for (uint64_t chunk = first; chunk <= last;) {
		if (g_remap_chunk_owned[chunk]) {
			chunk++;
			continue;
		}
		uint64_t run_end = chunk;
		while (run_end + 1u <= last && !g_remap_chunk_owned[run_end + 1u]) {
			run_end++;
		}
		const uint64_t host = base + (chunk - first) * ChunkSize;
		const uint64_t size = (run_end - chunk + 1u) * ChunkSize;
		if (FindGuestFreeRange(host, size, ChunkSize) != host ||
		    !g_virtual_ranges->Add(host, size, 0, 0, 0, VirtualRangeType::Reserved, "remap")) {
			return 0;
		}
		UnmapGpuRange(host, size);
		for (uint64_t owned = chunk; owned <= run_end; owned++) {
			g_remap_chunk_owned[owned] = true;
			const auto window = static_cast<uint32_t>(owned >> (RemapShift - RemapChunkShift));
			if (g_remap_pages[window].load(std::memory_order_relaxed) == nullptr) {
				g_remap_pages[window].store(new std::atomic<uint64_t>[RemapPagesPerWindow / 64u] {},
				                            std::memory_order_release);
			}
			__atomic_store_n(&table[owned],
			                 static_cast<int64_t>(base + (owned - first) * ChunkSize - (owned << RemapChunkShift)),
			                 __ATOMIC_RELEASE);
		}
		g_remap_backed_bytes += size;
		Common::DebugFlags::NoteOnce("CapyPS5-Mem", 0x52454d00ull ^ (chunk >> 4u),
		                             "guest 0x%llx+0x%llx -> host 0x%llx (backed %llu MiB)",
		                             static_cast<unsigned long long>(chunk << RemapChunkShift),
		                             static_cast<unsigned long long>(size),
		                             static_cast<unsigned long long>(host),
		                             static_cast<unsigned long long>(g_remap_backed_bytes >> 20u));
		chunk = run_end + 1u;
	}
	return base;
}

// Host address for guest [vaddr, vaddr + len) when it lies above the guest-owned space, backing
// its chunks as needed; 0 for ranges below it or chunks that cannot be kept contiguous.
static uint64_t PrepareRemapRange(uint64_t vaddr, uint64_t len) {
	constexpr uint64_t Limit = 1ull << 40u;
	if (g_remap_table.load(std::memory_order_relaxed) == nullptr || len == 0 || vaddr >= Limit ||
	    len > Limit - vaddr || (vaddr >> RemapShift) < RemapFirstWindow) {
		return 0;
	}
	std::lock_guard lock(g_remap_mutex);
	const auto base = OwnRemapChunksLocked(vaddr >> RemapChunkShift, (vaddr + len - 1u) >> RemapChunkShift);
	return base == 0 ? 0 : base + (vaddr & ((1ull << RemapChunkShift) - 1u));
}

static void MarkRemapPages(uint64_t vaddr, uint64_t len, bool mapped) {
	if (g_remap_table.load(std::memory_order_relaxed) == nullptr || len == 0 ||
	    vaddr >= (1ull << 40u)) {
		return;
	}
	for (uint64_t page = vaddr >> RemapPageShift; page <= (vaddr + len - 1u) >> RemapPageShift;
	     page++) {
		const auto window = page >> (RemapShift - RemapPageShift);
		if (window < RemapFirstWindow || window >= RemapWindows) {
			continue;
		}
		auto* bits = g_remap_pages[window].load(std::memory_order_acquire);
		if (bits == nullptr) {
			continue;
		}
		const auto index = page & (RemapPagesPerWindow - 1u);
		const auto bit   = 1ull << (index % 64u);
		if (mapped) {
			bits[index / 64u].fetch_or(bit, std::memory_order_relaxed);
		} else {
			bits[index / 64u].fetch_and(~bit, std::memory_order_relaxed);
		}
	}
}

static bool IsRemappedGuestAddress(uint64_t vaddr) {
	const auto window = vaddr >> RemapShift;
	return window >= RemapFirstWindow && window < RemapWindows &&
	       g_remap_pages[window].load(std::memory_order_acquire) != nullptr;
}

static uint64_t RemapHleArgument(uint64_t value) {
	const auto window = value >> RemapShift;
	if (window < RemapFirstWindow || window >= RemapWindows) {
		return value;
	}
	const auto* bits = g_remap_pages[window].load(std::memory_order_acquire);
	if (bits == nullptr) {
		return value;
	}
	const auto index = (value >> RemapPageShift) & (RemapPagesPerWindow - 1u);
	if (((bits[index / 64u].load(std::memory_order_relaxed) >> (index % 64u)) & 1u) == 0) {
		return value;
	}
	return value + RemapDelta(value);
}

void Initialize() {
	g_flexible_memory_size_frozen = true;
	VirtualMemory::Init();
	g_guest_address_space = std::make_unique<GuestAddressSpace>(PhysicalMemory::TotalSize());
	g_physical_memory     = std::make_unique<PhysicalMemory>();
	g_flexible_memory     = std::make_unique<FlexibleMemory>();
	g_pooled_memory       = std::make_unique<PooledMemory>();
	g_virtual_ranges      = std::make_unique<VirtualRanges>();
	EXIT_IF(!g_guest_address_space->SelfTest());
	EXIT_IF(!SelfTestSub64SharedPlaceholderAlias());
}

void Shutdown() {
	g_pooled_memory.reset();
	g_flexible_memory.reset();
	g_physical_memory.reset();
	g_virtual_ranges.reset();
	g_guest_address_space.reset();
}

void ConfigurePs4DirectMemory(uint64_t proc_param) {
	// A base PS4 has 5248 MiB for the game. The flexible area comes off it: the size the title's
	// SceKernelMemParam asks for plus 64 MiB of system flexible memory, 512 MiB in all when it
	// names none. Titles built with SDKs before 5.00 lose 128 MiB more unless they ask for extended
	// memory 2. This is the layout shadPS4 sets up in SetupMemoryRegions.
	constexpr uint64_t MiB                  = 1024ull * 1024ull;
	constexpr uint64_t TotalMemory          = 5248 * MiB;
	constexpr uint64_t SystemFlexibleMemory = 64 * MiB;
	constexpr uint64_t DefaultFlexibleArea  = 512 * MiB;
	constexpr uint64_t ExtendedMemory2      = 128 * MiB;
	constexpr uint32_t Sdk500               = 0x05000000;

	auto read_u64 = [](uint64_t vaddr, uint64_t* value) {
		return vaddr != 0 && ReadGuestMemory(vaddr, value, sizeof(*value));
	};
	uint64_t param_size     = 0;
	uint32_t sdk_version    = 0;
	uint64_t mem_param      = 0;
	uint64_t flexible_size  = UINT64_MAX;
	bool     extended_mem_2 = true;
	// SceProcParam: u64 size, u32 magic, u32 entry count, u64 SDK version, then pointers; the
	// SceKernelMemParam pointer is at 0x40.
	if (read_u64(proc_param, &param_size) && param_size >= 0x18) {
		(void)ReadGuestMemory(proc_param + 0x10, &sdk_version, sizeof(sdk_version));
	}
	if (param_size >= 0x48) {
		(void)read_u64(proc_param + 0x40, &mem_param);
	}
	// SceKernelMemParam: u64 size, then pointers: extended page table, flexible memory size,
	// extended memory 1, extended GPU page table, extended memory 2.
	uint64_t mem_param_size = 0;
	if (read_u64(mem_param, &mem_param_size)) {
		uint64_t pointer = 0;
		if (mem_param_size >= 0x18 && read_u64(mem_param + 0x10, &pointer) && pointer != 0) {
			uint64_t value = 0;
			if (read_u64(pointer, &value)) {
				flexible_size = value;
			}
		}
		pointer = 0;
		if (sdk_version < Sdk500 && mem_param_size >= 0x30 && read_u64(mem_param + 0x28, &pointer)) {
			uint8_t value = 0;
			extended_mem_2 = pointer != 0 && ReadGuestMemory(pointer, &value, sizeof(value)) &&
			                 value != 0;
		}
	} else if (sdk_version < Sdk500) {
		extended_mem_2 = false;
	}

	const uint64_t flexible_area =
	    flexible_size != UINT64_MAX ? flexible_size + SystemFlexibleMemory : DefaultFlexibleArea;
	uint64_t direct_size = flexible_area < TotalMemory ? TotalMemory - flexible_area : 0;
	if (!extended_mem_2) {
		direct_size = direct_size > ExtendedMemory2 ? direct_size - ExtendedMemory2 : 0;
	}
	direct_size &= ~(0x4000ull - 1u);
	const bool applied = direct_size != 0 && g_physical_memory->Shrink(direct_size);
	LOGF("\t PS4 direct memory = 0x%016" PRIx64 " (flexible param 0x%016" PRIx64
	     ", sdk 0x%08" PRIx32 ", extended memory 2 %d)%s\n",
	     direct_size, flexible_size, sdk_version, extended_mem_2 ? 1 : 0,
	     applied ? "" : " not applied");
#if defined(__ANDROID__)
	__android_log_print(applied ? ANDROID_LOG_INFO : ANDROID_LOG_WARN, "CapyPS5-Mem",
	                    "PS4 direct memory 0x%llx%s (flexible param 0x%llx, sdk 0x%x, extended memory 2 %d)",
	                    static_cast<unsigned long long>(direct_size), applied ? "" : " not applied",
	                    static_cast<unsigned long long>(flexible_size), sdk_version,
	                    extended_mem_2 ? 1 : 0);
#endif
}

struct AlignedPos {
	uint64_t value = 0;
	bool     valid = false;
};

static constexpr AlignedPos GetAlignedPos(uint64_t pos, size_t alignment) {
	if (alignment == 0) {
		return {pos, true};
	}

	const auto remainder = pos % alignment;
	const auto increment = (remainder != 0 ? alignment - remainder : 0);
	if (increment > UINT64_MAX - pos) {
		return {};
	}

	return {pos + increment, true};
}

static_assert(!GetAlignedPos(UINT64_MAX - 1, 4).valid);

void RegisterCallbacks(callback_func_t alloc_func, callback_func_t free_func) {
	EXIT_IF(g_alloc_callback != nullptr || g_free_callback != nullptr);
	EXIT_IF(alloc_func == nullptr || free_func == nullptr);

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	g_alloc_callback = alloc_func;
	g_free_callback  = free_func;

	g_physical_memory->GetMutex().Lock();
	for (const auto& b: g_physical_memory->GetMappings()) {
		if (b.map_vaddr != 0 && b.map_size != 0) {
			g_alloc_callback(b.map_vaddr, b.map_size);
		}
	}
	g_physical_memory->GetMutex().Unlock();

	g_flexible_memory->GetMutex().Lock();
	for (const auto& b: g_flexible_memory->GetBlocks()) {
		g_alloc_callback(b.map_vaddr, b.map_size);
	}
	g_flexible_memory->GetMutex().Unlock();

	for (const auto& mapping: g_pooled_memory->GetMappings()) {
		g_alloc_callback(mapping.vaddr, mapping.size);
	}
}

void SetFlexibleMemorySize(uint64_t size) {
	constexpr uint64_t GuestPageSize = 0x4000;
	EXIT_IF(g_flexible_memory_size_frozen || g_guest_address_space != nullptr);
	EXIT_IF(size == 0 || (size & (GuestPageSize - 1u)) != 0 || size >= PhysicalMemory::TotalSize());
	g_flexible_memory_size = size;
	LOGF("\t flexible memory size = 0x%016" PRIx64 " (%" PRIu64 " MiB)\n", size,
	     size / (1024ull * 1024ull));
}

bool PhysicalMemory::Alloc(uint64_t search_start, uint64_t search_end, size_t len, size_t alignment,
                           uint64_t* phys_addr_out, int memory_type, AllocationKind kind) {
	if (phys_addr_out == nullptr) {
		return false;
	}

	Common::LockGuard lock(m_mutex);

	search_end = std::min<uint64_t>(search_end, Size());
	if (search_start >= search_end) {
		return false;
	}

	auto range = m_free.upper_bound(search_start);
	if (range != m_free.begin()) {
		range--;
	}
	for (; range != m_free.end() && range->first < search_end; ++range) {
		const auto range_end   = std::min<uint64_t>(range->first + range->second, search_end);
		const auto lower_bound = std::max(range->first, search_start);
		const auto aligned     = GetAlignedPos(lower_bound, alignment);
		const auto free_pos    = aligned.value;
		if (!aligned.valid || free_pos < lower_bound || free_pos > range_end ||
		    len > range_end - free_pos) {
			continue;
		}

		AllocatedBlock b {};
		b.size           = len;
		b.start_addr     = free_pos;
		b.gpu_mode       = GpuAccessMode::NoAccess;
		b.map_size       = 0;
		b.map_vaddr      = 0;
		b.prot           = 0;
		b.mode           = VirtualMemory::Mode::NoAccess;
		b.memory_type    = memory_type;
		b.kind           = kind;

		RemoveFreeRange(m_free, free_pos, len);
		EXIT_IF(!m_physical.emplace(b.start_addr, b).second);
		if (kind == AllocationKind::Automatic) {
			AddFreeRange(m_automatic_free, free_pos, len);
		}

		*phys_addr_out = free_pos;
		return true;
	}

	{
		uint64_t    free_total = 0;
		std::string ranges;
		for (const auto& [start, size]: m_free) {
			free_total += size;
			if (ranges.size() < 400) {
				char range[48];
				std::snprintf(range, sizeof(range), " 0x%llx+0x%llx", static_cast<unsigned long long>(start),
				              static_cast<unsigned long long>(size));
				ranges += range;
			}
		}
		Common::DebugFlags::NoteOnce("CapyPS5-Mem", 0x444d4641494cull ^ len,
		                             "direct memory alloc failed: len=0x%llx align=0x%llx search=0x%llx..0x%llx "
		                             "(pool 0x%llx, free 0x%llx):%s",
		                             static_cast<unsigned long long>(len), static_cast<unsigned long long>(alignment),
		                             static_cast<unsigned long long>(search_start),
		                             static_cast<unsigned long long>(search_end),
		                             static_cast<unsigned long long>(Size()),
		                             static_cast<unsigned long long>(free_total), ranges.c_str());
	}
	return false;
}

bool PhysicalMemory::Available(uint64_t search_start, uint64_t search_end, size_t alignment,
                               uint64_t* phys_addr_out, uint64_t* size_out) {
	if (phys_addr_out == nullptr || size_out == nullptr) {
		return false;
	}

	Common::LockGuard lock(m_mutex);

	search_end = std::min<uint64_t>(search_end, Size());
	if (search_start >= search_end) {
		return false;
	}

	uint64_t best_addr = 0;
	uint64_t best_size = 0;

	for (const auto& [range_start, range_size]: m_free) {
		if (range_start >= search_end) {
			break;
		}
		const auto range_end   = std::min<uint64_t>(range_start + range_size, search_end);
		const auto lower_bound = std::max(range_start, search_start);
		const auto aligned     = GetAlignedPos(lower_bound, alignment);
		const auto free_pos    = aligned.value;
		if (aligned.valid && free_pos >= lower_bound && free_pos < range_end &&
		    range_end - free_pos > best_size) {
			best_addr = free_pos;
			best_size = range_end - free_pos;
		}
	}

	if (best_size == 0) {
		return false;
	}

	*phys_addr_out = best_addr;
	*size_out      = best_size;
	return true;
}

void PhysicalMemory::RemoveFreeRange(std::map<uint64_t, uint64_t>& ranges, uint64_t start,
                                     uint64_t size) {
	const auto end   = start + size;
	auto       range = ranges.upper_bound(start);
	if (range != ranges.begin()) {
		--range;
	}
	while (range != ranges.end() && range->first < end) {
		const auto range_start = range->first;
		const auto range_end   = range_start + range->second;
		if (range_end <= start) {
			++range;
			continue;
		}
		range = ranges.erase(range);
		if (range_start < start) {
			ranges.emplace(range_start, start - range_start);
		}
		if (end < range_end) {
			ranges.emplace(end, range_end - end);
		}
	}
}

void PhysicalMemory::AddFreeRange(std::map<uint64_t, uint64_t>& ranges, uint64_t start,
                                  uint64_t size) {
	auto end  = start + size;
	auto next = ranges.lower_bound(start);
	if (next != ranges.begin()) {
		auto previous = std::prev(next);
		if (previous->first + previous->second >= start) {
			start = previous->first;
			end   = std::max(end, previous->first + previous->second);
			next  = ranges.erase(previous);
		}
	}
	while (next != ranges.end() && next->first <= end) {
		end  = std::max(end, next->first + next->second);
		next = ranges.erase(next);
	}
	ranges.emplace(start, end - start);
}

bool PhysicalMemory::ReserveAutomatic(uint64_t size, PhysicalRanges* ranges) {
	Common::LockGuard lock(m_mutex);
	for (const auto& [start, available]: m_automatic_free) {
		const auto length = std::min(size, available);
		ranges->emplace_back(start, length);
		size -= length;
		if (size == 0) {
			for (const auto& [offset, length]: *ranges) {
				RemoveFreeRange(m_automatic_free, offset, length);
			}
			return true;
		}
	}
	ranges->clear();
	return false;
}

void PhysicalMemory::RestoreAutomatic(const PhysicalRanges& ranges) {
	Common::LockGuard lock(m_mutex);
	for (const auto& [start, size]: ranges) {
		AddFreeRange(m_automatic_free, start, size);
	}
}

void PhysicalMemory::ReclaimAutomatic(uint64_t start, uint64_t size) {
	const auto end   = start + size;
	auto       owner = m_physical.upper_bound(start);
	if (owner != m_physical.begin()) {
		--owner;
	}
	bool automatic = false;
	for (; owner != m_physical.end() && owner->first < end; ++owner) {
		const auto& block = owner->second;
		if (block.kind != AllocationKind::Automatic || block.start_addr + block.size <= start) {
			continue;
		}
		const auto first = std::max(start, block.start_addr);
		const auto last  = std::min(end, block.start_addr + block.size);
		AddFreeRange(m_automatic_free, first, last - first);
		automatic = true;
	}
	if (automatic) {
		for (const auto& mapping: m_mappings) {
			const auto first = std::max(start, mapping.start_addr);
			const auto last  = std::min(end, mapping.start_addr + mapping.size);
			if (first < last) {
				RemoveFreeRange(m_automatic_free, first, last - first);
			}
		}
	}
}

bool PhysicalMemory::Release(uint64_t start, size_t len, uint64_t* vaddr, uint64_t* size,
                             GpuAccessMode* gpu_mode) {
	EXIT_IF(vaddr == nullptr);
	EXIT_IF(size == nullptr);
	EXIT_IF(gpu_mode == nullptr);

	Common::LockGuard lock(m_mutex);

	auto next = m_physical.upper_bound(start);
	if (next == m_physical.begin()) {
		return false;
	}
	auto  it = std::prev(next);
	auto& b  = it->second;
	if (b.kind == AllocationKind::Pooled || start < b.start_addr ||
	    start >= b.start_addr + b.size || len > b.start_addr + b.size - start) {
		return false;
	}

	if (b.kind == AllocationKind::Automatic) {
		RemoveFreeRange(m_automatic_free, start, len);
	}

	if (start == b.start_addr && len == b.size) {
		*vaddr    = b.map_vaddr;
		*size     = b.map_size;
		*gpu_mode = b.gpu_mode;

		m_physical.erase(it);
		AddFreeRange(m_free, start, len);
		return true;
	}
	if (start > b.start_addr && start + len < b.start_addr + b.size) {
		auto old_start = b.start_addr;
		auto old_end   = b.start_addr + b.size;

		*vaddr    = (b.map_vaddr != 0 ? b.map_vaddr + (start - old_start) : 0);
		*size     = (b.map_vaddr != 0 ? len : 0);
		*gpu_mode = b.gpu_mode;

		AllocatedBlock right = b;
		right.start_addr     = start + len;
		right.size           = old_end - right.start_addr;
		if (right.map_vaddr != 0) {
			right.map_vaddr += right.start_addr - old_start;
			right.map_size = right.size;
		}

		b.size = start - old_start;
		if (b.map_vaddr != 0) {
			b.map_size = b.size;
		}

		m_physical.emplace(right.start_addr, right);
		AddFreeRange(m_free, start, len);
		return true;
	}
	if (start == b.start_addr && len < b.size) {
		*vaddr    = b.map_vaddr;
		*size     = (b.map_vaddr != 0 ? len : 0);
		*gpu_mode = b.gpu_mode;

		AllocatedBlock remaining = b;
		m_physical.erase(it);
		remaining.start_addr += len;
		remaining.size -= len;
		if (remaining.map_vaddr != 0) {
			remaining.map_vaddr += len;
			remaining.map_size -= len;
		}
		m_physical.emplace(remaining.start_addr, remaining);
		AddFreeRange(m_free, start, len);
		return true;
	}
	if (start > b.start_addr && start + len == b.start_addr + b.size) {
		*vaddr    = (b.map_vaddr != 0 ? b.map_vaddr + (start - b.start_addr) : 0);
		*size     = (b.map_vaddr != 0 ? len : 0);
		*gpu_mode = b.gpu_mode;

		b.size = start - b.start_addr;
		if (b.map_vaddr != 0) {
			b.map_size = b.size;
		}
		AddFreeRange(m_free, start, len);
		return true;
	}

	return false;
}

bool PhysicalMemory::Map(uint64_t vaddr, uint64_t phys_addr, size_t len, int prot,
                         VirtualMemory::Mode mode, GpuAccessMode gpu_mode, const char* name,
                         int memory_type) {
	Common::LockGuard lock(m_mutex);

	if (!CanMapDirect(phys_addr, len)) {
		return false;
	}

	AllocatedBlock mapping {};
	mapping.start_addr  = phys_addr;
	mapping.size        = len;
	mapping.map_vaddr   = vaddr;
	mapping.map_size    = len;
	mapping.host_vaddr  = vaddr;
	mapping.host_size   = len;
	mapping.prot        = prot;
	mapping.mode        = mode;
	mapping.gpu_mode    = gpu_mode;
	mapping.memory_type = memory_type;
	CopyVirtualRangeName(mapping.name, name);
	m_mappings.push_back(mapping);
	RemoveFreeRange(m_automatic_free, phys_addr, len);

	return true;
}

bool PhysicalMemory::CanMapDirect(uint64_t phys_addr, size_t len) {
	std::vector<AllocatedBlock> blocks;
	// Memory-pool pages (sceKernelMemoryPoolExpand) are a legal direct-memory source:
	// Unreal reserves its arenas from the pool and then maps them with
	// sceKernelMapDirectMemory / sceKernelBatchMap. Committed pool pages are still
	// refused by the caller through PooledMemory::CanConsumeDirect.
	return GetAllocatedSpan(phys_addr, len, false, &blocks, true);
}

bool PhysicalMemory::Shrink(uint64_t size) {
	Common::LockGuard lock(m_mutex);
	const auto current = Size();
	if (size == 0 || size > current) {
		return false;
	}
	if (size == current) {
		return true;
	}
	if (!m_physical.empty()) {
		const auto& last = std::prev(m_physical.end())->second;
		if (last.start_addr + last.size > size) {
			return false;
		}
	}
	RemoveFreeRange(m_free, size, current - size);
	g_direct_memory_limit = size;
	return true;
}

bool PhysicalMemory::ReleasePoolExpansion(uint64_t phys_addr, size_t len) {
	Common::LockGuard lock(m_mutex);
	const auto        it = m_physical.find(phys_addr);
	if (it == m_physical.end() || it->second.kind != AllocationKind::Pooled ||
	    it->second.size != len) {
		return false;
	}
	m_physical.erase(it);
	AddFreeRange(m_free, phys_addr, len);
	return true;
}

bool PhysicalMemory::GetAllocatedSpan(uint64_t phys_addr, size_t len, bool skip_gaps,
                                      std::vector<AllocatedBlock>* blocks,
                                      bool allow_pooled) {
	EXIT_IF(blocks == nullptr);
	blocks->clear();
	if (len == 0 || UINT64_MAX - phys_addr < len) {
		return false;
	}

	Common::LockGuard lock(m_mutex);
	const auto        end     = phys_addr + len;
	auto              current = phys_addr;
	auto              block   = m_physical.upper_bound(phys_addr);
	if (block != m_physical.begin()) {
		--block;
	}
	for (; block != m_physical.end() && block->second.start_addr < end; ++block) {
		const auto block_end = block->second.start_addr + block->second.size;
		if (block_end <= current) {
			continue;
		}
		if ((block->second.kind == AllocationKind::Pooled && !allow_pooled) ||
		    (!skip_gaps && current < block->second.start_addr)) {
			return false;
		}
		auto part       = block->second;
		part.start_addr = std::max(current, part.start_addr);
		current         = std::min(end, block_end);
		part.size       = current - part.start_addr;
		blocks->push_back(part);
	}
	return skip_gaps || current == end;
}

bool PhysicalMemory::Unmap(uint64_t vaddr, uint64_t size, GpuAccessMode* gpu_mode,
                           uint64_t* host_vaddr_to_release) {
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_physical_memory_unmaps_before_failure == 0) {
		g_test_physical_memory_unmaps_before_failure = UINT32_MAX;
		return false;
	}
	if (g_test_physical_memory_unmaps_before_failure != UINT32_MAX) {
		g_test_physical_memory_unmaps_before_failure--;
	}
#endif

	EXIT_IF(gpu_mode == nullptr);

	Common::LockGuard lock(m_mutex);

	if (host_vaddr_to_release != nullptr) {
		*host_vaddr_to_release = 0;
	}

	auto set_host_release_if_last = [this, host_vaddr_to_release](uint64_t host_vaddr,
	                                                              uint64_t host_size) {
		if (host_vaddr_to_release == nullptr || host_vaddr == 0 || host_size == 0) {
			return;
		}
		const bool still_mapped = std::any_of(
		    m_mappings.begin(), m_mappings.end(), [host_vaddr, host_size](const auto& block) {
			    return block.host_vaddr == host_vaddr && block.host_size == host_size;
		    });
		if (!still_mapped) {
			*host_vaddr_to_release = host_vaddr;
		}
	};

	for (size_t index = 0; index < m_mappings.size(); ++index) {
		auto& b = m_mappings[index];
		if (vaddr < b.map_vaddr || vaddr >= b.map_vaddr + b.map_size ||
		    size > b.map_vaddr + b.map_size - vaddr) {
			continue;
		}
		*gpu_mode             = b.gpu_mode;
		const auto phys_addr  = b.start_addr + vaddr - b.map_vaddr;
		const auto host_vaddr = b.host_vaddr;
		const auto host_size  = b.host_size;
		if (vaddr == b.map_vaddr && size == b.map_size) {
			m_mappings.erase(m_mappings.begin() + static_cast<std::ptrdiff_t>(index));
			set_host_release_if_last(host_vaddr, host_size);
		} else if (vaddr > b.map_vaddr && vaddr + size < b.map_vaddr + b.map_size) {
			AllocatedBlock right = b;
			right.start_addr += (vaddr + size) - b.map_vaddr;
			right.size      = b.map_vaddr + b.map_size - (vaddr + size);
			right.map_size  = right.size;
			right.map_vaddr = vaddr + size;
			b.size     = vaddr - b.map_vaddr;
			b.map_size = b.size;
			m_mappings.push_back(right);
		} else if (vaddr == b.map_vaddr) {
			b.start_addr += size;
			b.size -= size;
			b.map_vaddr += size;
			b.map_size -= size;
		} else {
			b.size     = vaddr - b.map_vaddr;
			b.map_size = b.size;
		}
		ReclaimAutomatic(phys_addr, size);
		return true;
	}

	return false;
}

void PhysicalMemory::ProtectMapping(uint64_t vaddr, uint64_t size, int prot,
                                    VirtualMemory::Mode mode, GpuAccessMode gpu_mode) {
	Common::LockGuard lock(m_mutex);
	if (size == 0 || UINT64_MAX - vaddr < size) {
		return;
	}

	const auto                  end = vaddr + size;
	std::vector<AllocatedBlock> updated;
	updated.reserve(m_mappings.size() + 2);
	for (const auto& block: m_mappings) {
		const auto block_end = block.map_vaddr + block.map_size;
		if (!VirtualRangesOverlap(vaddr, size, block.map_vaddr, block.map_size)) {
			updated.push_back(block);
			continue;
		}
		const auto overlap_start = std::max(vaddr, block.map_vaddr);
		const auto overlap_end   = std::min(end, block_end);
		if (block.map_vaddr < overlap_start) {
			auto left     = block;
			left.size     = overlap_start - block.map_vaddr;
			left.map_size = left.size;
			updated.push_back(left);
		}
		auto middle       = block;
		middle.start_addr = block.start_addr + overlap_start - block.map_vaddr;
		middle.size       = overlap_end - overlap_start;
		middle.map_vaddr  = overlap_start;
		middle.map_size   = middle.size;
		middle.prot       = prot;
		middle.mode       = mode;
		middle.gpu_mode   = gpu_mode;
		updated.push_back(middle);
		if (overlap_end < block_end) {
			auto right       = block;
			right.start_addr = block.start_addr + overlap_end - block.map_vaddr;
			right.size       = block_end - overlap_end;
			right.map_vaddr  = overlap_end;
			right.map_size   = right.size;
			updated.push_back(right);
		}
	}
	m_mappings = std::move(updated);
}

bool PhysicalMemory::Find(uint64_t phys_addr, bool next, AllocatedBlock* out) {
	EXIT_IF(out == nullptr);

	Common::LockGuard lock(m_mutex);

	auto following = m_physical.upper_bound(phys_addr);
	if (following != m_physical.begin()) {
		const auto& block = std::prev(following)->second;
		if (phys_addr < block.start_addr + block.size) {
			*out = block;
			return true;
		}
	}

	if (next && following != m_physical.end()) {
		*out = following->second;
		return true;
	}

	return false;
}

std::string PhysicalMemory::DescribeSpan(uint64_t phys_addr, uint64_t len) {
	Common::LockGuard lock(m_mutex);

	const auto  end   = phys_addr + len;
	std::string text;
	auto        block = m_physical.upper_bound(phys_addr);
	if (block != m_physical.begin()) {
		--block; // the block containing phys_addr, or the last one before it
	}
	for (int count = 0; block != m_physical.end() && count < 6; ++block, ++count) {
		const auto& b = block->second;
		if (count > 0 && b.start_addr >= end) {
			// The first block after the span shows where allocated memory resumes.
			char part[96];
			std::snprintf(part, sizeof(part), " next 0x%llx+0x%llx kind %d",
			              static_cast<unsigned long long>(b.start_addr),
			              static_cast<unsigned long long>(b.size), static_cast<int>(b.kind));
			text += part;
			break;
		}
		char part[96];
		std::snprintf(part, sizeof(part), " 0x%llx+0x%llx kind %d type %d",
		              static_cast<unsigned long long>(b.start_addr),
		              static_cast<unsigned long long>(b.size), static_cast<int>(b.kind),
		              b.memory_type);
		text += part;
	}
	return text.empty() ? std::string(" nothing allocated") : text;
}

std::vector<PhysicalMemory::AllocatedBlock> PhysicalMemory::FindMappings(uint64_t phys_addr,
                                                                         size_t   len) {
	Common::LockGuard lock(m_mutex);

	std::vector<AllocatedBlock> mappings;
	for (const auto& m: m_mappings) {
		if (!VirtualRangesOverlap(phys_addr, len, m.start_addr, m.size)) {
			continue;
		}

		const uint64_t overlap_start = std::max<uint64_t>(phys_addr, m.start_addr);
		const uint64_t overlap_end   = std::min<uint64_t>(phys_addr + len, m.start_addr + m.size);
		AllocatedBlock part          = m;
		part.start_addr              = overlap_start;
		part.size                    = overlap_end - overlap_start;
		part.map_vaddr += overlap_start - m.start_addr;
		part.map_size = part.size;
		mappings.push_back(part);
	}

	std::sort(mappings.begin(), mappings.end(),
	          [](const auto& a, const auto& b) { return a.map_vaddr < b.map_vaddr; });
	return mappings;
}

bool PhysicalMemory::Find(uint64_t vaddr, uint64_t* base_addr, size_t* len, int* prot,
                          VirtualMemory::Mode* mode, GpuAccessMode* gpu_mode) {
	Common::LockGuard lock(m_mutex);

	return std::any_of(m_mappings.begin(), m_mappings.end(),
	                   [vaddr, base_addr, len, prot, mode, gpu_mode](auto& b) {
		                   if (vaddr >= b.map_vaddr && vaddr < b.map_vaddr + b.map_size) {
			                   if (base_addr != nullptr) {
				                   *base_addr = b.map_vaddr;
			                   }
			                   if (len != nullptr) {
				                   *len = b.map_size;
			                   }
			                   if (prot != nullptr) {
				                   *prot = b.prot;
			                   }
			                   if (mode != nullptr) {
				                   *mode = b.mode;
			                   }
			                   if (gpu_mode != nullptr) {
				                   *gpu_mode = b.gpu_mode;
			                   }

			                   return true;
		                   }
		                   return false;
	                   });
}

void PhysicalMemory::SetVirtualRangeName(uint64_t vaddr, uint64_t len, const char* name) {
	Common::LockGuard lock(m_mutex);

	for (auto& b: m_mappings) {
		if (VirtualRangesOverlap(vaddr, len, b.map_vaddr, b.map_size)) {
			CopyVirtualRangeName(b.name, name);
		}
	}
}

bool FlexibleMemory::Map(uint64_t vaddr, size_t len, int prot, VirtualMemory::Mode mode,
                         GpuAccessMode gpu_mode, const char* name) {
	Common::LockGuard lock(m_mutex);

	const auto available = (Size() >= m_allocated_total ? Size() - m_allocated_total : 0);
	if (len == 0 || len > available) {
		LOGF_COLOR(Log::Color::Red,
		           "\t flexible memory exhausted: configured = 0x%016" PRIx64
		           ", allocated = 0x%016" PRIx64 ", available = 0x%016" PRIx64
		           ", requested = 0x%016" PRIx64 "\n",
		           Size(), m_allocated_total, available, static_cast<uint64_t>(len));
		return false;
	}

	std::vector<AllocatedBlock> blocks;
	auto                        current   = vaddr;
	auto                        remaining = static_cast<uint64_t>(len);
	for (const auto& [backing_offset, free_size]: m_free) {
		if (remaining == 0) {
			break;
		}
		const auto     chunk = std::min(remaining, free_size);
		AllocatedBlock block {};
		block.map_vaddr      = current;
		block.map_size       = chunk;
		block.backing_offset = backing_offset;
		block.host_vaddr     = vaddr;
		block.host_size      = len;
		block.prot           = prot;
		block.mode           = mode;
		block.gpu_mode       = gpu_mode;
		CopyVirtualRangeName(block.name, name);
		blocks.push_back(block);
		current += chunk;
		remaining -= chunk;
	}
	if (remaining != 0) {
		return false;
	}

	std::vector<AllocatedBlock> mapped;
	for (const auto& block: blocks) {
		if (!g_guest_address_space->ZeroBacking(block.backing_offset, block.map_size)) {
			for (auto it = mapped.rbegin(); it != mapped.rend(); ++it) {
				EXIT_IF(!g_guest_address_space->UnmapBacking(it->map_vaddr, it->map_size));
			}
			return false;
		}
		if (!g_guest_address_space->MapBacking(block.map_vaddr, block.map_size,
		                                       block.backing_offset, block.mode)) {
			for (auto it = mapped.rbegin(); it != mapped.rend(); ++it) {
				EXIT_IF(!g_guest_address_space->UnmapBacking(it->map_vaddr, it->map_size));
			}
			return false;
		}
		mapped.push_back(block);
	}

	for (const auto& block: blocks) {
		auto next = m_free.upper_bound(block.backing_offset);
		EXIT_IF(next == m_free.begin());
		auto range = std::prev(next);
		EXIT_IF(block.backing_offset < range->first ||
		        block.map_size > range->first + range->second - block.backing_offset);
		ConsumeFreeRange(range, block.backing_offset, block.map_size);
		m_allocated.push_back(block);
	}
	std::sort(m_allocated.begin(), m_allocated.end(),
	          [](const auto& left, const auto& right) { return left.map_vaddr < right.map_vaddr; });
	m_allocated_total += len;

	return true;
}

bool FlexibleMemory::Unmap(uint64_t vaddr, uint64_t size, GpuAccessMode* gpu_mode,
                           uint64_t* host_vaddr_to_release) {
	EXIT_IF(gpu_mode == nullptr);

	Common::LockGuard lock(m_mutex);

	if (host_vaddr_to_release != nullptr) {
		*host_vaddr_to_release = 0;
	}
	if (size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}

	const auto end     = vaddr + size;
	auto       current = vaddr;
	bool       found   = false;
	for (const auto& block: m_allocated) {
		if (block.map_vaddr + block.map_size <= current) {
			continue;
		}
		if (block.map_vaddr > current || block.map_vaddr >= end) {
			break;
		}
		if (!found) {
			*gpu_mode = block.gpu_mode;
			found     = true;
		}
		current = std::min(end, block.map_vaddr + block.map_size);
		if (current == end) {
			break;
		}
	}
	if (!found || current != end || !g_guest_address_space->UnmapBacking(vaddr, size)) {
		return false;
	}

	std::vector<AllocatedBlock> remaining;
	remaining.reserve(m_allocated.size() + 1);
	uint64_t removed = 0;
	for (const auto& block: m_allocated) {
		const auto block_end = block.map_vaddr + block.map_size;
		if (!VirtualRangesOverlap(vaddr, size, block.map_vaddr, block.map_size)) {
			remaining.push_back(block);
			continue;
		}
		const auto overlap_start = std::max(vaddr, block.map_vaddr);
		const auto overlap_end   = std::min(end, block_end);
		const auto overlap_size  = overlap_end - overlap_start;
		AddFreeRange(block.backing_offset + overlap_start - block.map_vaddr, overlap_size);
		removed += overlap_size;

		if (block.map_vaddr < overlap_start) {
			auto left     = block;
			left.map_size = overlap_start - block.map_vaddr;
			remaining.push_back(left);
		}
		if (overlap_end < block_end) {
			auto right           = block;
			right.map_vaddr      = overlap_end;
			right.map_size       = block_end - overlap_end;
			right.backing_offset = block.backing_offset + overlap_end - block.map_vaddr;
			remaining.push_back(right);
		}
	}
	EXIT_IF(removed != size || removed > m_allocated_total);
	m_allocated = std::move(remaining);
	m_allocated_total -= removed;
	return true;
}

void FlexibleMemory::ConsumeFreeRange(std::map<uint64_t, uint64_t>::iterator range, uint64_t start,
                                      uint64_t size) {
	const auto range_start = range->first;
	const auto range_end   = range->first + range->second;
	m_free.erase(range);
	if (range_start < start) {
		m_free.emplace(range_start, start - range_start);
	}
	if (start + size < range_end) {
		m_free.emplace(start + size, range_end - start - size);
	}
}

void FlexibleMemory::AddFreeRange(uint64_t start, uint64_t size) {
	auto end  = start + size;
	auto next = m_free.lower_bound(start);
	if (next != m_free.begin()) {
		auto previous = std::prev(next);
		if (previous->first + previous->second >= start) {
			start = previous->first;
			end   = std::max(end, previous->first + previous->second);
			next  = m_free.erase(previous);
		}
	}
	while (next != m_free.end() && next->first <= end) {
		end  = std::max(end, next->first + next->second);
		next = m_free.erase(next);
	}
	m_free.emplace(start, end - start);
}

bool FlexibleMemory::Snapshot(uint64_t vaddr, uint64_t size, std::vector<AllocatedBlock>* blocks) {
	EXIT_IF(blocks == nullptr);
	Common::LockGuard lock(m_mutex);
	blocks->clear();
	if (size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}

	const auto end     = vaddr + size;
	auto       current = vaddr;
	for (const auto& block: m_allocated) {
		const auto block_end = block.map_vaddr + block.map_size;
		if (block_end <= current) {
			continue;
		}
		if (block.map_vaddr > current || block.map_vaddr >= end) {
			break;
		}
		const auto part_end = std::min(end, block_end);
		auto       part     = block;
		part.map_vaddr      = current;
		part.map_size       = part_end - current;
		part.backing_offset += current - block.map_vaddr;
		blocks->push_back(part);
		current = part_end;
		if (current == end) {
			return true;
		}
	}
	blocks->clear();
	return false;
}

bool FlexibleMemory::Restore(const std::vector<AllocatedBlock>& blocks) {
	Common::LockGuard lock(m_mutex);
	if (blocks.empty()) {
		return false;
	}

	for (const auto& block: blocks) {
		auto next = m_free.upper_bound(block.backing_offset);
		if (next == m_free.begin()) {
			return false;
		}
		const auto range = std::prev(next);
		if (block.backing_offset < range->first ||
		    block.map_size > range->first + range->second - block.backing_offset) {
			return false;
		}
	}

	std::vector<AllocatedBlock> mapped;
	for (const auto& block: blocks) {
		if (!g_guest_address_space->MapBacking(block.map_vaddr, block.map_size,
		                                       block.backing_offset, block.mode)) {
			for (auto it = mapped.rbegin(); it != mapped.rend(); ++it) {
				EXIT_IF(!g_guest_address_space->UnmapBacking(it->map_vaddr, it->map_size));
			}
			return false;
		}
		mapped.push_back(block);
	}

	for (const auto& block: blocks) {
		auto next = m_free.upper_bound(block.backing_offset);
		EXIT_IF(next == m_free.begin());
		auto range = std::prev(next);
		ConsumeFreeRange(range, block.backing_offset, block.map_size);
		m_allocated.push_back(block);
		m_allocated_total += block.map_size;
	}
	std::sort(m_allocated.begin(), m_allocated.end(),
	          [](const auto& left, const auto& right) { return left.map_vaddr < right.map_vaddr; });
	return true;
}

void FlexibleMemory::Protect(uint64_t vaddr, uint64_t size, int prot, VirtualMemory::Mode mode,
                             GpuAccessMode gpu_mode) {
	Common::LockGuard lock(m_mutex);
	if (size == 0 || UINT64_MAX - vaddr < size) {
		return;
	}

	const auto                  end = vaddr + size;
	std::vector<AllocatedBlock> updated;
	updated.reserve(m_allocated.size() + 2);
	for (const auto& block: m_allocated) {
		const auto block_end = block.map_vaddr + block.map_size;
		if (!VirtualRangesOverlap(vaddr, size, block.map_vaddr, block.map_size)) {
			updated.push_back(block);
			continue;
		}
		const auto overlap_start = std::max(vaddr, block.map_vaddr);
		const auto overlap_end   = std::min(end, block_end);
		if (block.map_vaddr < overlap_start) {
			auto left     = block;
			left.map_size = overlap_start - block.map_vaddr;
			updated.push_back(left);
		}
		auto middle           = block;
		middle.map_vaddr      = overlap_start;
		middle.map_size       = overlap_end - overlap_start;
		middle.backing_offset = block.backing_offset + overlap_start - block.map_vaddr;
		middle.prot           = prot;
		middle.mode           = mode;
		middle.gpu_mode       = gpu_mode;
		updated.push_back(middle);
		if (overlap_end < block_end) {
			auto right           = block;
			right.map_vaddr      = overlap_end;
			right.map_size       = block_end - overlap_end;
			right.backing_offset = block.backing_offset + overlap_end - block.map_vaddr;
			updated.push_back(right);
		}
	}
	m_allocated = std::move(updated);
}

bool FlexibleMemory::Find(uint64_t vaddr, uint64_t* base_addr, size_t* len, int* prot,
                          VirtualMemory::Mode* mode, GpuAccessMode* gpu_mode) {
	Common::LockGuard lock(m_mutex);

	return std::any_of(m_allocated.begin(), m_allocated.end(),
	                   [vaddr, base_addr, len, prot, mode, gpu_mode](auto& b) {
		                   if (vaddr >= b.map_vaddr && vaddr < b.map_vaddr + b.map_size) {
			                   if (base_addr != nullptr) {
				                   *base_addr = b.map_vaddr;
			                   }
			                   if (len != nullptr) {
				                   *len = b.map_size;
			                   }
			                   if (prot != nullptr) {
				                   *prot = b.prot;
			                   }
			                   if (mode != nullptr) {
				                   *mode = b.mode;
			                   }
			                   if (gpu_mode != nullptr) {
				                   *gpu_mode = b.gpu_mode;
			                   }

			                   return true;
		                   }
		                   return false;
	                   });
}

void FlexibleMemory::SetVirtualRangeName(uint64_t vaddr, uint64_t len, const char* name) {
	Common::LockGuard lock(m_mutex);

	for (auto& b: m_allocated) {
		if (VirtualRangesOverlap(vaddr, len, b.map_vaddr, b.map_size)) {
			CopyVirtualRangeName(b.name, name);
		}
	}
}

uint64_t FlexibleMemory::Available() {
	Common::LockGuard lock(m_mutex);

	return (Size() >= m_allocated_total ? Size() - m_allocated_total : 0);
}

void PooledMemory::AddFreeUnlocked(uint64_t start, uint64_t size) {
	if (size == 0) {
		return;
	}

	m_free.push_back({start, size});
	std::sort(m_free.begin(), m_free.end(),
	          [](const auto& left, const auto& right) { return left.start < right.start; });

	std::vector<PhysicalRange> merged;
	for (const auto& range: m_free) {
		if (!merged.empty() && range.start <= merged.back().start + merged.back().size) {
			const auto end =
			    std::max(merged.back().start + merged.back().size, range.start + range.size);
			merged.back().size = end - merged.back().start;
		} else {
			merged.push_back(range);
		}
	}
	m_free = std::move(merged);
}

void PooledMemory::Expand(uint64_t phys_addr, uint64_t size) {
	Common::LockGuard lock(m_mutex);
	m_expansions.push_back({phys_addr, size});
	AddFreeUnlocked(phys_addr, size);
}

bool PooledMemory::ReleaseExpansion(uint64_t phys_addr, uint64_t size) {
	Common::LockGuard lock(m_mutex);
	const auto        expansion = std::find_if(m_expansions.begin(), m_expansions.end(),
	                                           [phys_addr, size](const auto& range) {
		                                    return range.start == phys_addr && range.size == size;
	                                           });
	if (expansion == m_expansions.end()) {
		return false;
	}
	if (std::any_of(m_mappings.begin(), m_mappings.end(), [phys_addr, size](const auto& mapping) {
		    return VirtualRangesOverlap(phys_addr, size, mapping.phys_addr, mapping.size);
	    })) {
		return false;
	}

	const auto end = phys_addr + size;
	const auto free_range =
	    std::find_if(m_free.begin(), m_free.end(), [phys_addr, end](const auto& r) {
		    return phys_addr >= r.start && end <= r.start + r.size;
	    });
	if (free_range == m_free.end()) {
		return false;
	}

	const auto old        = *free_range;
	const auto old_end    = old.start + old.size;
	const auto left_size  = phys_addr - old.start;
	const auto right_size = old_end - end;
	m_free.erase(free_range);
	if (left_size != 0) {
		m_free.push_back({old.start, left_size});
	}
	if (right_size != 0) {
		m_free.push_back({end, right_size});
	}
	std::sort(m_free.begin(), m_free.end(),
	          [](const auto& left, const auto& right) { return left.start < right.start; });
	m_expansions.erase(expansion);
	return true;
}

bool PooledMemory::Allocate(uint64_t vaddr, uint64_t size, GpuAccessMode gpu_mode,
                            std::vector<Mapping>* mappings) {
	EXIT_IF(mappings == nullptr);
	mappings->clear();
	if (vaddr == 0 || size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}

	Common::LockGuard lock(m_mutex);
	auto              free      = m_free;
	auto              current   = vaddr;
	auto              remaining = size;
	for (auto& range: free) {
		if (remaining == 0 || range.size == 0) {
			continue;
		}
		const auto part_size = std::min(range.size, remaining);
		mappings->push_back({current, part_size, range.start, gpu_mode});
		range.start += part_size;
		range.size -= part_size;
		current += part_size;
		remaining -= part_size;
	}
	if (remaining != 0) {
		mappings->clear();
		return false;
	}

	free.erase(
	    std::remove_if(free.begin(), free.end(), [](const auto& range) { return range.size == 0; }),
	    free.end());
	m_free = std::move(free);
	m_mappings.insert(m_mappings.end(), mappings->begin(), mappings->end());
	return true;
}

bool PooledMemory::QueryUnlocked(uint64_t vaddr, uint64_t size,
                                 std::vector<Mapping>* mappings) const {
	EXIT_IF(mappings == nullptr);
	mappings->clear();
	if (vaddr == 0 || size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}

	const auto end     = vaddr + size;
	auto       current = vaddr;
	while (current < end) {
		const auto it =
		    std::find_if(m_mappings.begin(), m_mappings.end(), [current](const auto& m) {
			    return current >= m.vaddr && current < m.vaddr + m.size;
		    });
		if (it == m_mappings.end()) {
			mappings->clear();
			return false;
		}
		const auto part_size = std::min(end, it->vaddr + it->size) - current;
		mappings->push_back(
		    {current, part_size, it->phys_addr + (current - it->vaddr), it->gpu_mode});
		current += part_size;
	}
	return true;
}

bool PooledMemory::Query(uint64_t vaddr, uint64_t size, std::vector<Mapping>* mappings) {
	Common::LockGuard lock(m_mutex);
	return QueryUnlocked(vaddr, size, mappings);
}

bool PooledMemory::Release(uint64_t vaddr, uint64_t size, GpuAccessMode* gpu_mode) {
	EXIT_IF(gpu_mode == nullptr);

	Common::LockGuard    lock(m_mutex);
	std::vector<Mapping> released;
	if (!QueryUnlocked(vaddr, size, &released)) {
		return false;
	}

	*gpu_mode                = released.front().gpu_mode;
	const auto           end = vaddr + size;
	std::vector<Mapping> kept;
	for (const auto& mapping: m_mappings) {
		const auto mapping_end = mapping.vaddr + mapping.size;
		const auto cut_start   = std::max(vaddr, mapping.vaddr);
		const auto cut_end     = std::min(end, mapping_end);
		if (cut_start >= cut_end) {
			kept.push_back(mapping);
			continue;
		}
		if (mapping.vaddr < cut_start) {
			auto left = mapping;
			left.size = cut_start - mapping.vaddr;
			kept.push_back(left);
		}
		if (cut_end < mapping_end) {
			auto right      = mapping;
			right.vaddr     = cut_end;
			right.size      = mapping_end - cut_end;
			right.phys_addr = mapping.phys_addr + (cut_end - mapping.vaddr);
			kept.push_back(right);
		}
	}
	m_mappings = std::move(kept);
	for (const auto& mapping: released) {
		AddFreeUnlocked(mapping.phys_addr, mapping.size);
	}
	return true;
}

// Direct mappings may target pages that sceKernelMemoryPoolExpand reserved: Unreal's PS5
// allocator expands the pool once and then maps its arena pages with sceKernelBatchMap, so
// pool physical memory is a legal direct-memory source. Borrowed pages leave the pool's free
// list so a later pool commit cannot hand the same physical page to a second owner, and they
// are returned once the direct mapping goes away. The expansion itself is untouched: it is
// still released only as a whole, and only once every page is free again.
bool PooledMemory::CanConsumeDirect(uint64_t phys_addr, uint64_t size) {
	if (size == 0 || UINT64_MAX - phys_addr < size) {
		return false;
	}

	Common::LockGuard lock(m_mutex);
	return !IsPhysicallyCommittedUnlocked(phys_addr, size);
}

bool PooledMemory::ConsumeDirect(uint64_t phys_addr, uint64_t size) {
	if (size == 0 || UINT64_MAX - phys_addr < size) {
		return false;
	}

	Common::LockGuard lock(m_mutex);
	const auto       end = phys_addr + size;
	for (const auto& expansion: m_expansions) {
		const auto overlap_start = std::max<uint64_t>(phys_addr, expansion.start);
		const auto overlap_end   = std::min<uint64_t>(end, expansion.start + expansion.size);
		if (overlap_start >= overlap_end) {
			continue;
		}
		auto current = overlap_start;
		while (current < overlap_end) {
			const auto free_range = std::find_if(m_free.begin(), m_free.end(),
			                                     [current](const auto& range) {
			                                     	return current >= range.start &&
			                                     	       current < range.start + range.size;
			                                     });
			if (free_range != m_free.end()) {
				const auto covered =
				    std::min<uint64_t>(overlap_end, free_range->start + free_range->size);
				RemoveFreeUnlocked(current, covered - current);
				current = covered;
				continue;
			}
			// Not free: committed to a pool reservation (rejected up front by
			// CanConsumeDirect, so unreachable here) or already borrowed by another direct
			// mapping, which is the guest's own alias. Skip to the next boundary either way.
			uint64_t next = overlap_end;
			for (const auto& range: m_free) {
				if (range.start > current && range.start < next) {
					next = range.start;
				}
			}
			for (const auto& mapping: m_mappings) {
				if (mapping.phys_addr > current && mapping.phys_addr < next) {
					next = mapping.phys_addr;
				}
			}
			current = next;
		}
	}
	return true;
}

void PooledMemory::ReleaseDirect(uint64_t phys_addr, uint64_t size) {
	if (size == 0 || UINT64_MAX - phys_addr < size) {
		return;
	}

	Common::LockGuard lock(m_mutex);
	const auto       end = phys_addr + size;
	for (const auto& expansion: m_expansions) {
		const auto overlap_start = std::max<uint64_t>(phys_addr, expansion.start);
		const auto overlap_end   = std::min<uint64_t>(end, expansion.start + expansion.size);
		if (overlap_start >= overlap_end) {
			continue;
		}
		auto current = overlap_start;
		while (current < overlap_end) {
			const auto free_range = std::find_if(m_free.begin(), m_free.end(),
			                                     [current](const auto& range) {
			                                     	return current >= range.start &&
			                                     	       current < range.start + range.size;
			                                     });
			if (free_range != m_free.end()) {
				current = std::min<uint64_t>(overlap_end, free_range->start + free_range->size);
				continue;
			}
			const auto committed = std::find_if(
			    m_mappings.begin(), m_mappings.end(), [current](const auto& mapping) {
				    return current >= mapping.phys_addr &&
				           current < mapping.phys_addr + mapping.size;
			    });
			if (committed != m_mappings.end()) {
				// Pages backing a pool reservation keep their owner.
				current = std::min<uint64_t>(overlap_end,
				                           committed->phys_addr + committed->size);
				continue;
			}
			// Borrowed by the direct mapping that is going away: return the whole segment,
			// up to the next free or committed boundary.
			uint64_t next = overlap_end;
			for (const auto& range: m_free) {
				if (range.start > current && range.start < next) {
					next = range.start;
				}
			}
			for (const auto& mapping: m_mappings) {
				if (mapping.phys_addr > current && mapping.phys_addr < next) {
					next = mapping.phys_addr;
				}
			}
			AddFreeUnlocked(current, next - current);
			current = next;
		}
	}
}

void PooledMemory::RemoveFreeUnlocked(uint64_t start, uint64_t size) {
	const auto end = start + size;
	std::vector<PhysicalRange> kept;
	kept.reserve(m_free.size() + 1);
	for (const auto& range: m_free) {
		const auto range_end = range.start + range.size;
		if (range_end <= start || end <= range.start) {
			kept.push_back(range);
			continue;
		}
		if (range.start < start) {
			kept.push_back({range.start, start - range.start});
		}
		if (end < range_end) {
			kept.push_back({end, range_end - end});
		}
	}
	m_free = std::move(kept);
}

bool PooledMemory::IsPhysicallyCommittedUnlocked(uint64_t phys_addr, uint64_t size) const {
	const auto end = phys_addr + size;
	return std::any_of(m_mappings.begin(), m_mappings.end(),
	                   [phys_addr, end](const auto& mapping) {
		                   return phys_addr < mapping.phys_addr + mapping.size &&
		                          mapping.phys_addr < end;
	                   });
}

uint64_t PooledMemory::Available() {
	Common::LockGuard lock(m_mutex);
	uint64_t          available = 0;
	for (const auto& range: m_free) {
		available += range.size;
	}
	return available;
}

std::vector<PooledMemory::Mapping> PooledMemory::GetMappings() {
	Common::LockGuard lock(m_mutex);
	return m_mappings;
}

static bool UnmapPooledBackingTransactional(const std::vector<PooledMemory::Mapping>& mappings,
                                            VirtualMemory::Mode                       mode) {
	std::vector<PooledMemory::Mapping> removed;
	for (const auto& mapping: mappings) {
		if (!g_guest_address_space->UnmapBacking(mapping.vaddr, mapping.size)) {
			for (auto it = removed.rbegin(); it != removed.rend(); ++it) {
				auto       failure_reason = GuestBackingStore::FailureReason::None;
				const bool restored       = g_guest_address_space->MapBacking(
				    it->vaddr, it->size, it->phys_addr, mode, &failure_reason);
				if (!restored) {
					EXIT("pooled-memory unmap rollback failed: %s\n",
					     GuestBackingStore::GetFailureReasonName(failure_reason));
				}
			}
			return false;
		}
		removed.push_back(mapping);
	}
	return true;
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
static int MapFlexibleMemoryUnfolded(void** addr_in_out, size_t len, int prot, int flags,
                                     const char* name);

static int MapFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags,
                             const char* name) {
	if (addr_in_out == nullptr) {
		return MapFlexibleMemoryUnfolded(addr_in_out, len, prot, flags, name);
	}
	const auto    original      = reinterpret_cast<uint64_t>(*addr_in_out);
	constexpr int GuestMapFixed = 0x10;
	const auto remapped = (flags & GuestMapFixed) != 0 ? PrepareRemapRange(original, len) : 0;
	const auto folded   = remapped != 0 ? remapped : FoldGuestAddress(original);
	*addr_in_out        = reinterpret_cast<void*>(folded);
	const int result    = MapFlexibleMemoryUnfolded(addr_in_out, len, prot, flags, name);
	if (folded != original && reinterpret_cast<uint64_t>(*addr_in_out) == folded) {
		*addr_in_out = reinterpret_cast<void*>(original);
	} else if (folded != original && result != OK) {
		*addr_in_out = reinterpret_cast<void*>(original);
	}
	if (result == OK && remapped != 0) {
		MarkRemapPages(original, len, true);
	}
	return result;
}

static int MapFlexibleMemoryUnfolded(void** addr_in_out, size_t len, int prot, int flags,
                             const char* name) {
	EXIT_NOT_IMPLEMENTED(addr_in_out == nullptr);

	constexpr size_t   PAGE_SIZE                = 0x4000;
	constexpr size_t   MAXIMUM_NAME_SIZE        = 32;
	constexpr uint64_t DEFAULT_PS5_BASE         = 0x200000000;
	constexpr uint32_t GUEST_MAP_FIXED          = 0x10;
	constexpr uint32_t GUEST_MAP_NO_OVERWRITE   = 0x80;
	constexpr uint32_t GUEST_MAP_DMEM_COMPAT    = 0x400;
	constexpr uint32_t GUEST_MAP_UNKNOWN_8000   = 0x8000;
	constexpr uint32_t GUEST_MAP_NO_COALESCE    = 0x400000;
	constexpr uint32_t GUEST_MAP_ALIGNMENT_MASK = 0xff000000;
	constexpr uint32_t SUPPORTED_MAP_BITS       = GUEST_MAP_FIXED | GUEST_MAP_NO_OVERWRITE |
	                                              GUEST_MAP_DMEM_COMPAT | GUEST_MAP_UNKNOWN_8000 |
	                                              GUEST_MAP_NO_COALESCE | GUEST_MAP_ALIGNMENT_MASK;

	if (len == 0 || (len & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}
	if (len > g_flexible_memory->Available()) {
		return KERNEL_ERROR_ENOMEM;
	}

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= MAXIMUM_NAME_SIZE) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	const auto map_flags       = static_cast<uint32_t>(flags);
	const auto alignment_shift = (map_flags & GUEST_MAP_ALIGNMENT_MASK) >> 24u;
	if ((map_flags & ~SUPPORTED_MAP_BITS) != 0 ||
	    (alignment_shift != 0 && (alignment_shift < 14 || alignment_shift > 31))) {
		LOGF_COLOR(Log::Color::Red, "\t unsupported flags = 0x%08" PRIx32 "\n", map_flags);
		return KERNEL_ERROR_EINVAL;
	}
	const uint64_t map_alignment =
	    alignment_shift != 0 ? uint64_t {1} << alignment_shift : PAGE_SIZE;

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;
	GpuAccessMode       gpu_mode = GpuAccessMode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode, &gpu_mode)) {
		EXIT("unknown prot: %d\n", prot);
	}

	auto     in_addr         = reinterpret_cast<uint64_t>(*addr_in_out);
	uint64_t out_addr        = 0;
	bool     reserved_target = false;

	if ((flags & GUEST_MAP_FIXED) != 0) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1)) != 0 ||
		    (in_addr & (map_alignment - 1u)) != 0) {
			return KERNEL_ERROR_EINVAL;
		}
		if ((flags & GUEST_MAP_NO_OVERWRITE) != 0 && g_virtual_ranges->HasGuestOverlap(in_addr, len)) {
			return KERNEL_ERROR_ENOMEM;
		}
		std::vector<VirtualRanges::Range> reserved_ranges;
		if (g_virtual_ranges->QuerySpan(in_addr, len, &reserved_ranges) &&
		    std::all_of(reserved_ranges.begin(), reserved_ranges.end(), [](const auto& range) {
			    return range.type == VirtualRangeType::Reserved;
		    })) {
			UnmapGpuRange(in_addr, len);
			reserved_target = true;
			out_addr        = in_addr;
		}
		if (!reserved_target && ReplaceFixedRangeWithReserved(in_addr, len)) {
			reserved_target = true;
			out_addr        = in_addr;
		}
		if (!reserved_target && ReserveInsideClippedReservation(in_addr, len)) {
			UnmapGpuRange(in_addr, len, true);
			reserved_target = true;
			out_addr        = in_addr;
		}
	} else {
		const auto search_addr = (in_addr != 0 ? in_addr : DEFAULT_PS5_BASE);
		out_addr               = FindGuestFreeRange(search_addr, len, map_alignment);
		if (out_addr != 0) {
			UnmapGpuRange(out_addr, len);
		}
	}

	*addr_in_out = reinterpret_cast<void*>(out_addr);

	if (out_addr == 0) {
		return KERNEL_ERROR_ENOMEM;
	}

	if (!g_flexible_memory->Map(out_addr, len, prot, mode, gpu_mode, name)) {
		LOGF_COLOR(Log::Color::Red, "\t [Fail]\n");
		return KERNEL_ERROR_ENOMEM;
	}

	const bool published = reserved_target
	                           ? g_virtual_ranges->ReplaceSpan(
	                                 out_addr, len, VirtualRangeType::Reserved, 0, prot, 0,
	                                 VirtualRangeType::Flexible, name,
	                                 (map_flags & GUEST_MAP_NO_COALESCE) != 0)
	                           : g_virtual_ranges->Add(out_addr, len, 0, prot, 0,
	                                                   VirtualRangeType::Flexible, name,
	                                                   (map_flags & GUEST_MAP_NO_COALESCE) != 0);
	if (!published) {
		GpuAccessMode rollback_gpu_mode = GpuAccessMode::NoAccess;
		EXIT_IF(!g_flexible_memory->Unmap(out_addr, len, &rollback_gpu_mode));
		return KERNEL_ERROR_EBUSY;
	}

	LOGF("\t in_addr  = 0x%016" PRIx64 "\n"
	     "\t out_addr = 0x%016" PRIx64 "\n"
	     "\t size     = %" PRIu64 "\n"
	     "\t mode     = %s\n"
	     "\t flags    = 0x%08" PRIx32 "\n"
	     "\t name     = %s\n"
	     "\t gpu_mode = %s\n",
	     in_addr, out_addr, len, magic_enum::enum_name(mode), static_cast<uint32_t>(flags), name,
	     magic_enum::enum_name(gpu_mode));

	MapGpuRange(out_addr, len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(out_addr, len);
	}

	return OK;
}

int32_t KYTY_SYSV_ABI KernelMapNamedFlexibleMemory(void** addr_in_out, size_t len, int prot,
                                                   int flags, const char* name) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapFlexibleMemory(addr_in_out, len, prot, flags, name);
}

int KYTY_SYSV_ABI KernelMapFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapFlexibleMemory(addr_in_out, len, prot, flags, "");
}

int KYTY_SYSV_ABI KernelSetPrtAperture(int index, void* addr, size_t len) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto address = reinterpret_cast<uint64_t>(addr);

	LOGF("\t index = %d\n"
	     "\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     index, address, static_cast<uint64_t>(len));

	if (index < 0 || index > PRT_APERTURE_MAX_INDEX) {
		return KERNEL_ERROR_EINVAL;
	}

	const bool valid = len == 0 || (address != 0 && (address & (PRT_PAGE_SIZE - 1u)) == 0 &&
	                                (len & (PRT_PAGE_SIZE - 1u)) == 0 &&
	                                address >= PRT_APERTURE_START && len <= PRT_APERTURE_END - address);
	Common::DebugFlags::NoteOnce("CapyPS5-Prt", (address >> 14u) ^ static_cast<uint64_t>(index),
	                             "SetPrtAperture index=%d addr=0x%llx len=0x%llx%s", index,
	                             static_cast<unsigned long long>(address),
	                             static_cast<unsigned long long>(len), valid ? "" : " rejected");
	if (!valid) {
		return KERNEL_ERROR_EINVAL;
	}

	PrtAperture old {};
	{
		Common::LockGuard lock(g_prt_aperture_mutex);
		old = g_prt_apertures[static_cast<size_t>(index)];
	}
	if (old.size != 0) {
		UnmapGpuRange(old.address, old.size);
	}
	{
		Common::LockGuard lock(g_prt_aperture_mutex);
		g_prt_apertures[static_cast<size_t>(index)] =
		    len == 0 ? PrtAperture {} : PrtAperture {address, static_cast<uint64_t>(len)};
	}
	if (len != 0) {
		MapGpuRange(address, len);
	}

	LOGF_COLOR(Log::Color::Green, "\t[Ok]\n");

	return OK;
}

int KYTY_SYSV_ABI KernelGetPrtAperture(int index, void** addr, size_t* len) {
	PRINT_NAME();

	LOGF("\t index = %d\n"
	     "\t addr  = %p\n"
	     "\t len   = %p\n",
	     index, static_cast<void*>(addr), static_cast<void*>(len));

	if (index < 0 || index > PRT_APERTURE_MAX_INDEX) {
		return KERNEL_ERROR_EINVAL;
	}

	if (addr == nullptr || len == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	PrtAperture aperture {};
	{
		Common::LockGuard lock(g_prt_aperture_mutex);
		aperture = g_prt_apertures[static_cast<size_t>(index)];
	}

	*addr = reinterpret_cast<void*>(aperture.address);
	*len  = static_cast<size_t>(aperture.size);

	LOGF_COLOR(Log::Color::Green,
	           "\t *addr = 0x%016" PRIx64 "\n"
	           "\t *len  = 0x%016" PRIx64 "\n"
	           "\t[Ok]\n",
	           aperture.address, aperture.size);

	return OK;
}

// Names change in whole 16 KiB pages, like protections.
static int RenameVirtualRange(uint64_t vaddr, uint64_t len, const char* name) {
	constexpr uint64_t page_size   = 0x4000;
	const auto         start       = vaddr & ~(page_size - 1);
	const auto         page_offset = vaddr - start;
	if (len > UINT64_MAX - (page_size - 1) - page_offset) {
		return KERNEL_ERROR_EINVAL;
	}
	if (len != 0) {
		g_virtual_ranges->Rename(start, (page_offset + len + page_size - 1) & ~(page_size - 1),
		                         name);
	}
	return OK;
}

int KYTY_SYSV_ABI KernelSetVirtualRangeName(const void* addr, uint64_t len, const char* name) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n"
	     "\t len  = 0x%016" PRIx64 "\n"
	     "\t name = %s\n",
	     vaddr, len, name != nullptr ? name : "(null)");

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= KERNEL_MAXIMUM_NAME_LENGTH) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	g_physical_memory->SetVirtualRangeName(vaddr, len, name);
	g_flexible_memory->SetVirtualRangeName(vaddr, len, name);
	return RenameVirtualRange(vaddr, len, name);
}

int KYTY_SYSV_ABI KernelClearVirtualRangeName(const void* addr, uint64_t len) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n"
	     "\t len  = 0x%016" PRIx64 "\n",
	     vaddr, len);

	g_physical_memory->SetVirtualRangeName(vaddr, len, "");
	g_flexible_memory->SetVirtualRangeName(vaddr, len, "");
	return RenameVirtualRange(vaddr, len, "");
}

static bool FreeGuestMemoryOwner(uint64_t vaddr, uint64_t size) {
	return g_guest_address_space->ReleaseCommitted(vaddr, size) &&
	       g_virtual_ranges->Remove(vaddr, size);
}

// Unmaps [vaddr, vaddr + len), which lies inside `range`.
static int UnmapMemoryOwner(const VirtualRanges::Range& range, uint64_t vaddr, size_t len) {
	if (IsReservedRangeType(range.type)) {
		if (!g_guest_address_space->ReleaseFree(vaddr, len)) {
			return KERNEL_ERROR_EACCES;
		}
		g_virtual_ranges->Remove(vaddr, len);
		return OK;
	}
	if (range.type == VirtualRangeType::Code || range.type == VirtualRangeType::Runtime) {
		return FreeGuestMemoryOwner(vaddr, len) ? OK : KERNEL_ERROR_EACCES;
	}

	GpuAccessMode gpu_mode       = GpuAccessMode::NoAccess;
	bool          owner_unmapped = false;
	if (range.type == VirtualRangeType::Pooled) {
		std::vector<PooledMemory::Mapping> mappings;
		if (g_pooled_memory->Query(vaddr, len, &mappings)) {
			VirtualMemory::Mode mode        = VirtualMemory::Mode::NoAccess;
			GpuAccessMode       decoded_gpu = GpuAccessMode::NoAccess;
			owner_unmapped = DecodeMemoryProtection(range.protection, &mode, &decoded_gpu) &&
			                 UnmapPooledBackingTransactional(mappings, mode);
			if (owner_unmapped && !g_pooled_memory->Release(vaddr, len, &gpu_mode)) {
				EXIT("failed to release unmapped pooled-memory range\n");
			}
		}
		if (!owner_unmapped) {
			return KERNEL_ERROR_EACCES;
		}
	} else if (range.type == VirtualRangeType::Direct) {
		VirtualMemory::Mode direct_mode   = VirtualMemory::Mode::NoAccess;
		GpuAccessMode       direct_gpu    = GpuAccessMode::NoAccess;
		const auto          direct_offset = range.offset + vaddr - range.start;
		if (DecodeMemoryProtection(range.protection, &direct_mode, &direct_gpu) &&
		    g_guest_address_space->BackingContains(vaddr, len) &&
		    g_guest_address_space->UnmapBacking(vaddr, len)) {
			uint64_t ignored_host = 0;
			if (g_physical_memory->Unmap(vaddr, len, &gpu_mode, &ignored_host)) {
				owner_unmapped = true;
				// A pool page may be direct-mapped at several VAs; the borrow returns to
				// the pool only when the last view of it goes away.
				if (g_physical_memory->FindMappings(direct_offset, len).empty()) {
					g_pooled_memory->ReleaseDirect(direct_offset, len);
				}
			} else {
				EXIT_IF(!g_guest_address_space->MapBacking(vaddr, len, direct_offset, direct_mode));
			}
		}
	} else if (range.type == VirtualRangeType::Stack) {
		owner_unmapped = g_guest_address_space->ReleaseCommitted(vaddr, len);
	} else {
		uint64_t ignored_host = 0;
		owner_unmapped        = g_flexible_memory->Unmap(vaddr, len, &gpu_mode, &ignored_host);
	}
	if (!owner_unmapped) {
		return KERNEL_ERROR_EACCES;
	}

	g_virtual_ranges->Remove(vaddr, len);

	if (g_free_callback != nullptr && IsCommittedRangeType(range.type)) {
		g_free_callback(vaddr, len);
	}
	if (range.type == VirtualRangeType::Pooled) {
		MemoryPoolSubtractCommitted(len);
	}

	return OK;
}

// Takes the range off the GPU first; a failed unmap gives a committed range back to it.
static int UnmapMemoryRange(const VirtualRanges::Range& range, uint64_t vaddr, size_t len) {
	UnmapGpuRange(vaddr, len);
	const int result = UnmapMemoryOwner(range, vaddr, len);
	if (result != OK && IsCommittedRangeType(range.type)) {
		MapGpuRange(vaddr, len);
	}
	return result;
}

// The ABI entry point and batch operations hold g_memory_operation_mutex.
static int UnmapMemoryUnfolded(uint64_t vaddr, size_t len);

// `debug.capy.munmap_holes` (default 1): sceKernelMunmap follows the rules a PS5 was measured
// with (firmware 13.40): pages without a mapping in the range are skipped, a range with nothing
// mapped returns 0, and an unaligned start is rounded down. 0 restores the old checks (EACCES for
// any hole, EINVAL for an unaligned start).
static bool MunmapHolesEnabled() {
	static Common::DebugFlags::CachedValue enabled("debug.capy.munmap_holes", 1);
	return enabled.Get() != 0;
}

// The guest range sceKernelMunmap works on. The start is rounded down and the end up to 16 KiB;
// EINVAL for length 0, a start in the first page, a range that wraps and one that ends above
// 0x800000000000. A PS4 title keeps the old start rule (16 KiB aligned, else EINVAL): rounding a
// 4 KiB aligned start of a PS4 game down to 16 KiB could unmap the end of a neighbouring mapping.
// The checks run on the guest address, before it is folded to the host one.
static int MunmapGuestRange(uint64_t vaddr, uint64_t len, uint64_t* start, uint64_t* size) {
	constexpr uint64_t page_size   = 0x4000;
	constexpr uint64_t address_end = 0x800000000000;

	const bool ps4 = Graphics::ShaderRecompiler::Decoder::GetGuestIsa() ==
	                 Graphics::ShaderRecompiler::Decoder::GuestIsa::Gfx7;
	if (len == 0 || (ps4 && (vaddr & (page_size - 1)) != 0)) {
		return KERNEL_ERROR_EINVAL;
	}
	*start = vaddr & ~(page_size - 1);
	*size  = (vaddr - *start + len + page_size - 1) & ~(page_size - 1);
	if (*start < page_size || *start > address_end || *size > address_end - *start) {
		return KERNEL_ERROR_EINVAL;
	}
	return OK;
}

static int UnmapMemory(uint64_t vaddr, size_t len) {
	uint64_t start = vaddr;
	uint64_t size  = len;
	if (MunmapHolesEnabled()) {
		if (const int result = MunmapGuestRange(vaddr, len, &start, &size); result != OK) {
			return result;
		}
		// A size that rounds to 0 removes nothing, as on the console.
		if (size == 0) {
			return OK;
		}
	}
	const auto host   = FoldGuestAddress(start);
	const int  result = UnmapMemoryUnfolded(host, size);
	if (result == OK && host != start && IsRemappedGuestAddress(start)) {
		MarkRemapPages(start, size, false);
		// The window's block stays the guest's: keep it out of hint-less searches.
		if (!g_virtual_ranges->HasOverlap(host, size)) {
			(void)g_virtual_ranges->Add(host, size, 0, 0, 0, VirtualRangeType::Reserved, "remap");
		}
	}
	return result;
}

static int UnmapMemoryUnfolded(uint64_t vaddr, size_t len) {
	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     vaddr, len);

	constexpr uint64_t page_size = 0x4000;
	if (len == 0 || (vaddr & (page_size - 1)) != 0 || len > UINT64_MAX - vaddr - (page_size - 1)) {
		return KERNEL_ERROR_EINVAL;
	}
	len = (len + page_size - 1) & ~(page_size - 1);
	std::vector<VirtualRanges::Range> ranges;
	if (MunmapHolesEnabled()) {
		// The pieces that are mapped; holes and a fully empty range are skipped.
		g_virtual_ranges->QueryFragments(vaddr, len, &ranges);
	} else if (!g_virtual_ranges->QuerySpan(vaddr, len, &ranges)) {
		return KERNEL_ERROR_EACCES;
	}
#if defined(__ANDROID__)
	{
		static Common::DebugFlags::CachedValue unmap_log("debug.capy.unmap_log", 0);
		if (unmap_log.Get() != 0 && IsGpuAddressRange(vaddr, len)) {
			for (const auto& range: ranges) {
				__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Unmap", "unmap 0x%llx+0x%llx type=%d memtype=%d",
				                    static_cast<unsigned long long>(range.start), static_cast<unsigned long long>(range.size),
				                    static_cast<int>(range.type), range.memory_type);
			}
		}
	}
#endif
	for (const auto& range: ranges) {
		const int result = UnmapMemoryRange(range, range.start, range.size);
		if (result != OK) {
			return result;
		}
	}
	return OK;
}

int KYTY_SYSV_ABI KernelMunmap(uint64_t vaddr, size_t len) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return UnmapMemory(vaddr, len);
}

bool IsAmmMemoryRange(uint64_t vaddr, size_t size) {
	constexpr uint64_t page_size = 0x4000;
	return size != 0 && ((vaddr | size) & (page_size - 1)) == 0 &&
	       vaddr >= kExtendedMemoryBase && vaddr < kExtendedMemoryBase + kExtendedMemorySize &&
	       size <= kExtendedMemoryBase + kExtendedMemorySize - vaddr;
}

// A PRT range holds its addresses without physical memory; CPU access faults.
int MapPrtMemory(uint64_t vaddr, size_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(vaddr, size)) {
		return KERNEL_ERROR_EINVAL;
	}
	return ReplaceFixedRangeWithReserved(vaddr, size) ? OK : KERNEL_ERROR_EINVAL;
}

int UnmapAmmMemory(uint64_t vaddr, size_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(vaddr, size)) {
		return KERNEL_ERROR_EINVAL;
	}
	const auto end = vaddr + size;
	while (vaddr < end) {
		VirtualRanges::Range range {};
		// An AMM unmap accepts holes, including a completely unmapped range.
		if (!g_virtual_ranges->Query(vaddr, 1, &range) || range.start >= end) {
			break;
		}
		vaddr            = std::max(vaddr, range.start);
		const auto chunk = std::min(end, range.start + range.size) - vaddr;
		const int  result = UnmapMemoryRange(range, vaddr, chunk);
		if (result != OK) {
			return result;
		}
		vaddr += chunk;
	}
	return OK;
}

int KYTY_SYSV_ABI KernelGetDirectMemoryType(int64_t phys_addr, int* type_out, int64_t* start_out,
                                            int64_t* end_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	if (type_out == nullptr || start_out == nullptr || end_out == nullptr || phys_addr < 0) {
		return KERNEL_ERROR_EINVAL;
	}
	PhysicalMemory::AllocatedBlock block {};
	if (!g_physical_memory->Find(static_cast<uint64_t>(phys_addr), false, &block)) {
		return KERNEL_ERROR_ENOENT;
	}
	*type_out  = block.memory_type;
	*start_out = static_cast<int64_t>(block.start_addr);
	*end_out   = static_cast<int64_t>(block.start_addr + block.size);
	return OK;
}

size_t KYTY_SYSV_ABI KernelGetDirectMemorySize() {
	PRINT_NAME();

	return PhysicalMemory::Size();
}

int KYTY_SYSV_ABI KernelAvailableDirectMemorySize(int64_t search_start, int64_t search_end,
                                                  size_t alignment, int64_t* phys_addr_out,
                                                  size_t* size_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n",
	     search_start, search_end, static_cast<uint64_t>(alignment));

	if (phys_addr_out == nullptr || size_out == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	*phys_addr_out = 0;
	*size_out      = 0;

	if (search_start < 0 || search_end < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	if (search_end <= search_start) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_ENOMEM;
	}

	uint64_t phys_addr = 0;
	uint64_t size      = 0;
	if (!g_physical_memory->Available(static_cast<uint64_t>(search_start),
	                                  static_cast<uint64_t>(search_end), alignment, &phys_addr,
	                                  &size)) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_ENOMEM;
	}

	*phys_addr_out = static_cast<int64_t>(phys_addr);
	*size_out      = static_cast<size_t>(size);

	LOGF_COLOR(Log::Color::Green,
	           "\t phys_addr = 0x%016" PRIx64 "\n"
	           "\t size      = 0x%016" PRIx64 "\n"
	           "\t[Ok]\n",
	           phys_addr, size);

	return OK;
}

int KYTY_SYSV_ABI KernelGetPageTableStats(int* cpu_total, int* cpu_available, int* gpu_total,
                                          int* gpu_available) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	if (cpu_total == nullptr || cpu_available == nullptr || gpu_total == nullptr ||
	    gpu_available == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	const auto used     = (g_virtual_ranges != nullptr ? g_virtual_ranges->CountPageTables()
	                                                   : VirtualRanges::PageTables {});
	const auto cpu_used = used.cpu;
	const auto gpu_used = used.gpu;

	*cpu_total     = PAGE_TABLE_POOL_ENTRIES;
	*gpu_total     = PAGE_TABLE_POOL_ENTRIES;
	*cpu_available = PAGE_TABLE_POOL_ENTRIES -
	                 static_cast<int>(std::min<uint64_t>(cpu_used, PAGE_TABLE_POOL_ENTRIES));
	*gpu_available = PAGE_TABLE_POOL_ENTRIES -
	                 static_cast<int>(std::min<uint64_t>(gpu_used, PAGE_TABLE_POOL_ENTRIES));

	LOGF_COLOR(Log::Color::Green,
	           "\t cpu_total     = %d\n"
	           "\t cpu_available = %d\n"
	           "\t gpu_total     = %d\n"
	           "\t gpu_available = %d\n"
	           "\t[Ok]\n",
	           *cpu_total, *cpu_available, *gpu_total, *gpu_available);

	return OK;
}

int KYTY_SYSV_ABI KernelDirectMemoryQuery(int64_t offset, int flags, void* info, size_t info_size) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t offset    = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t info_size = 0x%016" PRIx64 "\n",
	     offset, flags, info_size);

	struct QueryInfo {
		int64_t start;
		int64_t end;
		int     memory_type;
	};

	if (offset < 0 || (flags != 0 && flags != 1) || info_size != sizeof(QueryInfo) ||
	    info == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	auto* query_info = static_cast<QueryInfo*>(info);

	PhysicalMemory::AllocatedBlock block {};
	{
		Common::LockGuard lock(g_physical_memory->GetMutex());
		const auto&       blocks  = g_physical_memory->GetPhysicalBlocks();
		auto              current = blocks.upper_bound(static_cast<uint64_t>(offset));
		if (current != blocks.begin()) {
			auto previous = std::prev(current);
			if (static_cast<uint64_t>(offset) <
			    previous->second.start_addr + previous->second.size) {
				current = previous;
			}
		}
		if (current == blocks.end() ||
		    (flags == 0 && (static_cast<uint64_t>(offset) < current->second.start_addr ||
		                    static_cast<uint64_t>(offset) >=
		                        current->second.start_addr + current->second.size))) {
			if (flags == 1 && static_cast<uint64_t>(offset) < PhysicalMemory::Size()) {
				query_info->start       = static_cast<int64_t>(PhysicalMemory::Size());
				query_info->end         = static_cast<int64_t>(PhysicalMemory::Size());
				query_info->memory_type = 0;
				LOGF_COLOR(Log::Color::Green, "\t terminal    = true\n\t[Ok]\n");
				return OK;
			}

			LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
			return KERNEL_ERROR_EACCES;
		}

		block        = current->second;
		uint64_t end = block.start_addr + block.size;
		for (auto following = std::next(current);
		     following != blocks.end() && following->second.start_addr == end &&
		     following->second.memory_type == block.memory_type;
		     ++following) {
			end += following->second.size;
		}
		block.size = end - block.start_addr;
	}

	query_info->start       = static_cast<int64_t>(block.start_addr);
	query_info->end         = static_cast<int64_t>(block.start_addr + block.size);
	query_info->memory_type = block.memory_type;

	LOGF_COLOR(Log::Color::Green,
	           "\t start       = %016" PRIx64 "\n"
	           "\t end         = %016" PRIx64 "\n"
	           "\t memory_type = %d\n"
	           "\t[Ok]\n",
	           query_info->start, query_info->end, query_info->memory_type);

	return OK;
}

int AllocateDirectMemory(int64_t search_start, int64_t search_end, size_t len, size_t alignment,
                         int memory_type, int64_t* phys_addr_out, bool automatic) {

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t memory_type  = %d\n",
	     search_start, search_end, len, alignment, memory_type);

	constexpr uint64_t PAGE_SIZE = 0x4000;
	if (search_start < 0 || search_end <= search_start || len == 0 ||
	    (len & (PAGE_SIZE - 1u)) != 0 || (alignment != 0 && (alignment & (PAGE_SIZE - 1u)) != 0) ||
	    phys_addr_out == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	uint64_t addr = 0;
	const auto kind = automatic ? PhysicalMemory::AllocationKind::Automatic
	                            : PhysicalMemory::AllocationKind::Direct;
	if (!g_physical_memory->Alloc(search_start, search_end, len, alignment, &addr, memory_type,
	                              kind)) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_EAGAIN;
	}

	*phys_addr_out = static_cast<int64_t>(addr);

	LOGF_COLOR(Log::Color::Green, "\tphys_addr    = %016" PRIx64 "\n\t[Ok]\n", addr);

	return OK;
}

int KYTY_SYSV_ABI KernelAllocateDirectMemory(int64_t search_start, int64_t search_end, size_t len,
                                             size_t alignment, int memory_type,
                                             int64_t* phys_addr_out) {
	PRINT_NAME();
	return AllocateDirectMemory(search_start, search_end, len, alignment, memory_type,
	                            phys_addr_out);
}

int KYTY_SYSV_ABI KernelAllocateMainDirectMemory(size_t len, size_t alignment, int memory_type,
                                                 int64_t* phys_addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t memory_type  = %d\n",
	     len, alignment, memory_type);

	return KernelAllocateDirectMemory(0, static_cast<int64_t>(PhysicalMemory::Size()), len,
	                                  alignment, memory_type, phys_addr_out);
}

// The last direct-memory releases, named when a mapping finds its memory unallocated (a BatchMap
// that failed with ENOMEM could not tell a released range from one never allocated).
// Guarded by g_memory_operation_mutex.
struct DirectRelease {
	uint64_t start  = 0;
	uint64_t len    = 0;
	uint64_t serial = 0;
};
static std::array<DirectRelease, 32> g_recent_releases {};
static uint64_t                      g_release_serial = 0;

static void NoteDirectRelease(uint64_t start, uint64_t len) {
	auto& slot = g_recent_releases[g_release_serial % g_recent_releases.size()];
	slot       = {start, len, ++g_release_serial};
}

static void NoteUnallocatedDirectMap(uint64_t offset, uint64_t len) {
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1) >= 16) {
		return;
	}
	std::string released;
	for (const auto& release: g_recent_releases) {
		if (release.serial != 0 && VirtualRangesOverlap(offset, len, release.start, release.len)) {
			char part[96];
			std::snprintf(part, sizeof(part), " 0x%llx+0x%llx (release #%llu of %llu)",
			              static_cast<unsigned long long>(release.start),
			              static_cast<unsigned long long>(release.len),
			              static_cast<unsigned long long>(release.serial),
			              static_cast<unsigned long long>(g_release_serial));
			released += part;
		}
	}
	const auto blocks = g_physical_memory->DescribeSpan(offset, len);
	LOGF("\t direct memory 0x%016" PRIx64 "+0x%016" PRIx64 " is not fully allocated: blocks%s; released%s\n",
	     offset, len, blocks.c_str(), released.empty() ? " (none recently)" : released.c_str());
#if defined(__ANDROID__)
	__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Mem",
	                    "direct memory 0x%llx+0x%llx is not fully allocated (pool 0x%llx): blocks%s; released%s",
	                    static_cast<unsigned long long>(offset), static_cast<unsigned long long>(len),
	                    static_cast<unsigned long long>(PhysicalMemory::Size()), blocks.c_str(),
	                    released.empty() ? " (none recently)" : released.c_str());
#endif
}

static int ReleaseDirectMemoryInternal(int64_t start, size_t len, bool skip_gaps) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	NoteDirectRelease(static_cast<uint64_t>(start), len);

	if (g_pooled_memory->ReleaseExpansion(static_cast<uint64_t>(start), len)) {
		if (!g_physical_memory->ReleasePoolExpansion(static_cast<uint64_t>(start), len)) {
			EXIT("failed to release physical pool expansion\n");
		}
		return OK;
	}

	std::vector<PhysicalMemory::AllocatedBlock> allocated_span;
	if (!g_physical_memory->GetAllocatedSpan(static_cast<uint64_t>(start), len, skip_gaps,
	                                         &allocated_span)) {
		return KERNEL_ERROR_EACCES;
	}

	const auto mapped_aliases = g_physical_memory->FindMappings(start, len);
	for (const auto& alias: mapped_aliases) {
		VirtualRanges::Range range {};
		if (!g_guest_address_space->BackingContains(alias.map_vaddr, alias.map_size) ||
		    !g_virtual_ranges->Query(alias.map_vaddr, 0, &range) ||
		    range.type != VirtualRangeType::Direct ||
		    alias.map_size > range.start + range.size - alias.map_vaddr) {
			EXIT("direct-memory alias escaped guest address-space ownership\n");
		}
	}

	for (const auto& alias: mapped_aliases) {
		UnmapGpuRange(alias.map_vaddr, alias.map_size, true); // the memory is released
	}

	auto restore_gpu_aliases = [&mapped_aliases]() {
		for (const auto& alias: mapped_aliases) {
			MapGpuRange(alias.map_vaddr, alias.map_size);
		}
	};
	auto restore_owner_aliases = [](const std::vector<PhysicalMemory::AllocatedBlock>& aliases) {
		for (auto it = aliases.rbegin(); it != aliases.rend(); ++it) {
			EXIT_IF(!g_guest_address_space->MapBacking(it->map_vaddr, it->map_size, it->start_addr,
			                                           it->mode));
		}
	};

	std::vector<PhysicalMemory::AllocatedBlock> owner_unmapped;
	for (const auto& alias: mapped_aliases) {
		if (!g_guest_address_space->UnmapBacking(alias.map_vaddr, alias.map_size)) {
			restore_owner_aliases(owner_unmapped);
			restore_gpu_aliases();
			return KERNEL_ERROR_EACCES;
		}
		owner_unmapped.push_back(alias);
	}

	std::vector<PhysicalMemory::AllocatedBlock> metadata_unmapped;
	for (const auto& alias: mapped_aliases) {
		GpuAccessMode alias_gpu_mode = GpuAccessMode::NoAccess;
		if (!g_physical_memory->Unmap(alias.map_vaddr, alias.map_size, &alias_gpu_mode)) {
			for (const auto& removed: metadata_unmapped) {
				EXIT_IF(!g_physical_memory->Map(removed.map_vaddr, removed.start_addr,
				                                removed.map_size, removed.prot, removed.mode,
				                                removed.gpu_mode, removed.name,
				                                removed.memory_type));
			}
			restore_owner_aliases(owner_unmapped);
			restore_gpu_aliases();
			return KERNEL_ERROR_EACCES;
		}
		metadata_unmapped.push_back(alias);
	}

	for (const auto& alias: mapped_aliases) {
		EXIT_IF(!g_virtual_ranges->Remove(alias.map_vaddr, alias.map_size));
	}

	for (const auto& block: allocated_span) {
		uint64_t      unused_vaddr = 0;
		uint64_t      unused_size  = 0;
		GpuAccessMode unused_gpu   = GpuAccessMode::NoAccess;
		EXIT_IF(!g_physical_memory->Release(block.start_addr, block.size, &unused_vaddr,
		                                    &unused_size, &unused_gpu));
	}

	if (g_free_callback != nullptr) {
		for (const auto& alias: mapped_aliases) {
			g_free_callback(alias.map_vaddr, alias.map_size);
		}
	}

	return OK;
}

static int ValidateDirectReleaseRange(int64_t start, size_t len) {
	constexpr uint64_t PAGE_SIZE = 0x4000;
	return start < 0 || (static_cast<uint64_t>(start) & (PAGE_SIZE - 1u)) != 0 ||
	               (len & (PAGE_SIZE - 1u)) != 0
	           ? KERNEL_ERROR_EINVAL
	           : OK;
}

int KYTY_SYSV_ABI KernelReleaseDirectMemory(int64_t start, size_t len) {
	PRINT_NAME();

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     start, len);

	const int validation = ValidateDirectReleaseRange(start, len);
	if (validation != OK) {
		return validation;
	}
	if (len != 0) {
		// An unchecked release frees the allocated parts and skips the unallocated ones.
		(void)ReleaseDirectMemoryInternal(start, len, true);
	}
	return OK;
}

int KYTY_SYSV_ABI KernelCheckedReleaseDirectMemory(int64_t start, size_t len) {
	PRINT_NAME();

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     start, len);

	const int validation = ValidateDirectReleaseRange(start, len);
	if (validation != OK || len == 0) {
		return validation;
	}

	const int result = ReleaseDirectMemoryInternal(start, len, false);
	return result == KERNEL_ERROR_EACCES ? KERNEL_ERROR_ENOENT : result;
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
// Logs which check of MapDirectMemoryUnfolded ran out (Guri's BatchMap failed with ENOMEM).
static int MapDirectNoMemory(int line) {
#if defined(__ANDROID__)
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1) < 16) {
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Mem", "MapDirectMemory: ENOMEM at line %d", line);
	}
#endif
	return KERNEL_ERROR_ENOMEM;
}

static int MapDirectMemoryUnfolded(void** addr, size_t len, int prot, int flags,
                                   int64_t direct_memory_start, size_t alignment, const char* name,
                                   int type);

static int MapDirectMemory(void** addr, size_t len, int prot, int flags,
                           int64_t direct_memory_start, size_t alignment, const char* name,
                           int type = -1) {
	if (addr == nullptr) {
		return MapDirectMemoryUnfolded(addr, len, prot, flags, direct_memory_start, alignment, name, type);
	}
	const auto    original      = reinterpret_cast<uint64_t>(*addr);
	constexpr int GuestMapFixed = 0x10;
	const auto remapped = (flags & GuestMapFixed) != 0 ? PrepareRemapRange(original, len) : 0;
	const auto folded   = remapped != 0 ? remapped : FoldGuestAddress(original);
	*addr               = reinterpret_cast<void*>(folded);
	const int result =
	    MapDirectMemoryUnfolded(addr, len, prot, flags, direct_memory_start, alignment, name, type);
	if (folded != original && (result != OK || reinterpret_cast<uint64_t>(*addr) == folded)) {
		*addr = reinterpret_cast<void*>(original);
	}
	if (result == OK && remapped != 0) {
		MarkRemapPages(original, len, true);
	}
	return result;
}

static int MapDirectMemoryUnfolded(void** addr, size_t len, int prot, int flags,
                                   int64_t direct_memory_start, size_t alignment, const char* name,
                                   int type) {
	if (addr == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}
	constexpr uint64_t PAGE_SIZE              = 0x4000;
	constexpr int      GUEST_MAP_FIXED        = 0x10;
	constexpr int      GUEST_MAP_NO_OVERWRITE = 0x80;

	if (len == 0 || (len & (PAGE_SIZE - 1u)) != 0 || direct_memory_start < 0 ||
	    (static_cast<uint64_t>(direct_memory_start) & (PAGE_SIZE - 1u)) != 0 ||
	    (alignment != 0 && (alignment & (alignment - 1u)) != 0 &&
	     (alignment & (PAGE_SIZE - 1u)) != 0)) {
		return KERNEL_ERROR_EINVAL;
	}
	if ((prot & PROT_CPU_EXEC) != 0) {
		return KERNEL_ERROR_EACCES;
	}

	bool fixed        = ((flags & GUEST_MAP_FIXED) != 0);
	bool no_overwrite = ((flags & GUEST_MAP_NO_OVERWRITE) != 0);

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;
	GpuAccessMode       gpu_mode = GpuAccessMode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode, &gpu_mode)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (!g_physical_memory->CanMapDirect(static_cast<uint64_t>(direct_memory_start), len)) {
		NoteUnallocatedDirectMap(static_cast<uint64_t>(direct_memory_start), len);
		return MapDirectNoMemory(__LINE__);
	}
	if (!g_pooled_memory->CanConsumeDirect(static_cast<uint64_t>(direct_memory_start), len)) {
		return MapDirectNoMemory(__LINE__);
	}

	auto     in_addr         = reinterpret_cast<uint64_t>(*addr);
	uint64_t out_addr        = 0;
	bool     shared_backing  = false;
	bool     reserved_target = false;
	bool     adopted_target  = false;
	auto     shared_failure  = GuestBackingStore::FailureReason::None;
	// Direct mappings must remain views of the single backing object. Anonymous fallbacks break
	// aliasing and lose direct-memory contents when a range is unmapped and mapped again.
	auto map_shared_fixed = [&](uint64_t target_addr) -> bool {
		return g_guest_address_space->MapBacking(target_addr, len, direct_memory_start, mode,
		                                         &shared_failure);
	};
	std::vector<PhysicalMemory::AllocatedBlock> replaced_mappings;
	auto restore_mappings = [&](size_t count, bool restore_views) {
		for (size_t index = 0; index < count; ++index) {
			const auto& old = replaced_mappings[index];
			if (restore_views) {
				EXIT_IF(!g_guest_address_space->MapBacking(old.map_vaddr, old.map_size,
				                                           old.start_addr, old.mode));
			}
			EXIT_IF(!g_physical_memory->Map(old.map_vaddr, old.start_addr, old.map_size,
			                               old.prot, old.mode, old.gpu_mode, old.name,
			                               old.memory_type));
			(void)g_pooled_memory->ConsumeDirect(old.start_addr, old.map_size);
		}
		MapGpuRange(in_addr, len);
	};
	if (fixed) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1u)) != 0 ||
		    (alignment != 0 && in_addr % alignment != 0)) {
			return KERNEL_ERROR_EINVAL;
		}
		if (no_overwrite && g_virtual_ranges->HasGuestOverlap(in_addr, len)) {
			return MapDirectNoMemory(__LINE__);
		}

		std::vector<VirtualRanges::Range> reserved_ranges;
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
		if (g_virtual_ranges->QuerySpan(in_addr, len, &reserved_ranges) &&
		    std::all_of(reserved_ranges.begin(), reserved_ranges.end(), [](const auto& range) {
			    return range.type == VirtualRangeType::Direct;
		    })) {
			uint64_t covered = 0;
			{
				Common::LockGuard lock(g_physical_memory->GetMutex());
				for (const auto& mapping: g_physical_memory->GetMappings()) {
					const auto start = std::max(in_addr, mapping.map_vaddr);
					const auto end = std::min(in_addr + len, mapping.map_vaddr + mapping.map_size);
					if (start >= end) {
						continue;
					}
					auto old = mapping;
					old.start_addr += start - old.map_vaddr;
					old.map_vaddr = start;
					old.size = old.map_size = end - start;
					covered += old.map_size;
					replaced_mappings.push_back(old);
				}
			}
			if (covered != len) {
				return KERNEL_ERROR_EBUSY;
			}
			UnmapGpuRange(in_addr, len);
			for (size_t index = 0; index < replaced_mappings.size(); ++index) {
				const auto& old = replaced_mappings[index];
				GpuAccessMode old_gpu_mode = GpuAccessMode::NoAccess;
				if (!g_physical_memory->Unmap(old.map_vaddr, old.map_size, &old_gpu_mode)) {
					restore_mappings(index, false);
					return KERNEL_ERROR_EBUSY;
				}
				if (g_physical_memory->FindMappings(old.start_addr, old.map_size).empty()) {
					g_pooled_memory->ReleaseDirect(old.start_addr, old.map_size);
				}
			}
			// Keep the old view accessible until mmap atomically replaces it. In particular,
			// do not publish a temporary reserved/PROT_NONE range between two direct views.
			if (!map_shared_fixed(in_addr)) {
				restore_mappings(replaced_mappings.size(), true);
				return MapDirectNoMemory(__LINE__);
			}
			out_addr       = in_addr;
			shared_backing = true;
		} else
#endif
		{
			if (g_virtual_ranges->QuerySpan(in_addr, len, &reserved_ranges) &&
			    std::all_of(reserved_ranges.begin(), reserved_ranges.end(), [](const auto& range) {
				    return range.type == VirtualRangeType::Reserved;
			    })) {
				UnmapGpuRange(in_addr, len);
				reserved_target = true;
			}
			if (!reserved_target && ReplaceFixedRangeWithReserved(in_addr, len)) {
				reserved_target = true;
			}
			if (!reserved_target && ReserveInsideClippedReservation(in_addr, len)) {
				UnmapGpuRange(in_addr, len, true);
				reserved_target = true;
			}
			if (!reserved_target && in_addr > HOST_USER_MAX && in_addr + len <= (1ull << 48u) &&
			    !g_virtual_ranges->HasOverlap(in_addr, len) &&
			    g_guest_address_space->AdoptHostRange(in_addr, len)) {
				// A PS5-style fixed target such as
				// 0xe3ffffc000 folds to an address above HOST_USER_MAX (here 0x63ffffc000),
				// a band no startup reservation covers. Games treat MAP_FIXED as guaranteed
				// and write through the pointer whatever mmap returns, which terminated My
				// First Gran Turismo with status 321. Adopt exactly the window the folded
				// address names: the JIT folds guest data accesses the same way, so the
				// backing view placed here is what the game touches.
				UnmapGpuRange(in_addr, len, true);
				reserved_target = true;
				adopted_target  = true;
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_INFO, "CapyPS5-Mem",
				                    "adopted host window 0x%llx size 0x%llx for fixed direct mapping",
				                    static_cast<unsigned long long>(in_addr),
				                    static_cast<unsigned long long>(len));
#endif
			}
			if (!reserved_target) {
#if defined(__ANDROID__)
				{
					std::vector<VirtualRanges::Range> spans;
					const bool ok = g_virtual_ranges->QuerySpan(in_addr, len, &spans);
					__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Mem", "fixed map 0x%llx+0x%llx: span query %d, %zu ranges",
					                    static_cast<unsigned long long>(in_addr), static_cast<unsigned long long>(len), ok ? 1 : 0, spans.size());
					for (const auto& r: spans) {
						__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Mem", "  range 0x%llx+0x%llx type=%d prot=0x%x name=%s",
						                    static_cast<unsigned long long>(r.start), static_cast<unsigned long long>(r.size),
						                    static_cast<int>(r.type), r.protection, r.name);
					}
				}
#endif
				return MapDirectNoMemory(__LINE__);
			}
			if (map_shared_fixed(in_addr)) {
				out_addr       = in_addr;
				shared_backing = true;
			}
		}
	} else {
		constexpr size_t DEFAULT_ALIGNMENT = 0x4000;
		alignment                          = (alignment != 0 ? alignment : DEFAULT_ALIGNMENT);
		std::vector<VirtualRanges::Range> reserved_ranges;
		if (in_addr != 0 && g_virtual_ranges->QuerySpan(in_addr, len, &reserved_ranges) &&
		    std::all_of(reserved_ranges.begin(), reserved_ranges.end(), [](const auto& range) {
			    return range.type == VirtualRangeType::Reserved;
		    })) {
			UnmapGpuRange(in_addr, len);
			reserved_target = true;
			if (map_shared_fixed(in_addr)) {
				out_addr       = in_addr;
				shared_backing = true;
			}
		}
		if (!reserved_target) {
			out_addr = FindGuestFreeRange(in_addr, len, alignment);
			if (out_addr != 0) {
				UnmapGpuRange(out_addr, len, true); // a free range: nothing to keep
				shared_backing = map_shared_fixed(out_addr);
				if (!shared_backing) {
					out_addr = 0;
				}
			}
		}
	}

	*addr = reinterpret_cast<void*>(out_addr);

	const char* shared_reason = "n/a";
	if (!shared_backing) {
		shared_reason = GuestBackingStore::GetFailureReasonName(shared_failure);
	}

	LOGF("\t in_addr  = 0x%016" PRIx64 "\n"
	     "\t out_addr = 0x%016" PRIx64 "\n"
	     "\t dmem     = 0x%016" PRIx64 "\n"
	     "\t size     = 0x%016" PRIx64 "\n"
	     "\t mode     = %s\n"
	     "\t flags    = 0x%08" PRIx32 "\n"
	     "\t align    = 0x%016" PRIx64 "\n"
	     "\t gpu_mode = %s\n"
	     "\t shared   = %s\n"
	     "\t reason   = %s\n",
	     in_addr, out_addr, static_cast<uint64_t>(direct_memory_start), len,
	     magic_enum::enum_name(mode), static_cast<uint32_t>(flags), alignment,
	     magic_enum::enum_name(gpu_mode), shared_backing ? "yes" : "no", shared_reason);

	if (out_addr == 0) {
#if defined(__ANDROID__)
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Mem",
		                    "direct map failed: in 0x%llx len 0x%llx dmem 0x%llx align 0x%llx flags 0x%x reserved %d reason %s",
		                    static_cast<unsigned long long>(in_addr), static_cast<unsigned long long>(len),
		                    static_cast<unsigned long long>(direct_memory_start),
		                    static_cast<unsigned long long>(alignment), static_cast<unsigned>(flags),
		                    reserved_target ? 1 : 0, shared_reason);
#endif
		return MapDirectNoMemory(__LINE__);
	}

	PhysicalMemory::AllocatedBlock mapped_block {};
	g_physical_memory->Find(direct_memory_start, false, &mapped_block);
	const int memory_type = type == -1 ? mapped_block.memory_type : type;
	if (!g_physical_memory->Map(out_addr, direct_memory_start, len, prot, mode, gpu_mode, name,
	                            memory_type)) {
		LOGF_COLOR(Log::Color::Red, "\t [Fail]\n");
		if (replaced_mappings.empty()) {
			EXIT_IF(!g_guest_address_space->UnmapBacking(out_addr, len));
		} else {
			restore_mappings(replaced_mappings.size(), true);
		}
		return KERNEL_ERROR_EBUSY;
	}

	// An adopted window has no virtual range to replace: publish it with Add (see above).
	const bool published = !replaced_mappings.empty() || (reserved_target && !adopted_target)
	                           ? g_virtual_ranges->ReplaceSpan(
	                                 out_addr, len, replaced_mappings.empty()
	                                                    ? VirtualRangeType::Reserved
	                                                    : VirtualRangeType::Direct,
	                                 direct_memory_start,
	                                 prot, memory_type, VirtualRangeType::Direct, name)
	                           : g_virtual_ranges->Add(out_addr, len, direct_memory_start, prot,
	                                                   memory_type,
	                                                   VirtualRangeType::Direct, name);
	if (!published) {
		GpuAccessMode rollback_gpu_mode = GpuAccessMode::NoAccess;
		EXIT_IF(!g_physical_memory->Unmap(out_addr, len, &rollback_gpu_mode));
		if (replaced_mappings.empty()) {
			EXIT_IF(!g_guest_address_space->UnmapBacking(out_addr, len));
		} else {
			restore_mappings(replaced_mappings.size(), true);
		}
		return KERNEL_ERROR_EBUSY;
	}

	MapGpuRange(out_addr, len);

	// The pool free list must not hand these pages to a later sceKernelMemoryPoolCommit.
	// CanConsumeDirect already accepted them and the memory operation mutex rules out an
	// intervening commit, so this borrow cannot encounter committed pages.
	(void)g_pooled_memory->ConsumeDirect(static_cast<uint64_t>(direct_memory_start), len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(out_addr, len);
	}

	LOGF_COLOR(Log::Color::Green, "\t [Ok]\n");

	return OK;
}

int KYTY_SYSV_ABI KernelMapDirectMemory(void** addr, size_t len, int prot, int flags,
                                        int64_t direct_memory_start, size_t alignment) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	const auto requested = (addr != nullptr ? reinterpret_cast<uint64_t>(*addr) : 0);
	const int  result    = MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, "");
	if (result != OK) {
		Common::DebugFlags::NoteOnce("CapyPS5-Mem", requested ^ 0x4d4150ull,
		                             "MapDirectMemory 0x%llx len=0x%llx flags=0x%x failed: 0x%x",
		                             static_cast<unsigned long long>(requested),
		                             static_cast<unsigned long long>(len), flags, result);
	}
	return result;
}

int KYTY_SYSV_ABI KernelMapDirectMemory2(void** addr, size_t len, int type, int prot, int flags,
                                         int64_t direct_memory_start, size_t alignment) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	const auto requested = (addr != nullptr ? reinterpret_cast<uint64_t>(*addr) : 0);
	const int  result    = MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, "", type);
	if (result != OK) {
		Common::DebugFlags::NoteOnce("CapyPS5-Mem", requested ^ 0x4d4150ull,
		                             "MapDirectMemory 0x%llx len=0x%llx flags=0x%x failed: 0x%x",
		                             static_cast<unsigned long long>(requested),
		                             static_cast<unsigned long long>(len), flags, result);
	}
	return result;
}

int MapAutomaticMemory(uint64_t vaddr, size_t size, int type, int prot, bool require_prt) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	constexpr uint64_t page_size = 0x4000;
	if (!IsAmmMemoryRange(vaddr, size)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (require_prt) {
		// AllocatePaForPrt backs a range MapAsPrt reserved (see MapPrtMemory) with new pages.
		std::vector<VirtualRanges::Range> prt;
		if (!g_virtual_ranges->QuerySpan(vaddr, size, &prt) ||
		    std::any_of(prt.begin(), prt.end(),
		                [](const auto& range) { return range.type != VirtualRangeType::Reserved; })) {
			return KERNEL_ERROR_EACCES;
		}
	}

	PhysicalMemory::PhysicalRanges ranges;
	if (!g_physical_memory->ReserveAutomatic(size, &ranges)) {
		return require_prt ? AMM_ERROR_OUT_OF_PA_PAGES : KERNEL_ERROR_EAGAIN;
	}
	uint64_t mapped = 0;
	for (const auto& [offset, length]: ranges) {
		void*     address = reinterpret_cast<void*>(vaddr + mapped);
		const int result  = MapDirectMemory(&address, length, prot, 0x10,
		                                    static_cast<int64_t>(offset), page_size, "", type);
		if (result != OK) {
			if (mapped != 0) {
				EXIT_IF(UnmapMemory(vaddr, mapped) != OK);
			}
			g_physical_memory->RestoreAutomatic(ranges);
			return result;
		}
		mapped += length;
	}
	return OK;
}

// Moves a mapped range onto PRT addresses; the pages keep their memory type.
int RemapIntoPrtMemory(uint64_t prt_vaddr, uint64_t old_vaddr, size_t size, int prot) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(prt_vaddr, size) || !IsAmmMemoryRange(old_vaddr, size)) {
		return KERNEL_ERROR_EINVAL;
	}
	{
		// The PRT addresses must be reserved (sceAmprAmmCommandBufferMapAsPrt).
		std::vector<VirtualRanges::Range> prt;
		if (!g_virtual_ranges->QuerySpan(prt_vaddr, size, &prt) ||
		    std::any_of(prt.begin(), prt.end(),
		                [](const auto& range) { return range.type != VirtualRangeType::Reserved; })) {
			return KERNEL_ERROR_EACCES;
		}
	}
	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(old_vaddr, size, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type != VirtualRangeType::Direct; })) {
		return AMM_ERROR_REGION_NOT_FULLY_MAPPED;
	}
	// The new mapping references the pages before the old one releases them.
	for (const auto& range: ranges) {
		void* address = reinterpret_cast<void*>(prt_vaddr + (range.start - old_vaddr));
		EXIT_IF(MapDirectMemory(&address, range.size, prot, 0x10,
		                        static_cast<int64_t>(range.offset), 0x4000, "",
		                        range.memory_type) != OK);
	}
	for (const auto& range: ranges) {
		EXIT_IF(UnmapMemoryRange(range, range.start, range.size) != OK);
	}
	return OK;
}

int KYTY_SYSV_ABI KernelWriteRemapIntoPrtCommand(uint32_t* record, uint64_t prt_vaddr,
                                                 uint64_t old_vaddr, uint64_t size, int prot,
                                                 int prot_mask, uint64_t* record_size) {
	PRINT_NAME();
	if (!IsAmmMemoryRange(prt_vaddr, size) || !IsAmmMemoryRange(old_vaddr, size) ||
	    (prot & ~0x3f7) != 0 || prot_mask != 0x3f3) {
		return KERNEL_ERROR_EINVAL;
	}
	if (record != nullptr) {
		record[0] = 0x8327u | static_cast<uint32_t>(prot) << 12;
		record[1] = static_cast<uint32_t>(prt_vaddr >> 14);
		record[2] = static_cast<uint32_t>(old_vaddr >> 14);
		record[3] = static_cast<uint32_t>(size >> 14 << 5 | (old_vaddr >> 46 & 3) << 2 |
		                                  (prt_vaddr >> 46 & 3));
	}
	if (record_size != nullptr) {
		*record_size = 16;
	}
	return OK;
}

int KYTY_SYSV_ABI KernelWriteUnmapToPrtCommand(uint32_t* record, uint64_t vaddr, uint64_t size,
                                               uint64_t* record_size) {
	PRINT_NAME();
	if (!IsAmmMemoryRange(vaddr, size)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (record != nullptr) {
		record[0] = 0x228u;
		record[1] = static_cast<uint32_t>(vaddr >> 14);
		record[2] = static_cast<uint32_t>(size >> 14 << 5 | (vaddr >> 46 & 3));
	}
	if (record_size != nullptr) {
		*record_size = 12;
	}
	return OK;
}

int KYTY_SYSV_ABI KernelMapNamedDirectMemory(void** addr, size_t len, int prot, int flags,
                                             int64_t direct_memory_start, size_t alignment,
                                             const char* name) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t name = %s\n", name != nullptr ? name : "(null)");

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= KERNEL_MAXIMUM_NAME_LENGTH) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	return MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, name);
}

int KYTY_SYSV_ABI KernelIsAddressSanitizerEnabled() {
	PRINT_NAME();

	return 0;
}

int KYTY_SYSV_ABI KernelQueryMemoryProtection(void* addr, void** start, void** end, int* prot) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	EXIT_NOT_IMPLEMENTED(addr == nullptr);

	VirtualRanges::Range range {};
	if (!g_virtual_ranges->Query(reinterpret_cast<uint64_t>(addr), 0, &range)) {
		return KERNEL_ERROR_EACCES;
	}

	if (start != nullptr) {
		*start = reinterpret_cast<void*>(range.start);
	}
	if (end != nullptr) {
		*end = reinterpret_cast<void*>(range.start + range.size);
	}
	if (prot != nullptr) {
		*prot = range.protection;
	}

	return OK;
}

static bool ReplaceFixedRangeWithReserved(uint64_t start, uint64_t size) {

	struct ReplacedChunk {
		VirtualRanges::Range                        range {};
		VirtualMemory::Mode                         mode     = VirtualMemory::Mode::NoAccess;
		GpuAccessMode                               gpu_mode = GpuAccessMode::NoAccess;
		std::vector<FlexibleMemory::AllocatedBlock> flexible_blocks;
		bool                                        host_unmapped    = false;
		bool                                        backend_unmapped = false;
	};

	std::vector<ReplacedChunk> chunks;
	const auto                 end     = start + size;
	auto                       current = start;

	while (current < end) {
		VirtualRanges::Range range {};
		if (!g_virtual_ranges->Query(current, 1, &range)) {
			break;
		}
		if (range.start >= end) {
			break;
		}
		if (current < range.start) {
			current = std::min<uint64_t>(end, range.start);
			continue;
		}

		const auto range_end = range.start + range.size;
		const auto chunk     = std::min<uint64_t>(end, range_end) - current;

		ReplacedChunk replaced {};
		replaced.range       = range;
		replaced.range.start = current;
		replaced.range.size  = chunk;
		if (range.type == VirtualRangeType::Direct) {
			replaced.range.offset += current - range.start;
		}
		DecodeMemoryProtection(replaced.range.protection, &replaced.mode, &replaced.gpu_mode);
		if (range.type == VirtualRangeType::Direct &&
		    !g_guest_address_space->BackingContains(current, chunk)) {
			return false;
		}
		if (range.type == VirtualRangeType::Flexible &&
		    !g_flexible_memory->Snapshot(current, chunk, &replaced.flexible_blocks)) {
			return false;
		}
		if (range.type == VirtualRangeType::Pooled) {
			EXIT("reserve-fixed replacement of pooled memory is unsupported: addr=0x%016" PRIx64
			     " size=0x%016" PRIx64 "\n",
			     replaced.range.start, replaced.range.size);
		}
		chunks.push_back(replaced);

		current += chunk;
	}

	auto restore_chunks = [&chunks]() -> bool {
		bool ok = true;
		for (auto it = chunks.rbegin(); it != chunks.rend(); ++it) {
			const auto& chunk            = *it;
			bool        host_restored    = true;
			bool        backend_restored = true;

			if (chunk.range.type == VirtualRangeType::Direct) {
				if (chunk.host_unmapped) {
					host_restored = g_guest_address_space->MapBacking(
					    chunk.range.start, chunk.range.size, chunk.range.offset, chunk.mode);
				}
				if (chunk.backend_unmapped) {
					backend_restored = g_physical_memory->Map(
					    chunk.range.start, chunk.range.offset, chunk.range.size,
					    chunk.range.protection, chunk.mode, chunk.gpu_mode, chunk.range.name,
					    chunk.range.memory_type);
				}
			} else if (chunk.range.type == VirtualRangeType::Flexible && chunk.backend_unmapped) {
				host_restored = backend_restored =
				    g_flexible_memory->Restore(chunk.flexible_blocks);
			} else if (IsPrivateCommittedRangeType(chunk.range.type) && chunk.host_unmapped) {
				host_restored =
				    g_guest_address_space->Commit(chunk.range.start, chunk.range.size, chunk.mode);
			}
			ok = host_restored && backend_restored && ok;
		}

		for (const auto& chunk: chunks) {
			const bool range_restored = g_virtual_ranges->Add(
			    chunk.range.start, chunk.range.size, chunk.range.offset, chunk.range.protection,
			    chunk.range.memory_type, chunk.range.type, chunk.range.name,
			    chunk.range.disallow_merge);
			ok = range_restored && ok;
		}
		if (ok) {
			for (const auto& chunk: chunks) {
				if (IsCommittedRangeType(chunk.range.type)) {
					MapGpuRange(chunk.range.start, chunk.range.size);
				}
			}
		}
		return ok;
	};

	UnmapGpuRange(start, size);
	g_virtual_ranges->Remove(start, size);

	for (auto& chunk: chunks) {
		GpuAccessMode gpu_mode = GpuAccessMode::NoAccess;
		bool          unmapped = true;

		if (chunk.range.type == VirtualRangeType::Direct) {
			if (!g_guest_address_space->UnmapBacking(chunk.range.start, chunk.range.size)) {
				unmapped = false;
			} else {
				chunk.host_unmapped = true;
			}
			if (unmapped) {
				unmapped = g_physical_memory->Unmap(chunk.range.start, chunk.range.size, &gpu_mode);
				chunk.gpu_mode         = gpu_mode;
				chunk.backend_unmapped = unmapped;
			}
		} else if (chunk.range.type == VirtualRangeType::Flexible) {
			unmapped = g_flexible_memory->Unmap(chunk.range.start, chunk.range.size, &gpu_mode);
			chunk.host_unmapped    = unmapped;
			chunk.backend_unmapped = unmapped;
			chunk.gpu_mode         = gpu_mode;
		} else if (IsPrivateCommittedRangeType(chunk.range.type)) {
			unmapped = g_guest_address_space->ReleaseCommitted(chunk.range.start, chunk.range.size);
			chunk.host_unmapped    = unmapped;
			chunk.backend_unmapped = unmapped;
		} else if (IsReservedRangeType(chunk.range.type)) {
			unmapped = g_guest_address_space->ReleaseFree(chunk.range.start, chunk.range.size);
		} else {
			unmapped = false;
		}
		if (chunk.range.type == VirtualRangeType::Direct) {
			chunk.gpu_mode         = gpu_mode;
			chunk.backend_unmapped = chunk.backend_unmapped && unmapped;
		}

		if (!unmapped) {
			LOGF_COLOR(Log::Color::Red,
			           "\t reserve-fixed replace: backend unmap failed at 0x%016" PRIx64
			           ", size=0x%016" PRIx64 ", type=%s\n",
			           chunk.range.start, chunk.range.size,
			           magic_enum::enum_name(chunk.range.type));
			if (!restore_chunks()) {
				EXIT("reserve-fixed backend-unmap rollback failed\n");
			}
			return false;
		}
	}

	if (!g_guest_address_space->ReserveFixed(start, size)) {
		if (!restore_chunks()) {
			EXIT("reserve-fixed host-reservation rollback failed\n");
		}
		return false;
	}

	bool range_added = false;
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_fail_next_fixed_reserve_range_add) {
		g_test_fail_next_fixed_reserve_range_add = false;
	} else
#endif
	{
		range_added =
		    g_virtual_ranges->Add(start, size, 0, 0, 0, VirtualRangeType::Reserved, "anon");
	}
	if (!range_added) {
		LOGF_COLOR(Log::Color::Red,
		           "\t reserve-fixed replace: range add failed at 0x%016" PRIx64
		           ", size=0x%016" PRIx64 "\n",
		           start, size);
		if (!restore_chunks()) {
			EXIT("reserve-fixed range-registration rollback failed\n");
		}
		auto free_start = start;
		for (const auto& chunk: chunks) {
			if (free_start < chunk.range.start &&
			    !g_guest_address_space->ReleaseFree(free_start, chunk.range.start - free_start)) {
				EXIT("reserve-fixed range-registration gap cleanup failed\n");
			}
			free_start = chunk.range.start + chunk.range.size;
		}
		if (free_start < start + size &&
		    !g_guest_address_space->ReleaseFree(free_start, start + size - free_start)) {
			EXIT("reserve-fixed range-registration tail cleanup failed\n");
		}
		return false;
	}

	for (const auto& chunk: chunks) {
		if (g_free_callback != nullptr && IsCommittedRangeType(chunk.range.type)) {
			g_free_callback(chunk.range.start, chunk.range.size);
		}
	}

	return true;
}

// A clipped reservation still hands its owner the full logical range [base, base + requested_len).
// Unreal Engine 4 uses the bottom (kept by the clipped reservation) and its last GiB, which lies
// beyond a 39-bit host. Reserve where that GiB folds to (address & mask) and enable folding, so
// the JIT and the memory calls redirect it there. `debug.capy.address_fold 0` disables this.
static void ReserveFoldedTail(uint64_t base, uint64_t requested_len) {
	constexpr uint64_t FOLD_MASK = (1ull << 39u) - 1u;
	constexpr uint64_t TAIL_SIZE = 0x40000000ull; // 1 GiB
	static Common::DebugFlags::CachedValue address_fold("debug.capy.address_fold", 1);
	const uint64_t                         host_stack = reinterpret_cast<uintptr_t>(&base);
	if (address_fold.Get() == 0 || host_stack > FOLD_MASK || requested_len < TAIL_SIZE ||
	    g_remap_table.load(std::memory_order_relaxed) != nullptr) {
		return; // the host is not 39-bit: it maps the range itself or not at all
	}
	const uint64_t tail = base + requested_len - TAIL_SIZE;
	if (tail <= FOLD_MASK) {
		return;
	}
	const uint64_t folded = FoldWithMask(tail, FOLD_MASK);
	if (g_virtual_ranges->HasOverlap(folded, TAIL_SIZE)) {
		Common::DebugFlags::NoteOnce("CapyPS5-Mem", folded ^ 0x464f4c44ull,
		                             "address fold: window 0x%llx for 0x%llx is in use",
		                             static_cast<unsigned long long>(folded),
		                             static_cast<unsigned long long>(tail));
		return;
	}
	// Past 512 GiB the tail folds above the host regions the guest owns from startup (768 GiB at
	// 0x1040000000 puts it at 0x5000000000). Take that host window over too: a window the guest
	// address space does not own fails every mapping placed in it (address-range-unavailable).
	if (folded > HOST_USER_MAX && !g_guest_address_space->Owns(folded, TAIL_SIZE) &&
	    !g_guest_address_space->AdoptHostRange(folded, TAIL_SIZE)) {
		Common::DebugFlags::NoteOnce("CapyPS5-Mem", folded ^ 0x464f4c46ull,
		                             "address fold: window 0x%llx for 0x%llx cannot be owned",
		                             static_cast<unsigned long long>(folded),
		                             static_cast<unsigned long long>(tail));
		return;
	}
	if (!g_virtual_ranges->Add(folded, TAIL_SIZE, 0, 0, 0, VirtualRangeType::Reserved, "fold")) {
		Common::DebugFlags::NoteOnce("CapyPS5-Mem", folded ^ 0x464f4c44ull,
		                             "address fold: window 0x%llx for 0x%llx is in use",
		                             static_cast<unsigned long long>(folded),
		                             static_cast<unsigned long long>(tail));
		return;
	}
	UnmapGpuRange(folded, TAIL_SIZE);
	RegisterFoldWindow(tail, TAIL_SIZE);
	if (g_address_fold_mask.exchange(FOLD_MASK) == 0 && g_address_fold_hook != nullptr) {
		g_address_fold_hook(FOLD_MASK);
	}
	Common::DebugFlags::NoteOnce("CapyPS5-Mem", folded ^ 0x464f4c45ull,
	                             "address fold enabled: 0x%llx..0x%llx -> 0x%llx",
	                             static_cast<unsigned long long>(tail),
	                             static_cast<unsigned long long>(tail + TAIL_SIZE),
	                             static_cast<unsigned long long>(folded));
}

int KYTY_SYSV_ABI KernelReserveVirtualRange(void** addr, size_t len, int flags, size_t alignment) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto in_addr = (addr != nullptr ? reinterpret_cast<uint64_t>(*addr) : 0);

	LOGF("\t in_addr   = 0x%016" PRIx64 "\n"
	     "\t len       = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t alignment = 0x%016" PRIx64 "\n",
	     in_addr, len, flags, alignment);

	constexpr size_t PAGE_SIZE              = 0x4000;
	constexpr int    GUEST_MAP_FIXED        = 0x10;
	constexpr int    GUEST_MAP_NO_OVERWRITE = 0x80;

	if (addr == nullptr || len == 0 || (len & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}
	if (alignment != 0 && (alignment & (alignment - 1)) != 0 &&
	    (alignment & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}

	uint64_t out_addr            = 0;
	bool     range_already_added = false;
	if ((flags & GUEST_MAP_FIXED) != 0) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1)) != 0) {
			return KERNEL_ERROR_EINVAL;
		}
		// Unreal Engine 5 on PS5 reserves 256 GiB at a fixed address; like the unfixed case
		// below, a 39-bit host cannot hold it, so reserve the start of the range instead (its
		// allocators fill from the bottom). `debug.capy.clip_reserve 0` disables this.
		static Common::DebugFlags::CachedValue clip_fixed("debug.capy.clip_reserve", 1);
		constexpr size_t FIXED_CLIP_MAX = 0x1000000000ull; // 64 GiB
		constexpr size_t FIXED_CLIP_MIN = 0x400000000ull;  // 16 GiB
		const size_t     requested_len  = len;
		// Above the 39-bit fold mask (UE5 asks for 0x8600000000) the range lives at its folded
		// address, where the JIT and the Map/Unmap wrappers send its accesses anyway; the game
		// keeps its own address. Only the room below the next mapping is reserved there.
		const auto fold_mask = g_address_fold_mask.load(std::memory_order_relaxed);
		// A PS4 guest window above the guest-owned space gets its own emulator block.
		const auto remapped = PrepareRemapRange(in_addr, len);
		const bool folded   = remapped == 0 && clip_fixed.Get() != 0 && fold_mask != 0 && in_addr > fold_mask;
		const auto base     = remapped != 0 ? remapped : folded ? FoldWithMask(in_addr, fold_mask) : in_addr;
		const auto clip_min  = folded ? size_t {0x40000000ull} : FIXED_CLIP_MIN;
		for (;;) {
			const bool overlap = (folded || (flags & GUEST_MAP_NO_OVERWRITE) != 0) &&
			                     g_virtual_ranges->HasGuestOverlap(base, len);
			// Adopt above HOST_USER_MAX too: fixed targets between
			// the guest window and the fold mask (e.g. 0x63ffffc000) were refused
			// with ENOMEM and clipped uselessly, since clipping never brings an
			// unreserved address into a reserved region.
			if (!overlap && (folded || base > HOST_USER_MAX) &&
			    !g_guest_address_space->Owns(base, len) &&
			    g_guest_address_space->AdoptHostRange(base, len)) {
				Common::DebugFlags::NoteOnce("CapyPS5-Mem", base ^ 0x41444f50ull,
				                             "adopted host window 0x%llx size 0x%llx for guest 0x%llx",
				                             static_cast<unsigned long long>(base),
				                             static_cast<unsigned long long>(len),
				                             static_cast<unsigned long long>(in_addr));
			}
			if (!overlap && ReplaceFixedRangeWithReserved(base, len)) {
				out_addr            = in_addr;
				range_already_added = true;
				break;
			}
			if (clip_fixed.Get() == 0 || len <= clip_min) {
				Common::DebugFlags::NoteOnce(
				    "CapyPS5-Mem", in_addr ^ 0x46495845ull,
				    "ReserveVirtualRange fixed 0x%llx size 0x%llx flags 0x%x failed (%s)",
				    static_cast<unsigned long long>(in_addr),
				    static_cast<unsigned long long>(requested_len), static_cast<unsigned>(flags),
				    overlap ? "overlaps an existing range" : "cannot be mapped");
				return KERNEL_ERROR_ENOMEM;
			}
			len = len > FIXED_CLIP_MAX ? FIXED_CLIP_MAX
			                           : std::max<size_t>(clip_min, (len / 2) & ~(PAGE_SIZE - 1));
		}
		if (len < requested_len || folded) {
			Common::DebugFlags::NoteOnce("CapyPS5-Mem", in_addr,
			                             "ReserveVirtualRange fixed 0x%llx clipped from 0x%llx to 0x%llx at 0x%llx",
			                             static_cast<unsigned long long>(in_addr),
			                             static_cast<unsigned long long>(requested_len),
			                             static_cast<unsigned long long>(len),
			                             static_cast<unsigned long long>(base));
			if (!folded) {
				ReserveFoldedTail(in_addr, requested_len);
			} else {
				RegisterFoldWindow(in_addr, requested_len);
			}
		}
	} else {
		alignment = (alignment != 0 ? alignment : PAGE_SIZE);
		out_addr  = FindGuestFreeRange(in_addr, len, alignment);
		// Unreal Engine 4 on PS5 reserves 512 GiB up front and fails to start (deadlocking in a
		// recursive static init) without it. A 39-bit host address space cannot hold that, so
		// hand out a smaller range (64 GiB at most, so later reservations still fit): its
		// allocators fill from the bottom. `debug.capy.clip_reserve 0` disables this.
		static Common::DebugFlags::CachedValue clip_reserve("debug.capy.clip_reserve", 1);
		constexpr size_t CLIP_MAX = 0x1000000000ull; // 64 GiB
		constexpr size_t CLIP_MIN = 0x400000000ull;  // 16 GiB
		const size_t requested_len = len;
		if (out_addr == 0 && clip_reserve.Get() != 0 && len > CLIP_MAX) {
			len      = CLIP_MAX * 2;
		}
		// With address folding the reservation's last GiB lands 1 GiB below its base (see
		// ReserveFoldedTail), so look for room for both.
		constexpr size_t FOLD_GAP = 0x40000000ull;
		while (out_addr == 0 && clip_reserve.Get() != 0 && len > CLIP_MIN) {
			len = std::max<size_t>(CLIP_MIN, (len / 2) & ~(PAGE_SIZE - 1));
			if (const auto with_gap = FindGuestFreeRange(in_addr, len + FOLD_GAP, alignment); with_gap != 0) {
				out_addr = with_gap + FOLD_GAP;
			} else {
				out_addr = FindGuestFreeRange(in_addr, len, alignment);
			}
			if (out_addr != 0) {
				LOGF("\t reservation clipped to 0x%016" PRIx64 "\n", static_cast<uint64_t>(len));
				Common::DebugFlags::NoteOnce("CapyPS5-Mem", out_addr,
				                             "ReserveVirtualRange clipped to 0x%llx bytes at 0x%llx",
				                             static_cast<unsigned long long>(len),
				                             static_cast<unsigned long long>(out_addr));
			}
		}
		if (out_addr != 0) {
			UnmapGpuRange(out_addr, len);
			if (len < requested_len) {
				RecordClippedReservation(out_addr, requested_len);
				ReserveFoldedTail(out_addr, requested_len);
			}
		}
	}

	if (out_addr == 0) {
		return KERNEL_ERROR_ENOMEM;
	}

	if (!range_already_added &&
	    !g_virtual_ranges->Add(out_addr, len, 0, 0, 0, VirtualRangeType::Reserved, "anon")) {
		return KERNEL_ERROR_EBUSY;
	}

	*addr = reinterpret_cast<void*>(out_addr);

	LOGF("\t out_addr  = 0x%016" PRIx64 "\n", out_addr);

	return OK;
}

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
void TestBeforeNextBackingMap(callback_func_t callback) {
	g_test_before_backing_map = callback;
}

void TestSetBackingReadCallback(callback_func_t callback) {
	g_test_backing_read = callback;
}

void TestFailNextPhysicalMemoryUnmap() {
	TestFailPhysicalMemoryUnmapAfter(0);
}

void TestFailPhysicalMemoryUnmapAfter(uint32_t successful_unmaps) {
	g_test_physical_memory_unmaps_before_failure = successful_unmaps;
}

void TestFailGuestBackingStoreUnmapAfter(uint32_t successful_unmaps) {
	g_test_backing_store_unmaps_before_failure = successful_unmaps;
}

void TestFailNextFixedReserveRangeRegistration() {
	g_test_fail_next_fixed_reserve_range_add = true;
}

void TestFailNextVirtualRangeReplacement() {
	g_test_fail_next_range_replace = true;
}

bool TestPlaceholderRangeIsFree(uint64_t vaddr, uint64_t size) {
	return g_guest_address_space->TestContainsFree(vaddr, size);
}

bool TestGuestAddressRangeIsOwned(uint64_t vaddr, uint64_t size) {
	return g_guest_address_space->Owns(vaddr, size);
}

bool TestGuestBackingOutsideAddressSpace() {
	return !g_guest_address_space->OverlapsOwned(g_guest_address_space->GetBackingBase(),
	                                             g_guest_address_space->GetBackingSize());
}

uint64_t TestGuestBackingSize() {
	return g_guest_address_space->GetBackingSize();
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
bool TestWindowsBackingViewModes() {
	constexpr uint64_t size = 0x10000;
	GuestBackingStore backing(size);
	void* placeholder = VirtualAlloc2(GetCurrentProcess(), nullptr, size,
	                                  MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS,
	                                  nullptr, 0);
	if (placeholder == nullptr) {
		return false;
	}
	const auto address = reinterpret_cast<uint64_t>(placeholder);
	bool valid = true;
	for (auto [mode, protection]: std::array {
	         std::pair {VirtualMemory::Mode::NoAccess, DWORD {PAGE_NOACCESS}},
	         std::pair {VirtualMemory::Mode::Read, DWORD {PAGE_READONLY}},
	         std::pair {VirtualMemory::Mode::ReadWrite, DWORD {PAGE_READWRITE}},
	         std::pair {VirtualMemory::Mode::ExecuteReadWrite, DWORD {PAGE_EXECUTE_READWRITE}}}) {
		if (!backing.MapFixed(address, size, 0, mode)) {
			valid = false;
			break;
		}
		MEMORY_BASIC_INFORMATION info {};
		valid = VirtualQuery(placeholder, &info, sizeof(info)) != 0 &&
		        info.Type == MEM_MAPPED && info.Protect == protection && valid;
		EXIT_IF(!backing.Unmap(address, size));
	}
	return VirtualFree(placeholder, 0, MEM_RELEASE) != 0 && valid;
}
#endif

bool TestGuestFreeRangeBounds() {
	return GuestFreeRangeContains(0x10000, 0x20000, 0x18000, 0x4000) &&
	       !GuestFreeRangeContains(0x10000, 0x20000, 0x40000, 0x4000) &&
	       !GuestFreeRangeContains(UINT64_MAX - 0x1000, 0x2000, UINT64_MAX - 0x800, 0x400);
}
#endif

int KYTY_SYSV_ABI KernelVirtualQuery(const void* addr, int flags, VirtualQueryInfo* info,
                                     uint64_t info_size) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr      = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t info_size = 0x%016" PRIx64 "\n",
	     vaddr, flags, info_size);

	if (info == nullptr || info_size != sizeof(VirtualQueryInfo) || (flags != 0 && flags != 1)) {
		return KERNEL_ERROR_EINVAL;
	}

	VirtualRanges::Range candidate {};
	if (!g_virtual_ranges->Query(vaddr, flags, &candidate)) {
		return KERNEL_ERROR_EACCES;
	}

	std::memset(info, 0, sizeof(VirtualQueryInfo));
	info->start        = candidate.start;
	info->end          = candidate.start + candidate.size;
	info->offset       = candidate.offset;
	info->protection   = candidate.protection;
	info->memory_type  = candidate.memory_type;
	info->is_flexible  = (candidate.type == VirtualRangeType::Flexible ? 1 : 0);
	info->is_direct    = (candidate.type == VirtualRangeType::Direct ? 1 : 0);
	info->is_stack     = (candidate.type == VirtualRangeType::Stack ? 1 : 0);
	info->is_pooled    = (IsPooledRangeType(candidate.type) ? 1 : 0);
	info->is_committed = (IsCommittedRangeType(candidate.type) ? 1 : 0);
	info->is_gpu_prt   = IsInPrtAperture(vaddr);
	CopyVirtualRangeName(info->name, candidate.name);

	static std::atomic<uint32_t> log_count {0};
	if (log_count.fetch_add(1) < 64) {
		LOGF("\t start       = 0x%016" PRIx64 "\n"
		     "\t end         = 0x%016" PRIx64 "\n"
		     "\t offset      = 0x%016" PRIx64 "\n"
		     "\t protection  = 0x%08" PRIx32 "\n"
		     "\t memory_type = %d\n"
		     "\t flexible    = %d\n"
		     "\t direct      = %d\n"
		     "\t name        = %s\n",
		     static_cast<uint64_t>(info->start), static_cast<uint64_t>(info->end), info->offset,
		     info->protection, info->memory_type, static_cast<int>(info->is_flexible),
		     static_cast<int>(info->is_direct), info->name);
	}

	return OK;
}

int KYTY_SYSV_ABI KernelIsStack(void* addr, void** start, void** end) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n", vaddr);

	VirtualRanges::Range candidate {};
	if (!g_virtual_ranges->Query(vaddr, 0, &candidate)) {
		return KERNEL_ERROR_EACCES;
	}

	uint64_t stack_start = 0;
	uint64_t stack_end   = 0;
	if (candidate.type == VirtualRangeType::Stack) {
		stack_start = candidate.start;
		stack_end   = candidate.start + candidate.size;
	}

	if (start != nullptr) {
		*start = reinterpret_cast<void*>(stack_start);
	}

	if (end != nullptr) {
		*end = reinterpret_cast<void*>(stack_end);
	}

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t end   = 0x%016" PRIx64 "\n",
	     stack_start, stack_end);

	return OK;
}

int KYTY_SYSV_ABI KernelAvailableFlexibleMemorySize(size_t* size) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	if (size == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	*size = g_flexible_memory->Available();
	if (Graphics::ShaderRecompiler::Decoder::GetGuestIsa() == Graphics::ShaderRecompiler::Decoder::GuestIsa::Gfx7) {
		// A PS4 game budgets for the console's 448 MiB of flexible memory; a larger figure makes
		// its "used = 448 MiB - available" go negative. The extra space stays allocatable.
		constexpr uint64_t Ps4FlexibleSize = 448ull * 1024ull * 1024ull;
		const uint64_t     allocated       = FlexibleMemory::Size() - *size;
		*size                              = allocated < Ps4FlexibleSize ? Ps4FlexibleSize - allocated : 0u;
	}

	LOGF("\t *size = 0x%016" PRIx64 "\n", *size);

	return OK;
}

int KYTY_SYSV_ABI KernelConfiguredFlexibleMemorySize(size_t* size) {
	PRINT_NAME();

	if (size == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	*size = FlexibleMemory::Size();

	LOGF("\t *size = 0x%016" PRIx64 "\n", *size);

	return OK;
}

static int ProgramProtection(VirtualMemory::Mode mode) {
	const auto protection = static_cast<int>(mode);
	if ((protection & ~(PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC)) != 0) {
		EXIT("unsupported program-memory protection: 0x%08x\n", protection);
	}
	return protection;
}

static std::vector<VirtualRanges::Range> RequireGuestRuntimeMemory(uint64_t vaddr, uint64_t size) {
	std::vector<VirtualRanges::Range> ranges;
	if (g_virtual_ranges == nullptr || !g_virtual_ranges->QuerySpan(vaddr, size, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(), [](const auto& range) {
		    return range.type != VirtualRangeType::Code && range.type != VirtualRangeType::Runtime;
	    })) {
		EXIT("guest runtime range is not fully mapped: addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}
	return ranges;
}

static uint64_t AllocateGuestRuntimeMemory(uint64_t search_addr, uint64_t size,
                                           VirtualMemory::Mode mode, const char* name,
                                           VirtualRangeType type, bool fixed) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t GuestPageSize = 0x4000;
	if (size == 0 || size > UINT64_MAX - (GuestPageSize - 1u) || name == nullptr ||
	    (fixed && (search_addr == 0 || (search_addr & (GuestPageSize - 1u)) != 0))) {
		return 0;
	}
	const auto mapped_size = (size + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	const auto vaddr =
	    fixed ? search_addr : FindGuestFreeRange(search_addr, mapped_size, GuestPageSize);
	if (vaddr == 0 || g_virtual_ranges->HasOverlap(vaddr, mapped_size)) {
		return 0;
	}
	UnmapGpuRange(vaddr, mapped_size);
	if (!g_guest_address_space->Commit(vaddr, mapped_size, mode)) {
		return 0;
	}
	if (!g_virtual_ranges->Add(vaddr, mapped_size, 0, ProgramProtection(mode), 0, type, name)) {
		EXIT_IF(!g_guest_address_space->ReleaseCommitted(vaddr, mapped_size));
		return 0;
	}
	MapGpuRange(vaddr, mapped_size);
	return vaddr;
}

uint64_t AllocateProgramMemoryAt(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode,
                                 const char* name) {
	return AllocateGuestRuntimeMemory(vaddr, size, mode, name, VirtualRangeType::Code, true);
}

uint64_t AllocateProgramMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                               const char* name) {
	return AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Code, false);
}

void SetProgramMemoryProtection(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto ranges = RequireGuestRuntimeMemory(vaddr, size);
	if (std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type != VirtualRangeType::Code; })) {
		EXIT("program-memory range is not fully mapped: addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}

	const auto host_mode = VirtualMemory::IsExecute(mode) ? VirtualMemory::Mode::ExecuteReadWrite
	                                                      : VirtualMemory::Mode::ReadWrite;
	EXIT_IF(!g_guest_address_space->Protect(vaddr, size, host_mode));
	g_virtual_ranges->Protect(vaddr, size, ProgramProtection(mode));
}

uint64_t AllocateRuntimeMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                               const char* name, bool fixed) {
	return AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Runtime,
	                                  fixed);
}

uint64_t AllocateGuestStackMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                                  const char* name) {
	const auto vaddr =
	    AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Stack, false);
	if (vaddr != 0 && g_alloc_callback != nullptr) {
		g_alloc_callback(vaddr, size);
	}
	return vaddr;
}

bool ProtectGuestMemory(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode,
                        VirtualMemory::Mode* old_mode) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	constexpr uint64_t                    GuestPageSize = 0x4000;
	if (vaddr == 0 || size == 0 || size > UINT64_MAX - (vaddr & (GuestPageSize - 1u))) {
		return false;
	}
	const auto aligned_addr = vaddr & ~(GuestPageSize - 1u);
	const auto aligned_size =
	    (size + (vaddr - aligned_addr) + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	const auto ranges = RequireGuestRuntimeMemory(aligned_addr, aligned_size);
	if (old_mode != nullptr) {
		*old_mode = static_cast<VirtualMemory::Mode>(
		    ranges.front().protection & (PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC));
	}
	if (!g_guest_address_space->Protect(aligned_addr, aligned_size, mode)) {
		return false;
	}
	NotifyGuestProtection(aligned_addr, aligned_size, mode);
	g_virtual_ranges->Protect(aligned_addr, aligned_size, ProgramProtection(mode));
	return true;
}

static std::atomic<GuestProtectionHook> g_protection_hook {nullptr};
static std::atomic<void*>               g_protection_hook_context {nullptr};

void SetGuestProtectionHook(GuestProtectionHook hook, void* context) {
	g_protection_hook_context.store(context, std::memory_order_release);
	g_protection_hook.store(hook, std::memory_order_release);
}

static void NotifyGuestProtection(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode) {
	if (auto* hook = g_protection_hook.load(std::memory_order_acquire); hook != nullptr) {
		hook(g_protection_hook_context.load(std::memory_order_acquire), vaddr, size, mode);
	}
}

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode) {
	return g_guest_address_space != nullptr &&
	       g_guest_address_space->ProtectTransient(vaddr, size, mode);
}

bool FreeGuestMemory(uint64_t vaddr, uint64_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t GuestPageSize = 0x4000;
	if (vaddr == 0 || size == 0 || size > UINT64_MAX - (GuestPageSize - 1u)) {
		return false;
	}
	const auto mapped_size = (size + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	(void)RequireGuestRuntimeMemory(vaddr, mapped_size);
	UnmapGpuRange(vaddr, mapped_size);
	return FreeGuestMemoryOwner(vaddr, mapped_size);
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
static int ProtectMemoryUnfolded(const void* addr, size_t len, int prot);

static int ProtectMemory(const void* addr, size_t len, int prot) {
	return ProtectMemoryUnfolded(
	    reinterpret_cast<const void*>(FoldGuestAddress(reinterpret_cast<uint64_t>(addr))), len, prot);
}

static int ProtectMemoryUnfolded(const void* addr, size_t len, int prot) {
	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n"
	     "\t len  = 0x%016" PRIx64 "\n"
	     "\t prot = 0x%08" PRIx32 "\n",
	     vaddr, static_cast<uint64_t>(len), static_cast<uint32_t>(prot));

	constexpr uint64_t PAGE_SIZE    = 0x4000;
	auto               aligned_addr = vaddr & ~(PAGE_SIZE - 1);
	const auto         page_offset  = vaddr - aligned_addr;
	if (len > UINT64_MAX - (PAGE_SIZE - 1) - page_offset) {
		return KERNEL_ERROR_EINVAL;
	}
	auto aligned_len = (len + page_offset + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1);

	if (aligned_len == 0) {
		return OK;
	}

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;
	GpuAccessMode       gpu_mode = GpuAccessMode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode, &gpu_mode)) {
		return KERNEL_ERROR_EINVAL;
	}
	// Reserved ranges and holes have nothing to protect (they used to end the emulator).
	std::vector<VirtualRanges::Range> ranges;
	g_virtual_ranges->QueryFragments(aligned_addr, aligned_len, &ranges);
	for (const auto& range: ranges) {
		if (!IsCommittedRangeType(range.type)) {
			continue;
		}
		if (!g_guest_address_space->Protect(range.start, range.size, mode)) {
			EXIT("host memory-protection update failed: addr=0x%016" PRIx64 " size=0x%016" PRIx64
			     " prot=0x%08x\n",
			     range.start, range.size, prot);
		}
		NotifyGuestProtection(range.start, range.size, mode);
		if (range.type == VirtualRangeType::Direct) {
			g_physical_memory->ProtectMapping(range.start, range.size, prot, mode, gpu_mode);
		} else if (range.type == VirtualRangeType::Flexible) {
			g_flexible_memory->Protect(range.start, range.size, prot, mode, gpu_mode);
		}
		g_virtual_ranges->Protect(range.start, range.size, prot);
	}

	return OK;
}

int KYTY_SYSV_ABI KernelMprotect(const void* addr, size_t len, int prot) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return ProtectMemory(addr, len, prot);
}

int KYTY_SYSV_ABI KernelMtypeprotect(const void* addr, size_t len, int type, int prot) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	LOGF("\t type = %d\n", type);
	return ProtectMemory(addr, len, prot);
}

int KYTY_SYSV_ABI KernelBatchMap2(KernelBatchMapEntry* entries, int num_entries,
                                  int* num_entries_out, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t entries         = %p\n"
	     "\t num_entries     = %d\n"
	     "\t num_entries_out = %p\n"
	     "\t flags           = 0x%08" PRIx32 "\n",
	     static_cast<void*>(entries), num_entries, static_cast<void*>(num_entries_out),
	     static_cast<uint32_t>(flags));

	enum MemoryOpTypes {
		MAP_OP_MAP_DIRECT   = 0,
		MAP_OP_UNMAP        = 1,
		MAP_OP_PROTECT      = 2,
		MAP_OP_MAP_FLEXIBLE = 3,
		MAP_OP_TYPE_PROTECT = 4,
	};

	if (entries == nullptr || num_entries < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	// Each GPU unmap is a round trip to the GPU thread, possibly with a GPU finish. Take the
	// ranges of the unmap entries and of fixed direct mappings (which replace what they land on)
	// off the GPU together first; the entries then skip that step. With the remap table a map
	// entry may move later entries' host windows, so gathering stops at the first one.
	// `debug.capy.batch_gpu_unmap 0` unmaps entry by entry.
	static Common::DebugFlags::CachedValue batch_gpu_unmap("debug.capy.batch_gpu_unmap", 1);
	Graphics::RangeSet batch_unmapped;
	if (g_gpu_resources != nullptr && batch_gpu_unmap.Get() != 0 && t_batch_gpu_unmapped == nullptr) {
		constexpr int GUEST_MAP_FIXED = 0x10;
		const bool    remapping       = g_remap_table.load(std::memory_order_relaxed) != nullptr;
		Graphics::RangeSet gather;
		int                gathered = 0;
		for (int i = 0; i < num_entries; i++) {
			const auto& entry = entries[i];
			// The main loop stops at the first invalid entry.
			if (entry.length == 0 || entry.operation < MAP_OP_MAP_DIRECT ||
			    entry.operation > MAP_OP_TYPE_PROTECT) {
				break;
			}
			const bool map_entry =
			    entry.operation == MAP_OP_MAP_DIRECT || entry.operation == MAP_OP_MAP_FLEXIBLE;
			if (remapping && map_entry) {
				break;
			}
			const bool fixed_direct =
			    entry.operation == MAP_OP_MAP_DIRECT && (flags & GUEST_MAP_FIXED) != 0;
			if (entry.operation != MAP_OP_UNMAP && !fixed_direct) {
				continue;
			}
			// As UnmapMemory and UnmapMemoryUnfolded compute the host range.
			constexpr uint64_t page_size = 0x4000;
			const auto         host      = FoldGuestAddress(reinterpret_cast<uint64_t>(entry.start));
			const uint64_t     length    = entry.length;
			if ((host & (page_size - 1)) != 0 || length > UINT64_MAX - host - (page_size - 1)) {
				continue;
			}
			const auto rounded = (length + page_size - 1) & ~(page_size - 1);
			if (IsGpuAddressRange(host, rounded)) {
				gather.Add(host, rounded);
				gathered++;
			}
		}
		if (gathered >= 2) {
			batch_unmapped        = GetGpuResources().UnmapMemoryBatch(gather);
			t_batch_gpu_unmapped = &batch_unmapped;
		}
	}
	// Whatever the batch took off the GPU that no entry unmapped or mapped again (an entry failed
	// or was never reached) is still committed memory: give the GPU back what remains of it.
	const auto finish_batch = [&batch_unmapped] {
		if (t_batch_gpu_unmapped != &batch_unmapped) {
			return;
		}
		t_batch_gpu_unmapped = nullptr;
		batch_unmapped.ForEach([](uint64_t begin, uint64_t end) {
			std::vector<VirtualRanges::Range> fragments;
			(void)g_virtual_ranges->QueryFragments(begin, end - begin, &fragments);
			for (const auto& fragment: fragments) {
				if (IsCommittedRangeType(fragment.type)) {
					MapGpuRange(fragment.start, fragment.size);
				}
			}
		});
		batch_unmapped.Clear();
	};

	int processed = 0;

	for (int i = 0; i < num_entries; i++, processed++) {
		auto* entry = &entries[i];

		LOGF("\t [%d] start = %p, offset = 0x%016" PRIx64 ", length = 0x%016" PRIx64
		     ", prot = 0x%02" PRIx32 ", type = 0x%02" PRIx32 ", op = %d\n",
		     i, entry->start, entry->offset, entry->length,
		     static_cast<uint32_t>(entry->protection), static_cast<uint32_t>(entry->type),
		     entry->operation);

		if (entry->length == 0 || entry->operation < MAP_OP_MAP_DIRECT ||
		    entry->operation > MAP_OP_TYPE_PROTECT) {
			break;
		}

		int result = OK;
		switch (entry->operation) {
			case MAP_OP_MAP_DIRECT:
				result = MapDirectMemory(&entry->start, entry->length, entry->protection, flags,
				                         static_cast<int64_t>(entry->offset), 0, "anon");
				break;
			case MAP_OP_UNMAP:
				result = UnmapMemory(reinterpret_cast<uint64_t>(entry->start), entry->length);
				break;
			case MAP_OP_PROTECT:
			case MAP_OP_TYPE_PROTECT:
				result = ProtectMemory(entry->start, entry->length, entry->protection);
				break;
			case MAP_OP_MAP_FLEXIBLE:
				result = MapFlexibleMemory(&entry->start, entry->length, entry->protection, flags,
				                           "anon");
				break;
			default: result = KERNEL_ERROR_EINVAL; break;
		}

		if (result != OK) {
#if defined(__ANDROID__)
			__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Mem",
			                    "BatchMap entry %d/%d failed: op=%d start=%p offset=0x%llx len=0x%llx prot=0x%x -> 0x%08x",
			                    i, num_entries, entry->operation, entry->start,
			                    static_cast<unsigned long long>(entry->offset), static_cast<unsigned long long>(entry->length),
			                    static_cast<unsigned>(entry->protection), static_cast<unsigned>(result));
#endif
			finish_batch();
			if (num_entries_out != nullptr) {
				*num_entries_out = processed;
			}
			return result;
		}
	}
	finish_batch();

	if (num_entries_out != nullptr) {
		*num_entries_out = processed;
	}

	return (processed == num_entries ? OK : KERNEL_ERROR_EINVAL);
}

int KYTY_SYSV_ABI KernelBatchMap(KernelBatchMapEntry* entries, int num_entries,
                                 int* num_entries_out) {
	constexpr int GUEST_MAP_FIXED = 0x10;
	return KernelBatchMap2(entries, num_entries, num_entries_out, GUEST_MAP_FIXED);
}

static bool IsAligned(uint64_t value, uint64_t alignment) {
	return alignment == 0 || (value & (alignment - 1u)) == 0;
}

static void MemoryPoolSubtractCommitted(uint64_t len) {
	auto current = g_memory_pool_committed.load(std::memory_order_relaxed);
	while (current != 0) {
		const auto next = (current > len ? current - len : 0);
		if (g_memory_pool_committed.compare_exchange_weak(current, next,
		                                                  std::memory_order_relaxed)) {
			return;
		}
	}
}

int KYTY_SYSV_ABI KernelMemoryPoolExpand(int64_t search_start, int64_t search_end, size_t len,
                                         size_t alignment, int64_t* phys_addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t POOL_PAGE_SIZE = 0x10000;
	if (search_start < 0 || search_end <= search_start || len == 0 ||
	    (len & (POOL_PAGE_SIZE - 1u)) != 0 || phys_addr_out == nullptr ||
	    (alignment != 0 &&
	     (!std::has_single_bit(alignment) || (alignment & (POOL_PAGE_SIZE - 1u)) != 0))) {
		return KERNEL_ERROR_EINVAL;
	}
	if (static_cast<uint64_t>(search_end - search_start) < len) {
		return KERNEL_ERROR_ENOMEM;
	}

	const auto effective_alignment = (alignment != 0 ? alignment : POOL_PAGE_SIZE);
	uint64_t   phys_addr           = 0;
	if (!g_physical_memory->Alloc(static_cast<uint64_t>(search_start),
	                              static_cast<uint64_t>(search_end), len, effective_alignment,
	                              &phys_addr, 0, PhysicalMemory::AllocationKind::Pooled)) {
		return KERNEL_ERROR_ENOMEM;
	}

	g_pooled_memory->Expand(phys_addr, len);
	*phys_addr_out = static_cast<int64_t>(phys_addr);

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t phys_addr    = 0x%016" PRIx64 "\n",
	     search_start, search_end, static_cast<uint64_t>(len), static_cast<uint64_t>(alignment),
	     phys_addr);
	return OK;
}

int KYTY_SYSV_ABI KernelMemoryPoolReserve(void* addr_in, size_t len, size_t alignment, int flags,
                                          void** addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr_in   = 0x%016" PRIx64 "\n"
	     "\t len       = 0x%016" PRIx64 "\n"
	     "\t alignment = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t addr_out  = %p\n",
	     reinterpret_cast<uint64_t>(addr_in), static_cast<uint64_t>(len),
	     static_cast<uint64_t>(alignment), static_cast<uint32_t>(flags),
	     static_cast<void*>(addr_out));

	constexpr uint64_t POOL_RESERVE_ALIGNMENT = 0x200000;

	if (addr_out == nullptr || len == 0 || !IsAligned(len, POOL_RESERVE_ALIGNMENT)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (alignment != 0 &&
	    (!std::has_single_bit(alignment) || !IsAligned(alignment, POOL_RESERVE_ALIGNMENT))) {
		return KERNEL_ERROR_EINVAL;
	}

	void*      out_addr          = addr_in;
	const auto reserve_alignment = (alignment != 0 ? alignment : POOL_RESERVE_ALIGNMENT);
	const int  ret = KernelReserveVirtualRange(&out_addr, len, flags, reserve_alignment);
	if (ret == OK) {
		// The reservation may merge with a neighboring one, so only its own span changes type.
		EXIT_IF(!g_virtual_ranges->ReplaceSpan(reinterpret_cast<uint64_t>(out_addr), len,
		                                       VirtualRangeType::Reserved, 0, 0, 0,
		                                       VirtualRangeType::PoolReserved, "anon"));
		*addr_out = out_addr;
		LOGF("\t out_addr  = 0x%016" PRIx64 "\n", reinterpret_cast<uint64_t>(out_addr));
	}

	return ret;
}

int KYTY_SYSV_ABI KernelMemoryPoolCommit(void* addr, size_t len, int type, int prot, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n"
	     "\t type  = 0x%08" PRIx32 "\n"
	     "\t prot  = 0x%08" PRIx32 "\n"
	     "\t flags = 0x%08" PRIx32 "\n",
	     reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(len), static_cast<uint32_t>(type),
	     static_cast<uint32_t>(prot), static_cast<uint32_t>(flags));

	constexpr uint64_t POOL_COMMIT_ALIGNMENT = 0x10000;
	constexpr int      PROT_CPU_EXEC         = 0x04;

	const auto vaddr = reinterpret_cast<uint64_t>(addr);
	if (addr == nullptr || len == 0 || !IsAligned(len, POOL_COMMIT_ALIGNMENT) ||
	    !IsAligned(vaddr, POOL_COMMIT_ALIGNMENT) || (prot & PROT_CPU_EXEC) != 0) {
		return KERNEL_ERROR_EINVAL;
	}

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;
	GpuAccessMode       gpu_mode = GpuAccessMode::NoAccess;
	if (!DecodeMemoryProtection(prot, &mode, &gpu_mode)) {
		return KERNEL_ERROR_EINVAL;
	}

	// The span may cover several pool reservations (names split them); none may be committed.
	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(vaddr, len, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return !IsPooledRangeType(range.type); })) {
		return KERNEL_ERROR_EINVAL;
	}
	if (std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type == VirtualRangeType::Pooled; })) {
		return KERNEL_ERROR_EBUSY;
	}

	std::vector<PooledMemory::Mapping> mappings;
	if (!g_pooled_memory->Allocate(vaddr, len, gpu_mode, &mappings)) {
		return KERNEL_ERROR_ENOMEM;
	}

	std::vector<PooledMemory::Mapping> mapped;
	auto                               rollback = [&]() {
		if (!UnmapPooledBackingTransactional(mapped, mode)) {
			EXIT("failed to roll back pooled-memory backing maps\n");
		}
		GpuAccessMode rollback_gpu_mode = GpuAccessMode::NoAccess;
		if (!g_pooled_memory->Release(vaddr, len, &rollback_gpu_mode)) {
			EXIT("failed to release pooled-memory rollback allocation\n");
		}
	};

	for (const auto& mapping: mappings) {
		auto       failure_reason = GuestBackingStore::FailureReason::None;
		const bool ok = g_guest_address_space->MapBacking(mapping.vaddr, mapping.size,
		                                                  mapping.phys_addr, mode, &failure_reason);
		if (!ok) {
			LOGF_COLOR(Log::Color::Red, "\t pool backing map failed: %s\n",
			           GuestBackingStore::GetFailureReasonName(failure_reason));
			rollback();
			return KERNEL_ERROR_ENOMEM;
		}
		mapped.push_back(mapping);
	}

	// Validated above: each fragment is an uncommitted pool reservation.
	for (const auto& range: ranges) {
		EXIT_IF(!g_virtual_ranges->ReplaceSpan(range.start, range.size,
		                                       VirtualRangeType::PoolReserved, 0, prot, type,
		                                       VirtualRangeType::Pooled, range.name));
	}

	MapGpuRange(vaddr, len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(vaddr, len);
	}

	g_memory_pool_committed.fetch_add(len, std::memory_order_relaxed);

	return OK;
}

static int DecommitMemoryPoolRange(uint64_t vaddr, size_t len) {
	VirtualRanges::Range old_range {};
	if (!g_virtual_ranges->Query(vaddr, 0, &old_range)) {
		return KERNEL_ERROR_EACCES;
	}
	const auto chunk_len = std::min<uint64_t>(len, old_range.size - (vaddr - old_range.start));
	if (old_range.type == VirtualRangeType::PoolReserved) {
		return chunk_len < len ? DecommitMemoryPoolRange(vaddr + chunk_len, len - chunk_len) : OK;
	}
	if (old_range.type != VirtualRangeType::Pooled) {
		return KERNEL_ERROR_EACCES;
	}
	if (chunk_len < len) {
		const int ret = DecommitMemoryPoolRange(vaddr, chunk_len);
		return ret == OK ? DecommitMemoryPoolRange(vaddr + chunk_len, len - chunk_len) : ret;
	}

	std::vector<PooledMemory::Mapping> mappings;
	if (!g_pooled_memory->Query(vaddr, len, &mappings)) {
		return KERNEL_ERROR_EACCES;
	}

	VirtualMemory::Mode mode        = VirtualMemory::Mode::NoAccess;
	GpuAccessMode       decoded_gpu = GpuAccessMode::NoAccess;
	if (!DecodeMemoryProtection(old_range.protection, &mode, &decoded_gpu)) {
		return KERNEL_ERROR_EACCES;
	}
	if (!UnmapPooledBackingTransactional(mappings, mode)) {
		EXIT("pooled-memory backing transaction failed after GPU unmap: addr=0x%016" PRIx64
		     " size=0x%016" PRIx64 "\n",
		     vaddr, len);
	}

	GpuAccessMode gpu_mode = GpuAccessMode::NoAccess;
	if (!g_pooled_memory->Release(vaddr, len, &gpu_mode)) {
		EXIT("failed to release decommitted pooled-memory range\n");
	}

	g_virtual_ranges->Remove(vaddr, len);
	g_virtual_ranges->Add(vaddr, len, 0, 0, 0, VirtualRangeType::PoolReserved, old_range.name);

	if (g_free_callback != nullptr) {
		g_free_callback(vaddr, len);
	}

	MemoryPoolSubtractCommitted(len);
	return OK;
}

int KYTY_SYSV_ABI KernelMemoryPoolDecommit(void* addr, size_t len, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n"
	     "\t flags = 0x%08" PRIx32 "\n",
	     reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(len),
	     static_cast<uint32_t>(flags));

	constexpr uint64_t POOL_COMMIT_ALIGNMENT = 0x10000;

	if (addr == nullptr || len == 0 || !IsAligned(len, POOL_COMMIT_ALIGNMENT)) {
		return KERNEL_ERROR_EINVAL;
	}

	const auto vaddr = reinterpret_cast<uint64_t>(addr);
	if (!IsAligned(vaddr, POOL_COMMIT_ALIGNMENT) || UINT64_MAX - vaddr < len) {
		return KERNEL_ERROR_EINVAL;
	}
	const auto end  = vaddr + len;
	auto       scan = vaddr;
	while (scan < end) {
		VirtualRanges::Range scan_range {};
		if (!g_virtual_ranges->Query(scan, 0, &scan_range) ||
		    (scan_range.type != VirtualRangeType::Pooled &&
		     scan_range.type != VirtualRangeType::PoolReserved)) {
			return KERNEL_ERROR_EACCES;
		}
		const auto next = std::min(end, scan_range.start + scan_range.size);
		if (next <= scan) {
			return KERNEL_ERROR_EACCES;
		}
		scan = next;
	}

	UnmapGpuRange(vaddr, len);
	return DecommitMemoryPoolRange(vaddr, len);
}

int KYTY_SYSV_ABI KernelMemoryPoolBatch(const KernelMemoryPoolBatchEntry* entries, int num_entries,
                                        int* num_entries_out, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	if (entries == nullptr || num_entries < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	enum MemoryPoolOp {
		POOL_OP_COMMIT       = 1,
		POOL_OP_DECOMMIT     = 2,
		POOL_OP_PROTECT      = 3,
		POOL_OP_TYPE_PROTECT = 4,
		POOL_OP_MOVE         = 5,
	};

	int processed = 0;
	int result    = OK;

	for (int i = 0; i < num_entries; i++, processed++) {
		const auto& entry = entries[i];
		switch (entry.op) {
			case POOL_OP_COMMIT:
				result = KernelMemoryPoolCommit(entry.commit.addr, entry.commit.len,
				                                entry.commit.type, entry.commit.prot, entry.flags);
				break;
			case POOL_OP_DECOMMIT:
				result =
				    KernelMemoryPoolDecommit(entry.decommit.addr, entry.decommit.len, entry.flags);
				break;
			case POOL_OP_PROTECT:
				result = KernelMprotect(entry.protect.addr, entry.protect.len, entry.protect.prot);
				break;
			case POOL_OP_TYPE_PROTECT:
				result = KernelMtypeprotect(entry.type_protect.addr, entry.type_protect.len,
				                            entry.type_protect.type, entry.type_protect.prot);
				break;
			case POOL_OP_MOVE:
			default: result = KERNEL_ERROR_EINVAL; break;
		}

		if (result != OK) {
			break;
		}
	}

	if (num_entries_out != nullptr) {
		*num_entries_out = processed;
	}

	(void)flags;
	return result;
}

int KYTY_SYSV_ABI KernelMemoryPoolGetBlockStats(KernelMemoryPoolBlockStats* output,
                                                size_t                      output_size) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	if (output == nullptr && output_size != 0) {
		return KERNEL_ERROR_EFAULT;
	}

	KernelMemoryPoolBlockStats stats {};
	constexpr uint64_t         BLOCK_SIZE = 0x10000;
	const uint64_t             committed  = g_memory_pool_committed.load(std::memory_order_relaxed);
	const uint64_t available = (g_pooled_memory != nullptr ? g_pooled_memory->Available() : 0);

	stats.available_flushed_blocks = static_cast<int32_t>(available / BLOCK_SIZE);
	stats.available_cached_blocks  = 0;
	stats.allocated_flushed_blocks = static_cast<int32_t>(committed / BLOCK_SIZE);
	stats.allocated_cached_blocks  = 0;

	const auto copy_size = std::min(output_size, sizeof(stats));
	if (copy_size != 0) {
		std::memcpy(output, &stats, copy_size);
	}

	return OK;
}

} // namespace Libs::LibKernel::Memory
