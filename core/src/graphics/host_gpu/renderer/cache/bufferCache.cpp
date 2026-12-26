// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/host_gpu/renderer/cache/bufferCache.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/debugFlags.h"
#include "common/profiler.h"
#include "common/telemetry.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/OrderedCount.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <chrono>
#include <dlfcn.h>
#include <string>
#include <unwind.h>
#include <pthread.h>
#include <cinttypes>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#if defined(__ANDROID__) || defined(ANDROID)
#include <android/log.h>
#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO, "CapyPS5-Gpu", __VA_ARGS__)
#else
#define ALOGI(...) std::printf(__VA_ARGS__)
#endif

namespace Libs::Graphics {

namespace {

constexpr uint64_t MiB           = 1024 * 1024;
// The guest's GDS. Guest accesses (shaders, CP DMA) stay within it.
constexpr uint64_t GdsBufferSize = 64 * 1024;
static_assert(GdsBufferSize == ShaderRecompiler::OrderedCount::RegionOffset);

// The host GDS buffer: with `debug.capy.ordered_count` on at start-up it also holds the turn
// counters of wave-ordered DS_ORDERED_COUNT (OrderedCount.h) past the guest's part.
uint64_t HostGdsBufferSize() {
	return GdsBufferSize +
	       (ShaderRecompiler::OrderedCount::Mode() != 0 ? ShaderRecompiler::OrderedCount::RegionBytes : 0u);
}

// Ring for per-draw data and fresh copies of CPU-modified buffers. Asterix XXL2 fills 64 MiB
// every frame and waits for the GPU (20 FPS); 128+ MiB reaches 30 FPS but breaks its floor and
// distant buildings (cause unknown, see HANDOFF). `setprop debug.capy.stream_mb N` (read at start).
uint64_t StreamBufferSize() {
	Common::DebugFlags::CachedValue mb("debug.capy.stream_mb", 64);
	return static_cast<uint64_t>(std::clamp<int64_t>(mb.Get(), 16, 1024)) * MiB;
}

} // namespace

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk  = std::min(size, m_staging_buffer.Size());
		// Copy waits for ring reuse and flushes the fresh host data before submission.
		const auto offset = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		m_scheduler.EndRendering();
		const auto command = m_scheduler.Current().Handle();
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		before.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer        = buffer.Handle();
		before.offset        = destination_offset;
		before.size          = chunk;
		vk::DependencyInfo dependency {};
		dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers    = &before;
		command.pipelineBarrier2(dependency);
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		command.copyBuffer(m_staging_buffer.Handle(), buffer.Handle(), 1, &copy);
		auto after          = before;
		after.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		dependency.pBufferMemoryBarriers = &after;
		command.pipelineBarrier2(dependency);
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id);
	// A buffer that BDA shaders can now reach must be synchronized at the next PrepareBda.
	const auto& buffer = m_slot_buffers[id];
	m_memory_tracker.LogCpuModified(buffer.CpuAddress(), buffer.Size());
}

void BufferCache::Unregister(BufferId id) {
	ChangeRegister<false>(id);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id) {
	auto& buffer = m_slot_buffers[id];
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			m_page_table[page] = id;
		} else {
			m_page_table[page] = {};
		}
	}
	const auto size_pages = pages.last_exclusive - pages.first;
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	if constexpr (insert) {
		const auto [it, inserted] = m_buffers.emplace(buffer.CpuAddress(), id);
		(void)it;
		EXIT_IF(!inserted);
		m_total_used_memory += buffer.Size();
		buffer.lru_id = m_lru_cache.Insert(id, m_gc_tick);
		std::vector<vk::DeviceAddress> addresses;
		addresses.reserve(size_pages);
		for (uint64_t i = 0; i < size_pages; ++i) {
			addresses.push_back(buffer.BufferDeviceAddress() + (i << CACHING_PAGEBITS));
		}
		m_bda_pagetable_buffer.CommitSparse(table_offset, size_pages * sizeof(vk::DeviceAddress));
		WriteDataBuffer(m_bda_pagetable_buffer, table_offset,
		                addresses.data(), addresses.size() * sizeof(vk::DeviceAddress));
	} else {
		const auto found = m_buffers.find(buffer.CpuAddress());
		EXIT_IF(found == m_buffers.end() || found->second != id);
		m_buffers.erase(found);
		EXIT_IF(buffer.Size() > m_total_used_memory);
		m_total_used_memory -= buffer.Size();
		m_lru_cache.Free(buffer.lru_id);
		m_bda_pagetable_buffer.Fill(table_offset,
		                            size_pages * sizeof(vk::DeviceAddress), 0);
		buffer.is_deleted = true;
	}
}

void BufferCache::TouchBuffer(const Buffer& buffer) {
	if (!buffer.is_deleted) {
		m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
	}
}

void BufferCache::DeleteBuffer(BufferId id) {
	if (IsBufferInvalid(id)) {
		return;
	}
	Unregister(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferRelease([this, id] { m_slot_buffers.erase(id); });
	} else {
		m_slot_buffers.erase(id);
	}
}

template <bool async>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size     = 0;
	const auto                  buffer_address = buffer.CpuAddress();
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
		                                           "buffer download");
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    copies.emplace_back(start - buffer_address, total_size, end - start);
			    // Keep packed ranges on separate cache lines, as in shadPS4.
			    total_size += Common::AlignUp(end - start, 64);
		    });
		    m_gpu_modified_ranges.Subtract(address, bytes);
	    });
	if (copies.empty()) {
		return false;
	}
	Common::DebugFlags::FrameTrace("    download %zu ranges, %llu bytes", copies.size(),
	                               static_cast<unsigned long long>(total_size));

	// An asynchronous download lands after the CPU has been let back onto these pages: remember
	// what guest memory holds now, so that bytes the CPU changes in between are kept. Overwriting
	// them erased the free-list links a PS4 game's allocator stored in a buffer it had released.
	std::vector<std::vector<uint8_t>> snapshots;
	if constexpr (async) {
		snapshots.resize(copies.size());
		for (size_t i = 0; i < copies.size(); i++) {
			snapshots[i].resize(copies[i].size);
			if (!Libs::LibKernel::Memory::TryReadBacking(buffer_address + copies[i].srcOffset,
			                                             snapshots[i].data(), copies[i].size)) {
				snapshots[i].clear();
			}
		}
	}

	auto [mapped, offset] = m_download_buffer.Map(total_size, 64);
	std::unique_ptr<Buffer> temporary;
	if (mapped == nullptr) {
		temporary = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
		                                     vk::BufferUsageFlagBits::eTransferDst, total_size);
		mapped = temporary->Mapped().data();
	} else {
		m_download_buffer.Commit();
	}
	const auto& download = temporary ? *temporary : m_download_buffer;
	for (auto& copy: copies) {
		copy.dstOffset += offset;
	}

	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	native.copyBuffer(buffer.Handle(), download.Handle(),
	                  static_cast<uint32_t>(copies.size()), copies.data());

	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.Handle();
	after.offset        = offset;
	after.size          = total_size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
	// The guest span the write-back covers, so an unmap elsewhere need not wait for it.
	uint64_t span_begin = UINT64_MAX;
	uint64_t span_end   = 0;
	for (const auto& copy: copies) {
		span_begin = std::min<uint64_t>(span_begin, buffer_address + copy.srcOffset);
		span_end   = std::max<uint64_t>(span_end, buffer_address + copy.srcOffset + copy.size);
	}
	[[maybe_unused]] const GuestRange span {span_begin, span_end - span_begin};
	auto publish = [this, mapped, offset, total_size, buffer_address, copies = std::move(copies),
	                snapshots = std::move(snapshots), owner = std::move(temporary)] {
		(owner ? *owner : m_download_buffer).Invalidate(offset, total_size);
		for (size_t i = 0; i < copies.size(); i++) {
			const auto& copy    = copies[i];
			const auto  address = buffer_address + copy.srcOffset;
			auto*       source  = mapped + (copy.dstOffset - offset);
			if constexpr (async) {
				std::vector<uint8_t> current(copy.size);
				if (snapshots[i].size() == copy.size &&
				    Libs::LibKernel::Memory::TryReadBacking(address, current.data(), copy.size)) {
					for (uint64_t byte = 0; byte < copy.size; byte++) {
						if (current[byte] != snapshots[i][byte]) {
							source[byte] = current[byte];
						}
					}
				}
			}
			Libs::LibKernel::Memory::WriteBacking(address, source, copy.size);
		}
		if constexpr (async) {
			std::scoped_lock lock {m_async_download_lock};
			for (const auto& copy: copies) {
				m_async_download_ranges.Subtract(buffer_address + copy.srcOffset, copy.size);
			}
		}
	};
	if constexpr (async) {
		m_scheduler.DeferPriorityOperation(std::move(publish), span);
	} else {
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		publish();
	}
	return true;
}

bool BufferCache::DownloadBufferMemoryDirect(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	// CommandBuffer::End makes the writes of finished commands visible to the host.
	if (!buffer.IsHostVisible() || NewestPendingGpuWrite(vaddr, size) != 0) {
		return false;
	}
	{
		// An asynchronous download still in flight would land after this one.
		std::scoped_lock lock {m_async_download_lock};
		if (m_async_download_ranges.Intersects(vaddr, size)) {
			return false;
		}
	}
	const auto* view = buffer.HostView();
	if (view == nullptr) {
		return false;
	}
	const auto buffer_address = buffer.CpuAddress();
	uint64_t   copied         = 0;
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
		                                           "direct buffer download");
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    buffer.InvalidateHostView(start - buffer_address, end - start);
			    Libs::LibKernel::Memory::WriteBacking(start, view + (start - buffer_address), end - start);
			    copied += end - start;
		    });
		    m_gpu_modified_ranges.Subtract(address, bytes);
	    });
	Common::DebugFlags::FrameTrace("    direct download %llu bytes", static_cast<unsigned long long>(copied));
	return true;
}

uint64_t BufferCache::NewestPendingGpuWrite(uint64_t vaddr, uint64_t size) {
	while (!m_pending_gpu_writes.empty() && m_scheduler.IsFree(m_pending_gpu_writes.front().first)) {
		m_pending_gpu_writes.pop_front();
	}
	for (auto it = m_pending_gpu_writes.rbegin(); it != m_pending_gpu_writes.rend(); ++it) {
		if (it->second.Intersects(vaddr, size)) {
			return it->first;
		}
	}
	return 0;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, HostGdsBufferSize()),
      m_bda_pagetable_buffer(graphics, scheduler, MemoryUsage::Sparse, 0, AllFlags,
                             BDA_PAGETABLE_SIZE),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 512 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, StreamBufferSize()),
      m_descriptor_buffer(graphics, scheduler, MemoryUsage::Stream, 16 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 128 * MiB),
      m_texture_cache(texture_cache) {
	// Little Nightmares places shader code with GPU copies; read it only once they landed.
	ShaderSetCodeSync([this](uint64_t vaddr, uint64_t size) {
		return GuestGpu::IsGpuThread() && SyncForRead(vaddr, size);
	});
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
#if defined(__ANDROID__)
	__android_log_print(ANDROID_LOG_INFO, "CapyPS5-Gpu", "BufferCache: stream buffer coherent=%d, staging coherent=%d",
	                    m_stream_buffer.IsCoherent() ? 1 : 0, m_staging_buffer.IsCoherent() ? 1 : 0);
#endif
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer.Handle(),
	                     "BDA Page Table Buffer");
	m_scheduler.BeginCommand();
	for (auto* buffer: {&m_bda_pagetable_buffer, m_fault_manager.GetFaultBuffer()}) {
		// A sparse table reads zero where nothing is bound; CommitSparse zeroes what it binds.
		if (!buffer->IsSparse()) {
			buffer->Fill(0, buffer->Size(), 0);
		}
	}
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	SetVulkanObjectNameF(m_graphics.device, GetBuffer(null_id).Handle(), "Kyty.NullBuffer");
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	constexpr int64_t GiB              = 1024ll * 1024 * 1024;
	constexpr int64_t target_threshold = 8 * GiB;
	const auto        budget =
	    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
	const auto threshold = std::min(budget, target_threshold);
	const auto expected  = std::min(budget - 6 * threshold / 10, budget - GiB);
	const auto critical  = std::min(budget - 2 * threshold / 10, budget - GiB / 2);
	m_trigger_gc_memory  = static_cast<uint64_t>(std::max<int64_t>(expected, GiB));
	m_critical_gc_memory = static_cast<uint64_t>(std::max<int64_t>(critical, 2 * GiB));
}

BufferCache::~BufferCache() {
	if (!m_gpu_modified_ranges.Empty()) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
	m_buffers.clear();
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid memory-invalidation range\n");
	}
	m_memory_tracker.InvalidateRegion(vaddr, size,
	                                  [this, vaddr, size] { ReadMemory(vaddr, size, true); });
}

bool BufferCache::FillMemory(uint64_t vaddr, uint64_t size, uint32_t value) {
	if (!GuestGpu::IsGpuThread() || size == 0 || !GuestRange {vaddr, size}.Valid() ||
	    vaddr % sizeof(uint32_t) != 0 || size % sizeof(uint32_t) != 0) {
		return false;
	}
	// The tracker keeps GPU and CPU ownership per 4 KiB page, so taking the fill's pages from the
	// GPU takes all of them. A fill of part of a page (PS4 CMASK comes in 128-byte blocks) runs
	// here only while no other byte of those pages holds GPU-written data: the rest of each page
	// is then current in guest memory and reaches the GPU with the fill on the next upload.
	// Refusing these kept every PS4 CMASK fill on the GPU, and the fast-clear check after it
	// waited for the GPU to read the keys back.
	// `setprop debug.capy.cpu_fill_partial 0` keeps partial-page fills on the GPU.
	const uint64_t page_low  = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const uint64_t page_high = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	if (page_low != vaddr || page_high != vaddr + size) {
		static Common::DebugFlags::CachedValue cpu_fill_partial("debug.capy.cpu_fill_partial", 1);
		if (cpu_fill_partial.Get() == 0) {
			return false;
		}
		if ((vaddr != page_low && m_gpu_modified_ranges.Intersects(page_low, vaddr - page_low)) ||
		    (vaddr + size != page_high && m_gpu_modified_ranges.Intersects(vaddr + size, page_high - vaddr - size))) {
			Common::DebugFlags::NoteOnce("CapyPS5-Fill", (vaddr >> 12u) ^ 0x7061727469616cull,
			                             "fill of 0x%llx size=%llu shares a page with GPU-written bytes: GPU fill",
			                             static_cast<unsigned long long>(vaddr),
			                             static_cast<unsigned long long>(size));
			return false;
		}
	}
	std::vector<uint32_t> words(size / sizeof(uint32_t), value);
	// Partially resident (sparse) ranges keep only the bytes over mapped pages. Flexible memory
	// has no backing alias: the caller then runs the fill on the GPU.
	if (!LibKernel::Memory::TryWriteBacking(vaddr, words.data(), size) &&
	    !LibKernel::Memory::TryWriteSparseBacking(vaddr, words.data(), size)) {
		Common::DebugFlags::NoteOnce("CapyPS5-Fill", vaddr >> 12u,
		                             "fill of 0x%llx size=%llu has no backing alias: GPU fill",
		                             static_cast<unsigned long long>(vaddr),
		                             static_cast<unsigned long long>(size));
		return false;
	}
	// The fill supersedes earlier GPU writes to the range; none may be downloaded over it. On a
	// partial page this also drops the page's GPU ownership, which held no other GPU bytes.
	DiscardGpuWrites(vaddr, size);
	// The next GPU use uploads the new contents (whole pages).
	m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
	return true;
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write) {
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
#if defined(__ANDROID__)
	// `setprop debug.capy.fault_log 1`: log every CPU access that forces a GPU readback (tag
	// CapyPS5-Readback) with the accessing thread and how long it waited.
	static Common::DebugFlags::CachedValue fault_log("debug.capy.fault_log", 0);
	// `fault_log 2` also logs the GPU thread, with the host frames that touched the memory.
	const bool log_fault = fault_log.Get() == 2 || (fault_log.Get() != 0 && !GuestGpu::IsGpuThread());
	const auto fault_start = log_fault ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {};
#endif
	// Filled by a waiting download for the fault log: ticks of the writer, the GPU and the recorder.
	uint64_t fault_write_tick = 0, fault_known_tick = 0, fault_current_tick = 0;
	bool     fault_host_visible = false;
	bool     fault_direct       = false;
	m_scheduler.Context().GetGpu().SendCommandSync([&, this, vaddr, size, is_write] {
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			return;
		}
		if (!m_scheduler.Active()) {
			// Nothing can be downloaded without a recording scheduler (startup/shutdown); drop the
			// protection so the faulting access can proceed.
			m_memory_tracker.UnmarkRegionAsGpuModified(vaddr, size);
			return;
		}
		// Always download every GPU-written range on the faulting pages before clearing GPU
		// ownership. This code used to skip the download when the faulting byte itself was
		// clean and then clear the whole page, discarding compute results that shared it, so
		// sprite batches rendered from stale CPU data. Clearing after an empty download (unlike
		// upstream) avoids an endless fault loop on pages with no dirty bytes left.
		auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
		// UE4 keeps small GPU-written buffers on pages full of CPU data; waiting for the GPU on
		// every access to those pages serialized the CPU and the GPU. An access at least
		// ReadGuard bytes away from every GPU-written byte proceeds at once, and those bytes reach
		// guest memory when the GPU finishes. `setprop debug.capy.async_readback 0` disables it.
		// Writes always wait: the page stays writable afterwards, and the late download overwrote
		// whatever the CPU had written there since (Little Nightmares copies shader code into such
		// pages, which then decoded as code for 0x100 bytes and vertex data after).
		static Common::DebugFlags::CachedValue async_readback("debug.capy.async_readback", 1);
		constexpr uint64_t ReadGuard = 64;
		const uint64_t     guard_low = vaddr >= ReadGuard ? vaddr - ReadGuard : 0;
		if (async_readback.Get() != 0 && !is_write &&
		    !m_gpu_modified_ranges.Intersects(guard_low, size + 2 * ReadGuard)) {
			const auto page_low  = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
			const auto page_high = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
			{
				std::scoped_lock lock {m_async_download_lock};
				m_gpu_modified_ranges.ForEachInRange(page_low, page_high - page_low,
				                                     [&](uint64_t start, uint64_t end) {
					                                     m_async_download_ranges.Add(start, end - start);
				                                     });
			}
			(void)DownloadBufferMemory<true>(buffer, vaddr, size);
			m_memory_tracker.UnmarkRegionAsGpuModified(vaddr, size);
			if (is_write) {
				m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
			}
			return;
		}
		// The writers of the buffer have finished: read their bytes from its memory instead of
		// queueing a copy behind everything recorded since. `setprop debug.capy.direct_readback 0`
		// always waits for a queued copy.
		static Common::DebugFlags::CachedValue direct_readback("debug.capy.direct_readback", 1);
		if (direct_readback.Get() != 0) {
			const uint64_t direct_low  = std::max(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE), buffer.CpuAddress());
			const uint64_t direct_high = std::min(Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE),
			                                      buffer.CpuAddress() + buffer.Size());
			// Wait only for the newest tick that writes the faulting pages, not for the work
			// recorded after it (a tick still recording is submitted first).
			const uint64_t writer = direct_high > direct_low && buffer.IsHostVisible()
			                            ? NewestPendingGpuWrite(direct_low, direct_high - direct_low)
			                            : 0;
			if (writer != 0) {
				m_scheduler.Wait(writer);
			}
			if (direct_high > direct_low && DownloadBufferMemoryDirect(buffer, direct_low, direct_high - direct_low)) {
				m_memory_tracker.UnmarkRegionAsGpuModified(direct_low, direct_high - direct_low);
				// Sequential readers fault page after page: the GPU-written pages that follow,
				// up to read_ahead_kb, come along when their writers have finished too.
				static Common::DebugFlags::CachedValue direct_ahead_kb("debug.capy.read_ahead_kb", 256);
				const uint64_t ahead_end = std::min(direct_high + static_cast<uint64_t>(std::max<int64_t>(
				                                                     direct_ahead_kb.Get(), 0)) * 1024u,
				                                    buffer.CpuAddress() + buffer.Size());
				if (ahead_end > direct_high &&
				    DownloadBufferMemoryDirect(buffer, direct_high, ahead_end - direct_high)) {
					m_memory_tracker.UnmarkRegionAsGpuModified(direct_high, ahead_end - direct_high);
				}
				fault_write_tick = writer;
				if (is_write) {
					m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
				}
				fault_direct = true;
				return;
			}
		}
		fault_write_tick   = buffer.last_gpu_write_tick;
		fault_known_tick   = m_scheduler.KnownGpuTick();
		fault_current_tick = m_scheduler.CurrentTick();
		fault_host_visible = buffer.IsHostVisible();
		Common::DebugFlags::FrameTrace("  cpu fault download 0x%llx size=%llu write=%d buffer=0x%llx+%llu",
		    static_cast<unsigned long long>(vaddr), static_cast<unsigned long long>(size), is_write ? 1 : 0,
		    static_cast<unsigned long long>(buffer.CpuAddress()), static_cast<unsigned long long>(buffer.Size()));
		// Stray's render thread reads GPU-written buffers page after page, and each page fault
		// waited for the GPU on its own. Download the GPU-written pages that follow in the same
		// buffer too, so one wait serves the whole sequential read.
		// `setprop debug.capy.read_ahead_kb N` sets the window (0 downloads the faulting pages only).
		static Common::DebugFlags::CachedValue read_ahead_kb("debug.capy.read_ahead_kb", 256);
		const uint64_t read_ahead   = static_cast<uint64_t>(std::max<int64_t>(read_ahead_kb.Get(), 0)) * 1024u;
		const uint64_t buffer_end   = buffer.CpuAddress() + buffer.Size();
		const uint64_t download_low = std::max(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE), buffer.CpuAddress());
		const uint64_t download_end =
		    std::max(std::min(Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) + read_ahead, buffer_end), vaddr + size);
		const uint64_t download_size = read_ahead != 0 ? download_end - download_low : size;
		const uint64_t download_addr = read_ahead != 0 ? download_low : vaddr;
		(void)DownloadBufferMemory<false>(buffer, download_addr, download_size);
		m_memory_tracker.UnmarkRegionAsGpuModified(download_addr, download_size);
		if (is_write) {
			m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
		}
	});
#if defined(__ANDROID__)
	if (log_fault) {
		char name[32] = {};
		pthread_getname_np(pthread_self(), name, sizeof(name));
		const auto waited = std::chrono::duration_cast<std::chrono::microseconds>(
		                        std::chrono::steady_clock::now() - fault_start)
		                        .count();
		std::string frames;
		if (fault_log.Get() == 2) {
			struct Trace {
				uintptr_t frames[16];
				int       count;
			} trace {{}, 0};
			_Unwind_Backtrace(
			    [](_Unwind_Context* context, void* arg) {
				    auto* t = static_cast<Trace*>(arg);
				    if (t->count >= 16) {
					    return _URC_END_OF_STACK;
				    }
				    t->frames[t->count++] = _Unwind_GetIP(context);
				    return _URC_NO_REASON;
			    },
			    &trace);
			for (int i = 0; i < trace.count; i++) {
				Dl_info info {};
				const auto base = dladdr(reinterpret_cast<void*>(trace.frames[i]), &info) != 0
				                      ? reinterpret_cast<uintptr_t>(info.dli_fbase)
				                      : 0;
				char frame[24];
				std::snprintf(frame, sizeof(frame), " +0x%llx",
				              static_cast<unsigned long long>(trace.frames[i] - base));
				frames += frame;
			}
		}
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Readback",
		                    "%s %s 0x%llx size=%llu waited %lld us%s ticks write=%llu gpu=%llu rec=%llu hv=%d%s", name,
		                    is_write ? "write" : "read", static_cast<unsigned long long>(vaddr),
		                    static_cast<unsigned long long>(size), static_cast<long long>(waited),
		                    frames.c_str(), static_cast<unsigned long long>(fault_write_tick),
		                    static_cast<unsigned long long>(fault_known_tick),
		                    static_cast<unsigned long long>(fault_current_tick), fault_host_visible ? 1 : 0,
		                    fault_direct ? " direct" : "");
	}
#endif
}

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0 || size == 0) {
		return NULL_BUFFER_ID;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		LOGF("BufferCache: invalid buffer discovery request vaddr=0x%016" PRIx64 " size=%" PRIu64 ", returning NULL_BUFFER_ID\n", vaddr, size);
		return NULL_BUFFER_ID;
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			return *owner;
		}
	}
	return CreateBuffer(vaddr, size);
}

uint64_t BufferCache::MaxRequestSize() const noexcept {
	return m_graphics.max_buffer_size - 2 * (CACHING_PAGESIZE + STREAM_LEAP_SIZE);
}

uint64_t BufferCache::FitWindow(uint64_t vaddr, uint64_t size) {
	const auto limit = MaxRequestSize();
	if (size <= limit) {
		return size;
	}
	auto begin       = vaddr;
	auto covered_end = vaddr;
	auto end         = vaddr + limit;
	for (auto it = FirstOverlap(vaddr); it != m_buffers.end() && it->first < end; ++it) {
		const auto& buffer       = m_slot_buffers[it->second];
		const auto  buffer_end   = buffer.CpuAddress() + buffer.Size();
		const auto  merged_begin = std::min(begin, buffer.CpuAddress());
		if (std::max(covered_end, buffer_end) - merged_begin > limit) {
			end = it->first > vaddr ? it->first : std::min(end, buffer_end);
			break;
		}
		begin       = merged_begin;
		covered_end = std::max(covered_end, buffer_end);
	}
	return std::min(end, begin + limit) - vaddr;
}

BufferCache::BufferMap::iterator BufferCache::FirstOverlap(uint64_t address) {
	auto first = m_buffers.lower_bound(address);
	if (first != m_buffers.begin()) {
		const auto  previous = std::prev(first);
		const auto& buffer   = m_slot_buffers[previous->second];
		if (buffer.CpuAddress() + buffer.Size() > address) {
			first = previous;
		}
	}
	return first;
}

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size,
                                                        bool allow_stream_leap) {
	static constexpr int StreamLeapThreshold = 16;

	auto begin           = vaddr;
	auto end             = vaddr + size;
	auto first           = FirstOverlap(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		if (allow_stream_leap && !has_stream_leap &&
		    (stream_score += buffer.StreamScore()) > StreamLeapThreshold) {
			has_stream_leap = true;
			// Reserve space in the incoming stream's direction of growth.
			// The old buffer extending left of the request predicts growth to the right, and vice versa.
			if (expands_left) {
				end +=
				    std::min(STREAM_LEAP_SIZE, (vaddr < LOWER_ADDRESS_SIZE
				                                    ? LOWER_ADDRESS_SIZE
				                                    : LibKernel::Memory::kExtendedMemoryBase +
				                                          LibKernel::Memory::kExtendedMemorySize) -
				                                   end);
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					begin -= std::min(STREAM_LEAP_SIZE, begin - minimum);
				}
				first = FirstOverlap(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
	return {first, last, begin, end, has_stream_leap};
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	auto& new_buffer = m_slot_buffers[new_id];
	auto& overlap    = m_slot_buffers[overlap_id];
	if (accumulate_stream_score) {
		new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
	}
	new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
	                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
	DeleteBuffer(overlap_id);
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size) {
	EXIT_IF(m_scheduler.Current().IsInvalid());
	const auto end = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;
	auto overlap       = ResolveOverlaps(vaddr, size, true);
	if (overlap.end - overlap.begin > m_graphics.max_buffer_size) {
		overlap = ResolveOverlaps(vaddr, size, false);
	}

	const auto id = m_slot_buffers.insert(
	    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, overlap.begin,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, overlap.end - overlap.begin);
	const auto& buffer = m_slot_buffers[id];
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id = (it++)->second;
		JoinOverlap(id, old_id, !overlap.has_stream_leap);
	}
	Register(id);
	return id;
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	vk::Buffer                  source;
	RangeSet                    pending;
	{
		// Copied so the lock is not held while staging memory may wait for the GPU.
		std::scoped_lock lock {m_async_download_lock};
		pending = m_async_download_ranges;
	}
	const auto add_copy = [&](uint64_t address, uint64_t bytes) {
		copies.emplace_back(total_size, buffer.Offset(address), bytes);
		total_size += bytes;
	};
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    // The GPU holds the current value of bytes still being downloaded.
		    uint64_t cursor = address;
		    pending.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    if (start > cursor) {
				    add_copy(cursor, start - cursor);
			    }
			    cursor = std::max(cursor, end);
		    });
		    if (address + bytes > cursor) {
			    add_copy(cursor, address + bytes - cursor);
		    }
	    },
	    [&]() noexcept {
		    if (!m_upload_batch || is_written || is_texel_buffer) {
			    if (const auto ring = m_staging_buffer.Size(); ring != 0 && total_size > ring) {
				    // Larger than the staging ring: staged and copied in ring-sized batches.
				    const BufferUpload upload {&buffer, copies.size()};
				    RecordUploads({&upload, 1}, copies, total_size);
				    return;
			    }
			    source = UploadCopies(buffer, copies, total_size);
			    return;
		    }
		    // Batched: EndUploadBatch reads and copies these with the other buffers' ranges.
		    auto& batch = *m_upload_batch;
		    if (copies.empty()) {
			    return;
		    }
		    for (auto copy: copies) {
			    copy.srcOffset += batch.total_size;
			    batch.copies.push_back(copy);
		    }
		    batch.uploads.push_back({&buffer, batch.copies.size()});
		    batch.total_size += total_size;
	    });
	if (source) {
		auto& command = m_scheduler.Current();
		command.EndRendering();
		const auto native = command.Handle();
		vk::BufferMemoryBarrier before {};
		before.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
		                       vk::AccessFlagBits::eTransferRead |
		                       vk::AccessFlagBits::eTransferWrite;
		before.dstAccessMask       = vk::AccessFlagBits::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer              = buffer.Handle();
		before.offset              = 0;
		before.size                = buffer.Size();
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eTransfer,
		                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &before, 0, nullptr);
		native.copyBuffer(source, buffer.Handle(), static_cast<uint32_t>(copies.size()),
		                  copies.data());
		auto after          = before;
		after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
		after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
		                       vk::PipelineStageFlagBits::eAllCommands,
		                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
	}
	if (is_texel_buffer && !is_written) {
		return SynchronizeBufferFromImage(buffer, vaddr, size);
	}
	return false;
}

vk::Buffer BufferCache::UploadCopies(Buffer& buffer, std::span<vk::BufferCopy> copies,
                                     uint64_t total_size) {
	if (copies.empty()) {
		return nullptr;
	}

	auto [mapped, base_offset] = m_staging_buffer.Map(total_size, 4);
	if (mapped != nullptr) {
		for (auto& copy: copies) {
			const auto address = buffer.CpuAddress() + copy.dstOffset;
			if (!Libs::LibKernel::Memory::ReadGuestMemory(address, mapped + copy.srcOffset, copy.size)) {
				std::memset(mapped + copy.srcOffset, 0, copy.size);
			}
			copy.srcOffset += base_offset;
		}
		m_staging_buffer.Commit();
		return m_staging_buffer.Handle();
	}

	auto temporary = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Upload, 0,
	                                         vk::BufferUsageFlagBits::eTransferSrc, total_size);
	for (const auto& copy: copies) {
		const auto address = buffer.CpuAddress() + copy.dstOffset;
		if (!Libs::LibKernel::Memory::ReadGuestMemory(address, temporary->Mapped().data() + copy.srcOffset, copy.size)) {
			std::memset(temporary->Mapped().data() + copy.srcOffset, 0, copy.size);
		}
	}
	temporary->Flush(0, total_size);
	const auto handle = temporary->Handle();
	m_scheduler.DeferRelease([owner = std::move(temporary)]() mutable { owner.reset(); });
	return handle;
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id) {
#if defined(__ANDROID__)
	// `setprop debug.capy.watch_gpu_write <vaddr>`: log every GPU write binding that covers that
	// address (tag CapyPS5-GpuWrite) with the caller, to find what makes CPU reads stall.
	static Common::DebugFlags::CachedValue watch_gpu_write("debug.capy.watch_gpu_write", 0);
	const auto watch_page = static_cast<uint64_t>(watch_gpu_write.Get()) & ~uint64_t {0xfff};
	if (is_written && watch_page != 0 && vaddr < watch_page + 0x1000 && watch_page < vaddr + size) {
		Dl_info info {};
		const auto* caller = __builtin_return_address(0);
		const auto  base   = dladdr(caller, &info) != 0 ? reinterpret_cast<uintptr_t>(info.dli_fbase) : 0;
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-GpuWrite", "0x%llx size=%llu texel=%d caller=+0x%llx",
		                    static_cast<unsigned long long>(vaddr), static_cast<unsigned long long>(size),
		                    is_texel_buffer ? 1 : 0,
		                    static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(caller) - base));
	}
#endif
	auto& command = m_scheduler.Current();
	if (command.IsInvalid() || !GuestRange {vaddr, size}.Valid()) {
		static std::atomic<uint32_t> invalid_buf_log{0};
		if (invalid_buf_log.fetch_add(1) < 16) {
			LOGF("BufferCache: invalid buffer request (cmd_invalid=%d, vaddr=0x%016" PRIx64 ", size=%" PRIu64 "), returning null buffer\n",
			     command.IsInvalid(), vaddr, size);
		}
		Common::Telemetry::g_null_buffer_fallbacks.fetch_add(1, std::memory_order_relaxed);
		return {&m_slot_buffers[NULL_BUFFER_ID], 0};
	}

	if (is_written) {
		Common::DebugFlags::WatchWrite("shader-written buffer", vaddr, size, 0);
	}
	// CPU write tracking misses some guest writes on Android (cause still under investigation),
	// so a cached copy goes stale and whole sprite batches render empty. Until that is fixed,
	// treat GPU-read buffers up to 4 MiB as CPU-modified on every use so they are re-uploaded.
	// Visually verified in Dead Cells (prisoner body and props present, 60 FPS).
	// `setprop debug.capy.force_sync_max <bytes>` tunes the limit (0 disables).
#if defined(__ANDROID__)
	static Common::DebugFlags::CachedValue force_sync_max("debug.capy.force_sync_max", 0);
#else
	static Common::DebugFlags::CachedValue force_sync_max("debug.capy.force_sync_max", 0);
#endif
	const bool force_sync = Common::DebugFlags::Enabled(Common::DebugFlags::ForceBufferSync) ||
	                        size <= static_cast<uint64_t>(force_sync_max.Get());
	if (!is_written && force_sync && !m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		const uint64_t page_addr = vaddr & ~4095ULL;
		m_memory_tracker.MarkRegionAsCpuModified(page_addr, (vaddr + size - page_addr + 4095ULL) & ~4095ULL);
	}
	// `setprop debug.capy.stream_max <bytes>`: copy CPU-owned read-only buffers up to that size
	// fresh from guest memory on every use, bypassing page write tracking.
	static Common::DebugFlags::CachedValue stream_max("debug.capy.stream_max", 0);
	// `debug.capy.stream_lo/stream_hi`: same, but only for buffers starting in [lo, hi) (bisection).
	static Common::DebugFlags::CachedValue stream_lo("debug.capy.stream_lo", 0);
	static Common::DebugFlags::CachedValue stream_hi("debug.capy.stream_hi", 0);
	const bool in_window = static_cast<int64_t>(vaddr) >= stream_lo.Get() &&
	                       static_cast<int64_t>(vaddr) < stream_hi.Get() && size <= 4u * 1024 * 1024;
	// Syncing a cached buffer needs a transfer, which ends the open render pass. On the Adreno the
	// pass that resumes afterwards loses its depth writes (Dead Cells: wall depth vanished every
	// third frame and light shafts leaked through). Inside a pass, serve CPU-modified read-only
	// data fresh from the stream buffer instead; the cached copy syncs later outside a pass.
	// `debug.capy.in_pass_stream 0` disables this.
	static Common::DebugFlags::CachedValue in_pass_stream("debug.capy.in_pass_stream", 1);
	// `debug.capy.in_pass_stream_max <bytes>`: largest buffer served fresh inside a pass.
	static Common::DebugFlags::CachedValue in_pass_stream_max("debug.capy.in_pass_stream_max", 16 * 1024 * 1024);
	const bool in_pass_fresh = in_pass_stream.Get() != 0 && command.IsRendering() &&
	                           !is_texel_buffer && size <= static_cast<uint64_t>(in_pass_stream_max.Get()) &&
	                           m_memory_tracker.IsRegionCpuModified(vaddr, size);
	// Bytes of an asynchronous readback are no longer marked GPU-modified, but they reach guest
	// memory only when the GPU finishes: a copy from guest memory would read the old contents.
	// `setprop debug.capy.fresh_skip_async 0` ignores pending readbacks as before.
	static Common::DebugFlags::CachedValue fresh_skip_async("debug.capy.fresh_skip_async", 1);
	const bool async_pending = fresh_skip_async.Get() != 0 && [&] {
		std::scoped_lock lock {m_async_download_lock};
		return m_async_download_ranges.Intersects(vaddr, size);
	}();
	// A PS4 depth HTile read by a shader is rebuilt in the cached buffer (never a fresh copy).
	const bool gfx7_htile = !is_written && SynchronizeGfx7Htile(nullptr, vaddr, size);
	const bool fresh_copy = !is_written && !async_pending && !gfx7_htile &&
	                        ((stream_max.Get() > 0 && size <= static_cast<uint64_t>(stream_max.Get())) ||
	                         in_window || in_pass_fresh) &&
	                        !m_memory_tracker.IsRegionGpuModified(vaddr, size);
	// Asterix XXL2 reads the same CPU-modified buffers (up to MiBs) in every draw of a pass; a
	// copy per draw filled the stream ring each frame (CPU waits), and when a copy did not fit
	// the fallback upload ended the pass, which on the Adreno loses depth (distant buildings
	// blinked as the sky drew over them). Reusing the pass's copy made the building vanish for
	// good (data changes between draws of a pass), so it is off by default.
	// `setprop debug.capy.pass_fresh_reuse 1` reuses the copy while the ring has not wrapped.
	static Common::DebugFlags::CachedValue pass_fresh_reuse("debug.capy.pass_fresh_reuse", 0);
	if (in_pass_fresh && fresh_copy && pass_fresh_reuse.Get() != 0) {
		if (m_pass_fresh_serial != CommandBuffer::PassSerial() ||
		    m_pass_fresh_wraps != m_stream_buffer.Wraps()) {
			m_pass_fresh.clear();
			m_pass_fresh_serial = CommandBuffer::PassSerial();
			m_pass_fresh_wraps  = m_stream_buffer.Wraps();
		}
		if (const auto it = m_pass_fresh.find(vaddr); it != m_pass_fresh.end() && it->second.size >= size) {
			return {&m_stream_buffer, it->second.offset};
		}
	}
	if (fresh_copy || (!is_written && !async_pending && !gfx7_htile && size <= CACHING_PAGESIZE &&
	    !Common::DebugFlags::Enabled(Common::DebugFlags::NoStreamBuffer) &&
	    !m_memory_tracker.IsRegionGpuModified(vaddr, size) &&
	    m_memory_tracker.IsRegionCpuModified(vaddr, size))) {
		// `setprop debug.capy.draw_window_reuse 1`: within one draw window (draw and state packets
		// only, see EndDrawWindow) the guest has no signal to rewrite the range, so reuse a copy
		// made in this tick at most an eighth of a lap ago: it is nearly a lap ahead of the ring's
		// writes, like a fresh copy. Off by default (pass-wide reuse broke Asterix XXL2).
		static Common::DebugFlags::CachedValue draw_window_reuse("debug.capy.draw_window_reuse", 0);
		const bool reuse_window = draw_window_reuse.Get() != 0;
		auto& copy = m_stream_copies[(vaddr * 0x9e3779b97f4a7c15ull) >> (64u - STREAM_COPY_BITS)];
		const auto tick = m_scheduler.CurrentTick();
		if (reuse_window && copy.vaddr == vaddr && copy.size == size &&
		    copy.window == m_draw_window && copy.tick == tick &&
		    m_stream_buffer.Position() - copy.position <= m_stream_buffer.Size() / 8) {
			return {&m_stream_buffer, copy.offset};
		}
		const auto alignment = std::max<uint64_t>(
		    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
		auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
		if (mapped != nullptr) {
			// `debug.capy.split_on_fresh 1`: still serve the fresh copy but end the render pass
			// first (tells the pass split apart from the data it serves).
			static Common::DebugFlags::CachedValue split_on_fresh("debug.capy.split_on_fresh", 0);
			if (in_pass_fresh && split_on_fresh.Get() != 0) {
				command.EndRendering();
			}
			// The backing store aliases the same pages: a plain copy from it costs far less than
			// ReadGuestMemory's process_vm_readv, which walks every page in the kernel. Memory
			// outside the backing store still goes through ReadGuestMemory.
			// `setprop debug.capy.fresh_backing 0` always uses ReadGuestMemory.
			static Common::DebugFlags::CachedValue fresh_backing("debug.capy.fresh_backing", 1);
			if (!(fresh_backing.Get() != 0 && Libs::LibKernel::Memory::TryReadBacking(vaddr, mapped, size)) &&
			    !Libs::LibKernel::Memory::ReadGuestMemory(vaddr, mapped, size)) {
				std::memset(mapped, 0, size);
			}
			m_stream_buffer.Commit();
			if (reuse_window) {
				copy = {vaddr, size, m_draw_window, tick, offset, m_stream_buffer.Position()};
			}
			if (in_pass_fresh && fresh_copy) {
				// A ring wrap may overwrite earlier copies of the pass.
				if (m_pass_fresh_wraps != m_stream_buffer.Wraps()) {
					m_pass_fresh.clear();
					m_pass_fresh_wraps = m_stream_buffer.Wraps();
				}
				m_pass_fresh[vaddr] = {size, offset};
			}
			return {&m_stream_buffer, offset};
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);
	// `debug.capy.probe_addr <vaddr>`: log tracker state and content hash of that buffer per use.
	static Common::DebugFlags::CachedValue probe_addr("debug.capy.probe_addr", 0);
	const bool probe = probe_addr.Get() != 0 && static_cast<uint64_t>(probe_addr.Get()) == vaddr;
	uint64_t probe_hash = 0;
	bool     probe_dirty = false;
	if (probe) {
		std::vector<uint64_t> words((size + 7) / 8);
		(void)Libs::LibKernel::Memory::ReadGuestMemory(vaddr, words.data(), size);
		probe_hash = 1469598103934665603ull;
		for (const auto w: words) {
			probe_hash = (probe_hash ^ w) * 1099511628211ull;
		}
		probe_dirty = m_memory_tracker.IsRegionCpuModified(vaddr, size);
	}
	(void)SynchronizeBuffer(buffer, vaddr, size, is_written, is_texel_buffer);
	if (gfx7_htile) {
		(void)SynchronizeGfx7Htile(&buffer, vaddr, size);
	}
	if (probe) {
		static uint64_t last_hash = 0;
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Probe",
		    "buf 0x%llx size=%llu id=%u base=0x%llx bsize=%llu dirty=%d hash=%016llx changed=%d",
		    static_cast<unsigned long long>(vaddr), static_cast<unsigned long long>(size),
		    static_cast<uint32_t>(id.index), static_cast<unsigned long long>(buffer.CpuAddress()),
		    static_cast<unsigned long long>(buffer.Size()), probe_dirty ? 1 : 0,
		    static_cast<unsigned long long>(probe_hash), probe_hash != last_hash ? 1 : 0);
		last_hash = probe_hash;
	}
	if (is_written) {
		m_gpu_modified_ranges.Add(vaddr, size);
		const auto tick            = m_scheduler.CurrentTick();
		buffer.last_gpu_write_tick = tick;
		if (m_pending_gpu_writes.empty() || m_pending_gpu_writes.back().first != tick) {
			while (!m_pending_gpu_writes.empty() && m_scheduler.IsFree(m_pending_gpu_writes.front().first)) {
				m_pending_gpu_writes.pop_front();
			}
			m_pending_gpu_writes.emplace_back(tick, RangeSet {});
		}
		m_pending_gpu_writes.back().second.Add(vaddr, size);
	}
	return {&buffer, buffer.Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		LOGF("BufferCache: invalid image source vaddr=0x%016" PRIx64 " size=%" PRIu64 ", returning null buffer\n", vaddr, size);
		return {&m_slot_buffers[NULL_BUFFER_ID], 0};
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}

	auto [staging, stage_offset] = m_staging_buffer.Map(size, 16);
	if (staging == nullptr || !Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, staging, size)) {
		LOGF("BufferCache: failed to read mapped guest image backing vaddr=0x%016" PRIx64 " size=%" PRIu64 "\n", vaddr, size);
		if (staging != nullptr) {
			std::memset(staging, 0, size);
		} else {
			return {&m_slot_buffers[NULL_BUFFER_ID], 0};
		}
	}
	m_staging_buffer.Commit();
	return {&m_staging_buffer, stage_offset};
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds) {
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		LOGF("BufferCache: fill range must be dword aligned vaddr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n", vaddr, size);
		return;
	}
	if (is_gds) {
		if (vaddr > GdsBufferSize || size > GdsBufferSize - vaddr) {
			LOGF("BufferCache: GDS fill range is out of bounds\n");
			return;
		}
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		LOGF("BufferCache: invalid fill memory address\n");
		return;
	}
	(void)m_texture_cache.ClearMeta(vaddr);
	if (!IsRegionGpuModified(vaddr, size)) {
		// Write through the guest mapping (as upstream does) so write faults invalidate cached
		// buffers and images. The backing store alone misses guest heap memory.
		if (!Libs::LibKernel::Memory::IsHostRangeMapped(vaddr, size)) {
			LOGF("BufferCache: fill of unmapped range vaddr=0x%016" PRIx64 " size=0x%016" PRIx64 " skipped\n", vaddr, size);
			return;
		}
		// Invalidate the whole written range up front instead of relying on the write faults.
		(void)m_scheduler.Context().InvalidateMemory(vaddr, size);
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		return;
	}

	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size, true);
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true);
	dst->Fill(dst_offset, size, value);
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds) {
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > GdsBufferSize || size > GdsBufferSize - dst_vaddr)) ||
	    (src_gds && (src_vaddr > GdsBufferSize || size > GdsBufferSize - src_vaddr))) {
		LOGF("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
		return;
	}
	// A copy into whole levels of a GPU-written image lands on its GPU contents, not stale guest
	// bytes, while no buffer holds the range.
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		return;
	}
	if (src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		// Copy through the guest mappings (as upstream does) so caches see the write.
		if (!Libs::LibKernel::Memory::IsHostRangeMapped(src_vaddr, size) ||
		    !Libs::LibKernel::Memory::IsHostRangeMapped(dst_vaddr, size)) {
			LOGF("BufferCache: copy with unmapped range src=0x%016" PRIx64 " dst=0x%016" PRIx64
			     " size=0x%016" PRIx64 " skipped\n", src_vaddr, dst_vaddr, size);
			return;
		}
		m_texture_cache.DropEvictedClears(dst_vaddr, size);
		std::memmove(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr), size);
		return;
	}

	auto& command = m_scheduler.Current();
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size, true);
	}
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	const auto dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	auto [src, src_offset] = src_memory ? ObtainBuffer(src_vaddr, size, false, true, src_id)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	auto [dst, dst_offset] = dst_memory ? ObtainBuffer(dst_vaddr, size, true, true, dst_id)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	// Cached buffers are ordered and non-overlapping. The last buffer beginning before the query
	// end is therefore the only possible intersection.
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

bool BufferCache::SyncForRead(uint64_t vaddr, uint64_t size) {
	if (!m_scheduler.Active()) {
		return false;
	}
	bool pending = false;
	if (HasGpuDirtyBytes(vaddr, size)) {
		auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
		pending |= DownloadBufferMemory<false>(buffer, vaddr, size);
		m_memory_tracker.UnmarkRegionAsGpuModified(vaddr, size);
	}
	// A fault elsewhere on the page may have queued these bytes for an asynchronous download
	// and made the page readable: wait until they are published.
	if (HasAsyncDownloadIn(vaddr, size)) {
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		pending = true;
	}
	return pending;
}

bool BufferCache::HasAsyncDownloadIn(uint64_t vaddr, uint64_t size) {
	std::scoped_lock lock {m_async_download_lock};
	return m_async_download_ranges.Intersects(vaddr, size);
}

void BufferCache::DiscardGpuWrites(uint64_t vaddr, uint64_t size) {
	m_memory_tracker.UnmarkRegionAsGpuModified(vaddr, size);
	m_gpu_modified_ranges.Subtract(vaddr, size);
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Intersects(vaddr, size);
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

void BufferCache::RunGarbageCollector() {
	const auto tick = m_gc_tick++;
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}

	const bool     aggressive = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t age        = std::min<uint64_t>(aggressive ? 80 : 160, tick);
	const size_t   limit      = aggressive ? 64 : 32;

	std::vector<BufferId> dirty_buffers;
	size_t                retire_count = 0;
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		EXIT_IF(buffer.is_deleted);
		m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges, buffer.CpuAddress(),
		                                           buffer.Size(), "garbage collection");
		const bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty && !aggressive) {
			return false;
		}
		if (dirty) {
			EXIT_NOT_IMPLEMENTED(!DownloadBufferMemory<true>(buffer, buffer.CpuAddress(), buffer.Size()));
			dirty_buffers.push_back(id);
		} else {
			m_memory_tracker.UntrackMemory(buffer.CpuAddress(), buffer.Size());
			DeleteBuffer(id);
		}
		return ++retire_count == limit;
	});
	if (dirty_buffers.empty()) {
		return;
	}

	// Publish all queued downloads before releasing their tracked pages and owners.
	const auto completion_tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(completion_tick);
	m_scheduler.WaitPriorityOperations(completion_tick);
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		m_memory_tracker.UnmarkRegionAsGpuModified(buffer.CpuAddress(), buffer.Size());
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size()) ||
		    m_gpu_modified_ranges.Intersects(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: garbage collection retained GPU ownership\n");
		}
		m_memory_tracker.UntrackMemory(buffer.CpuAddress(), buffer.Size());
		Unregister(id);
		m_slot_buffers.erase(id);
	}
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

void BufferCache::BeginUploadBatch() {
	m_upload_batch.emplace();
}

// Ported from KytyPS5 b510053 ("upload BDA sync ranges behind one barrier pair").
void BufferCache::EndUploadBatch() {
	auto batch = std::move(m_upload_batch);
	m_upload_batch.reset();
	if (!batch || batch->copies.empty()) {
		return;
	}
	RecordUploads(batch->uploads, batch->copies, batch->total_size);
}

void BufferCache::RecordUploads(std::span<const BufferUpload> uploads,
                                std::span<vk::BufferCopy> copies, uint64_t total_size) {
	if (copies.empty()) {
		return;
	}
	// Ported from KytyPS5 PR #2629: a call larger than the staging ring would otherwise need a
	// one-time host buffer of its whole size, which can fail to allocate. Each batch maps, fills
	// and records its copies before the next maps, so a batch that wraps onto bytes of the
	// current tick waits for the copies recorded before it.
	if (const auto ring = m_staging_buffer.Size(); ring != 0 && total_size > ring) {
		std::vector<BufferUpload>   batch_uploads;
		std::vector<vk::BufferCopy> batch_copies;
		uint64_t                    batch_size = 0;
		size_t                      first      = 0;
		for (const auto& upload: uploads) {
			for (const auto& copy: copies.subspan(first, upload.end - first)) {
				for (uint64_t done = 0; done < copy.size;) {
					const auto piece = std::min(copy.size - done, ring - batch_size);
					if (batch_uploads.empty() || batch_uploads.back().buffer != upload.buffer) {
						batch_uploads.push_back({upload.buffer, 0});
					}
					batch_copies.emplace_back(batch_size, copy.dstOffset + done, piece);
					batch_uploads.back().end = batch_copies.size();
					batch_size += piece;
					done += piece;
					if (batch_size == ring) {
						RecordUploads(batch_uploads, batch_copies, batch_size);
						batch_uploads.clear();
						batch_copies.clear();
						batch_size = 0;
					}
				}
			}
			first = upload.end;
		}
		RecordUploads(batch_uploads, batch_copies, batch_size);
		return;
	}
	const auto read_all = [&](uint8_t* mapped, uint64_t base_offset) {
		size_t first = 0;
		for (const auto& upload: uploads) {
			for (size_t i = first; i < upload.end; i++) {
				auto&      copy    = copies[i];
				const auto address = upload.buffer->CpuAddress() + copy.dstOffset;
				if (!Libs::LibKernel::Memory::ReadGuestMemory(address, mapped + copy.srcOffset,
				                                              copy.size)) {
					std::memset(mapped + copy.srcOffset, 0, copy.size);
				}
				copy.srcOffset += base_offset;
			}
			first = upload.end;
		}
	};
	vk::Buffer source;
	if (auto [mapped, base_offset] = m_staging_buffer.Map(total_size, 4); mapped != nullptr) {
		read_all(mapped, base_offset);
		m_staging_buffer.Commit();
		source = m_staging_buffer.Handle();
	} else {
		auto temporary = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Upload, 0,
		                                          vk::BufferUsageFlagBits::eTransferSrc, total_size);
		read_all(temporary->Mapped().data(), 0);
		temporary->Flush(0, total_size);
		source = temporary->Handle();
		m_scheduler.DeferRelease([owner = std::move(temporary)]() mutable { owner.reset(); });
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto        native = command.Handle();
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
	                       vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
	before.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       1, &before, 0, nullptr, 0, nullptr);
	size_t first = 0;
	for (const auto& upload: uploads) {
		native.copyBuffer(source, upload.buffer->Handle(), static_cast<uint32_t>(upload.end - first),
		                  copies.data() + first);
		first = upload.end;
	}
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlagBits::eByRegion,
	                       1, &after, 0, nullptr, 0, nullptr);
}

void BufferCache::SynchronizeBuffersInRange(uint64_t vaddr, uint64_t size) {
	const auto end = vaddr + size;
	auto       it  = m_buffers.upper_bound(vaddr);
	if (it != m_buffers.begin()) {
		--it;
	}
	for (; it != m_buffers.end() && it->first < end; ++it) {
		auto&      buffer = m_slot_buffers[it->second];
		const auto start  = std::max(buffer.CpuAddress(), vaddr);
		const auto finish = std::min(buffer.CpuAddress() + buffer.Size(), end);
		if (start < finish) {
			(void)SynchronizeBuffer(buffer, start, finish - start, false, false);
		}
	}
}

} // namespace Libs::Graphics
