// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/faultManager.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include <array>
#include <map>
#include <unordered_map>
#include <mutex>
#include <span>
#include <utility>
#include <optional>
#include <deque>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class CommandScheduler;
class TextureCache;

using BufferId = Common::SlotId;
inline constexpr BufferId NULL_BUFFER_ID {0};

class BufferCache {
public:
	static constexpr uint32_t CACHING_PAGEBITS  = 14;
	static constexpr uint64_t CACHING_PAGESIZE  = uint64_t {1} << CACHING_PAGEBITS;
	static constexpr uint64_t STREAM_LEAP_SIZE  = CACHING_PAGESIZE * 128;
	static constexpr uint64_t CACHING_NUMPAGES  = (LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemorySize) >> CACHING_PAGEBITS;
	static constexpr uint64_t BDA_PAGETABLE_SIZE =
	    CACHING_NUMPAGES * sizeof(vk::DeviceAddress);

	static constexpr uint64_t PageIndex(uint64_t address) {
		return (address < LOWER_ADDRESS_SIZE
		            ? address
		            : address - LibKernel::Memory::kExtendedMemoryBase + LOWER_ADDRESS_SIZE) >>
		       CACHING_PAGEBITS;
	}
	static constexpr uint64_t GuestAddress(uint64_t offset) {
		return offset < LOWER_ADDRESS_SIZE
		           ? offset
		           : offset - LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemoryBase;
	}

	BufferCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	            TextureCache& texture_cache);
	~BufferCache();
	KYTY_CLASS_NO_COPY(BufferCache);

	void                   InvalidateMemory(uint64_t vaddr, uint64_t size);
	// Ranges the CPU modified since the last call (new buffers count as modified).
	[[nodiscard]] RangeSet TakeCpuModifiedRanges() { return m_memory_tracker.TakeCpuModifiedLog(); }
	// Overwrites whole tracker pages of guest memory with a dword pattern on the CPU, dropping
	// the GPU copy instead of downloading it. False when the range is not page aligned.
	[[nodiscard]] bool     FillMemory(uint64_t vaddr, uint64_t size, uint32_t value);
	void                   ReadMemory(uint64_t vaddr, uint64_t size, bool is_write = false);
	// Ends the draw window, whose draws may share the stream copies of CPU-written ranges.
	void                   EndDrawWindow() noexcept { m_draw_window++; }
	[[nodiscard]] uint64_t DrawWindow() const noexcept { return m_draw_window; }
	[[nodiscard]] Buffer&  GetBuffer(BufferId id) { return m_slot_buffers[id]; }
	[[nodiscard]] BufferId FindBuffer(uint64_t vaddr, uint64_t size);
	[[nodiscard]] uint64_t                     MaxRequestSize() const noexcept;
	[[nodiscard]] uint64_t                     FitWindow(uint64_t vaddr, uint64_t size);
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBuffer(uint64_t vaddr, uint64_t size,
	                                                        bool     is_written,
	                                                        bool     is_texel_buffer = false,
	                                                        BufferId id              = {});
	[[nodiscard]] StreamBuffer&                GetUtilityBuffer(MemoryUsage usage) noexcept {
		switch (usage) {
			case MemoryUsage::Upload: return m_staging_buffer;
			case MemoryUsage::Stream: return m_stream_buffer;
			case MemoryUsage::Download: return m_download_buffer;
			case MemoryUsage::DeviceLocal: return m_device_buffer;
		}
		EXIT("BufferCache: invalid utility-buffer usage\n");
	}
	[[nodiscard]] StreamBuffer& GetDescriptorBuffer() noexcept { return m_descriptor_buffer; }
	[[nodiscard]] const Buffer* GetGdsBuffer() const noexcept { return &m_gds_buffer; }
	[[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept { return &m_bda_pagetable_buffer; }
	[[nodiscard]] Buffer* GetFaultBuffer() noexcept { return m_fault_manager.GetFaultBuffer(); }
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBufferForImage(uint64_t vaddr, uint64_t size);
	void FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds);
	void CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
	                bool src_gds);
	// Cache-index and exact dirty-range queries require GPU-thread serialization.
	[[nodiscard]] bool IsRegionRegistered(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	/** Forgets GPU writes to a range whose contents are gone, so nothing is read back. */
	void               DiscardGpuWrites(uint64_t vaddr, uint64_t size);
	/** Whether an asynchronous download (still to be published) writes into the range. */
	[[nodiscard]] bool HasAsyncDownloadIn(uint64_t vaddr, uint64_t size);
	/** Brings GPU writes to a range into guest memory before host code reads it directly (shader
	 *  code); true when anything was pending. GPU thread. */
	bool               SyncForRead(uint64_t vaddr, uint64_t size);
	void               ProcessFaultBuffer();
	void               SynchronizeBuffersInRange(uint64_t vaddr, uint64_t size);
	// Between these, SynchronizeBuffersInRange gathers its uploads, and the end copies them all
	// behind one barrier pair (BDA synchronization covers many buffers).
	void               BeginUploadBatch();
	void               EndUploadBatch();
	void               RunGarbageCollector();

private:
	friend struct BufferCacheTestAccess;

	bool IsBufferInvalid(BufferId id) const {
		const auto* buffer = m_slot_buffers.try_get(id);
		return buffer == nullptr || buffer->is_deleted;
	}

	using BufferMap = std::map<uint64_t, BufferId>;
	struct OverlapResult {
		BufferMap::iterator first;
		BufferMap::iterator last;
		uint64_t            begin;
		uint64_t            end;
		bool                has_stream_leap;
	};

	using PageTable = MultiLevelPageTable<BufferId, CACHING_PAGEBITS, 44, 20>;
	static_assert(CACHING_PAGESIZE == (uint64_t {1} << PageTable::kPageBits));
	void WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source, uint64_t size);
	void TouchBuffer(const Buffer& buffer);
	[[nodiscard]] BufferMap::iterator FirstOverlap(uint64_t address);
	[[nodiscard]] OverlapResult       ResolveOverlaps(uint64_t vaddr, uint64_t size,
	                                                  bool allow_stream_leap);
	void JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score);
	[[nodiscard]] BufferId CreateBuffer(uint64_t vaddr, uint64_t size);
	void                   Register(BufferId id);
	void Unregister(BufferId id);
	template <bool insert>
	void ChangeRegister(BufferId id);
	void DeleteBuffer(BufferId id);
	[[nodiscard]] bool SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                     bool is_written, bool is_texel_buffer);
	[[nodiscard]] vk::Buffer UploadCopies(Buffer& buffer, std::span<vk::BufferCopy> copies,
	                                      uint64_t total_size);
	// Copies [previous upload's end, end) go to `buffer`.
	struct BufferUpload {
		Buffer* buffer;
		size_t  end;
	};
	// Stages `copies` (srcOffset relative to the staged data, total_size bytes) and records their
	// copies into the uploads' buffers behind one barrier pair. Calls larger than the staging ring
	// go through it in batches of at most its size.
	void RecordUploads(std::span<const BufferUpload> uploads, std::span<vk::BufferCopy> copies,
	                   uint64_t total_size);
	struct UploadBatch {
		std::vector<vk::BufferCopy> copies;
		std::vector<BufferUpload>   uploads;
		uint64_t                    total_size = 0;
	};
	std::optional<UploadBatch> m_upload_batch;
	[[nodiscard]] bool SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size);
	// PS4: rebuilds the depth HTiles a shader reads from [vaddr, vaddr + size) (see
	// gpu_tiler_gfx7_htile.comp). With `buffer` null it only tells whether one would be.
	bool SynchronizeGfx7Htile(Buffer* buffer, uint64_t vaddr, uint64_t size);
	// Synchronous downloads publish before returning; asynchronous callers wait before reuse.
	template <bool async>
	[[nodiscard]] bool DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size);
	// Copies the GPU-written ranges of [vaddr, vaddr + size) to guest memory straight from the
	// buffer's host-visible memory. The commands that wrote them must have finished (see
	// NewestPendingGpuWrite). Returns false (and changes nothing) when that is not possible.
	[[nodiscard]] bool DownloadBufferMemoryDirect(Buffer& buffer, uint64_t vaddr, uint64_t size);
	// The newest unfinished tick whose commands write into [vaddr, vaddr + size), or 0.
	[[nodiscard]] uint64_t NewestPendingGpuWrite(uint64_t vaddr, uint64_t size);

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	FaultManager                                      m_fault_manager;
	Buffer                                            m_gds_buffer;
	Buffer                                            m_bda_pagetable_buffer;
	Common::SlotVector<Buffer>                        m_slot_buffers;
	Common::LeastRecentlyUsedCache<BufferId, uint64_t> m_lru_cache;
	BufferMap                                         m_buffers;
	PageTable                                         m_page_table;
	RangeSet                                          m_gpu_modified_ranges;
	// Ranges written from the GPU by each tick that may not have finished yet, oldest first.
	std::deque<std::pair<uint64_t, RangeSet>>         m_pending_gpu_writes;
	// GPU-written bytes whose download is in flight (a CPU fault elsewhere on their page did not
	// wait for it). Their guest copy is stale until then, so uploads must not send it back.
	RangeSet                                          m_async_download_ranges;
	std::mutex                                        m_async_download_lock;
	MemoryTracker                                     m_memory_tracker;
	StreamBuffer                                      m_staging_buffer;
	StreamBuffer                                      m_stream_buffer;
	StreamBuffer                                      m_descriptor_buffer;
	// Fresh copies served inside the current render pass, reused by later draws of the pass.
	struct PassFreshCopy {
		uint64_t size   = 0;
		uint64_t offset = 0;
	};
	std::unordered_map<uint64_t, PassFreshCopy>       m_pass_fresh;
	uint64_t                                          m_pass_fresh_serial = 0;
	uint64_t                                          m_pass_fresh_wraps = 0;
	// The stream copy of a CPU-written range made in the current draw window, in a slot picked by
	// its address (`debug.capy.draw_window_reuse`).
	struct StreamCopy {
		uint64_t vaddr    = 0;
		uint64_t size     = 0;
		uint64_t window   = 0;
		uint64_t tick     = 0;
		uint64_t offset   = 0;
		uint64_t position = 0;
	};
	static constexpr uint32_t STREAM_COPY_BITS = 10;
	std::array<StreamCopy, 1u << STREAM_COPY_BITS>    m_stream_copies {};
	uint64_t                                          m_draw_window = 0;
	StreamBuffer                                      m_download_buffer;
	StreamBuffer                                      m_device_buffer;
	TextureCache&                                     m_texture_cache;
	uint64_t                                          m_total_used_memory  = 0;
	uint64_t m_trigger_gc_memory  = 1ull * 1024 * 1024 * 1024;
	uint64_t m_critical_gc_memory = 2ull * 1024 * 1024 * 1024;
	uint64_t m_gc_tick            = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
