// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/resolveStamp.h"
#include "graphics/host_gpu/renderer/image/bcDecoder.h"
#include "graphics/host_gpu/renderer/image/blitHelper.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/image/tiler.h"

#include <map>
#include <atomic>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class Buffer;
class BufferCache;
class CommandBuffer;
class CommandScheduler;
class RenderExecutor;
class ResolveCache;
struct TextureCacheTestAccess;

class TextureCache {
public:
	enum class BindingType : uint8_t { Texture, Storage, RenderTarget, DepthTarget, VideoOut };

	struct ImageDesc {
		ImageInfo     info;
		ImageViewInfo view_info;
		BindingType   type = BindingType::Texture;
		// PS5: set by FindImage (see ResolveCache).
		ResolveStamp stamp;
	};

	TextureCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	             BufferCache& buffer_cache, ResolveCache& resolve_cache);
	~TextureCache();
	KYTY_CLASS_NO_COPY(TextureCache);

	// Decodes BCn uploads on GPUs without BCn textures; null elsewhere.
	[[nodiscard]] BcDecoder* GetBcDecoder() noexcept { return m_bc_decoder.get(); }

	[[nodiscard]] ImageId       FindImage(ImageDesc& desc, bool exact_format = false);
	void                        UpdateImage(ImageId id);
	[[nodiscard]] ImageId       FindImageFromRange(uint64_t address, uint64_t size,
	                                               bool ensure_valid = true);
	// The render target the GPU drew at `address` with these dimensions, if there is one.
	[[nodiscard]] bool          FindTargetInfoAt(uint64_t address, uint32_t width, uint32_t height,
	                                             ImageInfo* info);
	[[nodiscard]] vk::ImageView FindTexture(ImageId id, const ImageDesc& desc);
	// A multisampled texture sampled as 2D reads its sample 0 (KytyPS5 pull request #2650): the
	// view is of a one-sample copy of sample 0 of the layers `desc` views, made outside any render
	// pass. The copy lives until the texture is deleted; a host image with one sample is returned
	// as it is.
	[[nodiscard]] vk::ImageView FindFirstSampleTexture(ImageId id, const ImageDesc& desc);
	// The first-sample copy of image `id`, or none.
	[[nodiscard]] ImageId       FirstSampleCopy(ImageId id);
	[[nodiscard]] vk::ImageView FindRenderTarget(ImageId id, const ImageDesc& desc);
	[[nodiscard]] vk::ImageView FindDepthTarget(ImageId id, const ImageDesc& desc);
	// Hosts without attachment feedback loops cannot sample a depth/stencil target that the draw
	// writes. Copies `range` (the `aspects` given) of depth image `depth_id` into an image of its
	// own, outside any render pass, for the draw to sample instead: the draw reads the values from
	// before it ran, with the draw's pending load clear (`clear_aspects`, `clear`) applied over
	// `render_area` and `render_layers` of `attachment_view`. The copy lives until the depth image
	// is deleted.
	[[nodiscard]] ImageId CopyDepthForFeedback(ImageId depth_id, const ImageSubresourceRange& range,
	                                           vk::ImageAspectFlags aspects,
	                                           vk::ImageAspectFlags clear_aspects,
	                                           const vk::ClearDepthStencilValue& clear,
	                                           const ImageViewInfo& attachment_view,
	                                           vk::Extent2D render_area, uint32_t render_layers);
	[[nodiscard]] Image&        GetImage(ImageId id) {
		auto& image = m_slot_images[id];
		TouchImage(image);
		return image;
	}
	void MarkGpuWritten(ImageId id);

	[[nodiscard]] bool ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
	                                        uint32_t packed_clear);
	void               InvalidateMemory(uint64_t address, uint64_t size);
	// `exact`: the GPU writes every byte of the range, as fills and copies do. Shader bindings often
	// name more than they write, so only the images that start at the address reload.
	void               InvalidateMemoryFromGPU(uint64_t address, uint64_t size, bool exact = false);
	// Guest memory got the fill that cleared the image over exactly this range: the image is not
	// newer than memory any more.
	void               MarkClearInMemory(uint64_t address, uint64_t size);
	// Downloads read-tracked GPU-written images overlapping the faulting page on demand; returns
	// whether any read-tracked image overlapped the page.
	[[nodiscard]] bool ReadMemory(uint64_t address, uint64_t size);
	// Whether a read-tracked image watches a page of the range / overlaps its bytes.
	[[nodiscard]] bool IsRegionGpuModified(uint64_t address, uint64_t size);
	[[nodiscard]] bool HasGpuDirtyBytes(uint64_t address, uint64_t size);
	// Writes a copy into whole levels of one layer of a GPU-written image straight into it, and
	// returns false for any other copy.
	[[nodiscard]] bool CopyToImage(uint64_t address, uint64_t source, uint64_t size);
	[[nodiscard]] bool IsRegionRegistered(uint64_t address, uint64_t size);

	[[nodiscard]] bool IsMeta(uint64_t address);
	[[nodiscard]] bool HasImagesInRegion(uint64_t address, uint64_t size);
	[[nodiscard]] bool IsMetaCleared(uint64_t address, uint32_t slice);
	[[nodiscard]] bool ClearMeta(uint64_t address, uint32_t slice_mask = UINT32_MAX);
	// Size of the HTile range registered at the address while its depth image still owns it;
	// 0 when no live image does.
	[[nodiscard]] uint64_t MetaRangeSize(uint64_t address);
	// The slices that a write of `size` bytes from the start of a live HTile range covers: all of
	// them for the recorded range, the first ones for a whole number of layers of its depth image,
	// none for any other size.
	[[nodiscard]] uint32_t MetaWrittenSlices(uint64_t address, uint64_t size);
	[[nodiscard]] bool TouchMeta(uint64_t address, uint32_t slice, bool is_clear);
	// Forgets the clear state kept for evicted depth images whose HTile the range overlaps.
	void DropEvictedClears(uint64_t address, uint64_t size);

	// With `keep_contents`, records downloads of what the GPU wrote; returns whether the GPU has
	// to finish before the memory goes away.
	[[nodiscard]] bool UnmapMemory(uint64_t address, uint64_t size, bool keep_contents);
	void ProcessDownloadImages();
	// A GL2 writeback makes GPU-written images visible to the CPU: arms on-demand read watchers
	// (debug.capy.image_readback). Returns whether a download was recorded.
	[[nodiscard]] bool WriteBackImages();
	void RunGarbageCollector();
	// Waits for the GPU when deleted images that recorded work may still read hold more than a
	// quarter of the pressure level, so their memory is released before the next operation.
	void ReleaseRetiredImages();
	// Debug aid (frame trace image dump): writes a GPU-modified image back to guest memory.
	bool DebugDownloadImage(ImageId id) {
		std::scoped_lock lock {m_lock};
		return DownloadImageMemory(id);
	}
	// Debug aid: copies mip 0 / layer 0 of an image linearly (as the host stores it) to `path`
	// once the GPU has run it. File: "CAPYIMG1", width, height, vk format, bytes per texel, data.
	bool DebugSaveImageLinear(ImageId id, const std::string& path);
	// One line per image overlapping [address, address + size), for diagnostics.
	std::string DebugDescribeImagesAt(uint64_t address, uint64_t size);
	// `setprop debug.capy.nan_hunt N` (every new nonzero N arms it): during the next whole game
	// frame, returns N (1: check what compute shaders write, 2: also every draw's color targets);
	// 0 otherwise.
	[[nodiscard]] static int64_t NanHuntMode();
	// Debug aid (nan_hunt): once the GPU has run it, counts the NaN and infinite components of
	// mip 0 / layer 0 of a float image and logs them with `label` (tag CapyPS5-NanHunt).
	void DebugScanImageNan(ImageId id, const std::string& label);

private:
	struct MetaDataInfo {
		enum class Type : uint8_t { CMask, FMask, HTile };

		Type     type;
		uint32_t clear_mask = UINT32_MAX;
		// The depth image that last acquired this HTile range.
		ImageId owner;
	};

	// The HTile clear state of a depth image that was evicted: its next image takes it back
	// instead of starting as cleared.
	struct EvictedClear {
		GuestRange depth;
		GuestRange htile;
		uint32_t   clear_mask = 0;
	};

	struct OverlapResult {
		ImageId image;
		int32_t mip   = -1;
		int32_t layer = -1;
	};

	using ImageIds       = InlinePageOwnerList<ImageId, 16>;
	using ImagePageTable = MultiLevelPageTable<ImageIds, 20, 44, 14>;

	// Callers have validated the nonempty 44-bit range with TryGetPageRange.
	template <typename Func>
	static void ForEachPage(uint64_t address, size_t size, Func&& func) {
		using FuncReturn = typename std::invoke_result<Func, uint64_t>::type;
		static constexpr bool RETURNS_BOOL = std::is_same_v<FuncReturn, bool>;
		const uint64_t page_end = (address + size - 1) >> ImagePageTable::kPageBits;
		for (uint64_t page = address >> ImagePageTable::kPageBits; page <= page_end; ++page) {
			if constexpr (RETURNS_BOOL) {
				if (func(page)) {
					break;
				}
			} else {
				func(page);
			}
		}
	}

	[[nodiscard]] ImageId     InsertImage(const ImageInfo& info, float scale = 1.0f);
	// Inserts an image slot; when its host image cannot be allocated, releases idle images of
	// about `size` bytes and retries, and stops only when nothing can be released.
	[[nodiscard]] ImageId     CreateImageSlot(const ImageInfo& info, float scale, uint64_t size);
	[[nodiscard]] bool        ReleaseIdleImages(GuestRange requested, uint64_t size);
	// Host resolution scale for a new image (debug.capy.res_scale): only large 2D render and
	// depth targets are rendered smaller.
	[[nodiscard]] static float ChooseScale(const ImageDesc& desc);

public:
	// Scale of every downscaled image (debug.capy.res_scale), 1 when scaling is off.
	[[nodiscard]] static float ResolutionScale();
	// Scale of shadow maps (debug.capy.shadow_scale), 1 when they follow ResolutionScale.
	[[nodiscard]] static float ShadowScale();
	// Whether an image was downscaled as a shadow map, with a scale other than ResolutionScale.
	[[nodiscard]] static bool IsShadowScaled(float scale) {
		return scale != 1.0f && scale == ShadowScale() && scale != ResolutionScale();
	}

private:
	[[nodiscard]] ImageId     GetNullImage(const ImageDesc& desc);
	void                      RegisterImage(ImageId id);
	void                      UnregisterImage(ImageId id);
	void                      DeleteImage(ImageId id);
	// Releases the depth feedback copy of a depth image, if it has one.
	void                      ReleaseDepthFeedbackCopy(ImageId depth_id);
	void                      ReleaseFirstSampleCopy(ImageId id);
	void                      FreeImage(ImageId id);
	void                      KeepEvictedClear(ImageId id);
	void                      EraseEvictedClears(const GuestRange& htile);
	void                      TouchImage(Image& image);
	void                      TrackImage(ImageId id);
	void                      UntrackImage(ImageId id);
	void                      UntrackImageHead(ImageId id);
	void                      UntrackImageTail(ImageId id);
	// Marks the image CPU dirty if the guest wrote to its untracked head or tail page.
	void                      MarkDirtyIfEdgesModified(Image& image);
	// On-demand image readback (debug.capy.image_readback): GPU-written images are queued here and
	// read-watched at the next GL2 writeback; a CPU access to their pages downloads them first.
	[[nodiscard]] static bool ImageReadbackEnabled();
	void                      TrackImageRead(ImageId id);
	void                      UntrackImageRead(ImageId id);
	void                      QueueReadTrack(ImageId id, const Image& image);
	void                      ArmPendingReadWatchers();
	[[nodiscard]] bool        MaterializeReadTracked(uint64_t address, uint64_t size,
	                                                 GuestRange skip_covered);
	void                      MarkAsMaybeDirty(ImageId id, Image& image);
	void                      TrackImageDownload(ImageId id, Image& image);
	[[nodiscard]] static bool SameBacking(const ImageInfo& cached, const ImageInfo& requested,
	                                      bool exact_format);
	[[nodiscard]] static BindingType UploadBinding(const Image& image);

	// Caller holds m_lock; it also serializes the per-image query epoch.
	// `full_range`: match the whole registered range of PS4 targets, not only their real size.
	[[nodiscard]] ImageIds      FindImagesInRegion(uint64_t address, uint64_t size,
	                                               bool page_overlap, bool full_range = false) const;
	[[nodiscard]] OverlapResult ResolveOverlap(const ImageInfo& requested, BindingType binding,
	                                           ImageId cached, ImageId merged, bool exact_format);
	[[nodiscard]] ImageId       ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
	                                                ImageId cached);
	[[nodiscard]] ImageId       ExpandImage(const ImageInfo& info, ImageId source);
	// The GPU writes the image: frees the textures of other types over its memory, which would keep
	// what the guest wrote before.
	void                        FreeWrittenAliases(ImageId written_id);
	// Replaces `retired` by `replacement` through guest memory when the replacement does not
	// contain the retired subresources; false when that does not apply (callers copy instead).
	[[nodiscard]] bool          RetireThroughGuestMemory(ImageId replacement, ImageId retired);
	// Downloads a GPU-written image into the buffer cache's copy of its guest range.
	[[nodiscard]] bool          PublishToBuffer(Image& image);
	void                        AdoptGfx7MicroLevels(ImageId id, const ImageIds& candidates);
	void                        RefreshImage(ImageId id);
	void                        MaterializeColorClear(ImageId id, const ImageDesc& desc,
	                                                uint32_t metadata_base_layer);
	void                        InitializeImage(ImageId id);
	[[nodiscard]] bool          CanDownload(const Image& image) const;
	void UploadImage(Image& image, Buffer& source, uint64_t source_offset);
	void UploadGfx7MicroTiled(Image& image);
	void DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
	                   uint64_t destination_size, uint32_t levels);
	void DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset);
	void CommitGpuWrite(ImageId id, Image& image);
	// Caller holds m_lock. Volume layer ranges select depth slices.
	void ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
	                const vk::ImageSubresourceRange& range, const vk::ClearValue& clear);
	void PrepareImageCopy(Image& image);
	void RefreshCopySource(ImageId id);
	[[nodiscard]] bool CopyD16(Image& destination, Image& source);
	void               CopyImage(ImageId destination, ImageId source);
	[[nodiscard]] ImageId AssociateStencil(ImageId depth, GuestRange stencil);
	// `corner`: source is larger than the level; its top-left corner is copied.
	void                      CopyStencilPlane(ImageId destination_id, ImageId plane_id);
	void CopyImageMip(ImageId destination, ImageId source, uint32_t mip, uint32_t layer, bool corner = false);
	// Copies each tail level of one layer from a view of its whole mip-tail block.
	void CopyImageMipTail(ImageId destination, ImageId source, uint32_t layer);
	void ValidateImageDesc(const ImageDesc& desc) const;

	void               InvalidateCpuAliases(uint64_t address, uint64_t size);
	[[nodiscard]] bool DownloadImageMemory(ImageId id);

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	TrackingSpinLock                                  m_lock;
	PageManager&                                      m_page_manager;
	BlitHelper                                        m_blit_helper;
	TileManager                                       m_tiler;
	std::unique_ptr<BcDecoder>                        m_bc_decoder;
	BufferCache&                                      m_buffer_cache;
	ResolveCache&                                     m_resolve_cache;
	Common::SlotVector<Image>                         m_slot_images;
	ImagePageTable                                    m_image_page_table;
	std::unordered_map<vk::Format, ImageId>           m_null_images;
	Common::LeastRecentlyUsedCache<ImageId, uint64_t> m_lru_cache;
	std::unordered_set<ImageId>                       m_download_images;
	std::unordered_set<ImageId>                       m_pending_read_track;
	std::atomic<uint64_t>                             m_read_tracked_count {0};
	// Depth image -> its depth feedback copy (see CopyDepthForFeedback).
	std::unordered_map<ImageId, ImageId>              m_depth_feedback_copies;
	// Multisampled image -> its sample-0 copy (see FindFirstSampleTexture).
	std::unordered_map<ImageId, ImageId>              m_first_sample_copies;
	// Guest addresses whose images needed a view format outside their list: later images there
	// are created without one (see Image::ViewFormatAllowed).
	std::unordered_set<uint64_t>                      m_any_view_format;
	std::map<uint64_t, MetaDataInfo>                  m_surface_metas;
	std::map<uint64_t, EvictedClear>                  m_evicted_clears;
	// Set once a PS4 depth target with an HTile is bound (BufferCache::SynchronizeGfx7Htile).
	std::atomic_bool                                  m_has_gfx7_htile {false};
	uint64_t                                          m_total_used_memory  = 0;
	// Accounted size of deleted images waiting for their deferred release.
	std::atomic<uint64_t>                             m_retired_memory {0};
	uint64_t                                          m_trigger_gc_memory  = 0;
	uint64_t                                          m_pressure_gc_memory = 1536ull * 1024 * 1024;
	uint64_t         m_critical_gc_memory     = 3ull * 1024 * 1024 * 1024;
	uint64_t         m_gc_tick                = 0;
	mutable uint32_t m_image_query_epoch      = 0;
	uint64_t         m_gpu_write_serial       = 0;
	uint64_t         m_gpu_writes             = 0; // Every GPU write, depth included.
	bool             m_readback_linear_images = false;

	friend struct TextureCacheTestAccess;
	friend class BufferCache;
	friend class RenderExecutor;
	friend class ResolveCache;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
