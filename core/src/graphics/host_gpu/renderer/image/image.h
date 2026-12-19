// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_

#include "common/alignment.h"
#include "common/assert.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include <algorithm>
#include <compare>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class CommandScheduler;
class TileManager;
struct ImageTestAccess;

using ImageId = Common::SlotId;

struct CachedImageView {
	ImageViewInfo info;
	vk::ImageView view = nullptr;
};

struct ImageUsage {
	bool texture       = false;
	bool storage       = false;
	bool render_target = false;
	bool depth_target  = false;
	bool video_out     = false;
};

struct ImageBinding {
	vk::ImageLayout  attachment_layout = vk::ImageLayout::eUndefined;
	vk::AccessFlags2 attachment_access;
	bool             is_bound      = false;
	bool             is_target     = false;
	bool             needs_rebind  = false;
	bool             force_general = false;
	bool             shader_write  = false;
};

class Image final {
public:
	// `scale` < 1 renders the image at a lower host resolution (debug.capy.res_scale): the host
	// image is scale * info.extent; uploads, downloads and copies resample between the two.
	Image(GraphicContext& graphics, CommandScheduler& scheduler, const ImageInfo& info,
	      float scale = 1.0f);
	~Image();
	KYTY_CLASS_NO_COPY(Image);

	// Destroys the views and the host image (also when TextureCache releases an idle image).
	void ReleaseBacking();

	[[nodiscard]] vk::ImageView FindView(const ImageViewInfo& view_info);
	using Barriers = std::vector<vk::ImageMemoryBarrier2>;
	[[nodiscard]] Barriers GetBarriers(vk::ImageLayout                      destination_layout,
	                                   vk::AccessFlags2                     destination_access,
	                                   vk::PipelineStageFlags2              destination_stage,
	                                   std::optional<ImageSubresourceRange> range);
	void Transit(vk::ImageLayout destination_layout, vk::AccessFlags2 destination_access,
	             std::optional<ImageSubresourceRange> range, vk::CommandBuffer command_buffer);
	void Upload(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	            uint64_t size);
	void Download(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	              uint64_t size);
	// Copies the host backing as it is (at backing.extent, even when scaled).
	void DownloadBacking(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer,
	                     uint64_t offset, uint64_t size);
	void CopyImage(Image& source);
	void Resolve(Image& source, const ImageSubresourceRange& source_range,
	             const ImageSubresourceRange& destination_range);
	void CopyImageWithBuffer(Image& source, Buffer& buffer, TileManager& tiler);
	void CopyMip(Image& source, uint32_t mip, uint32_t layer);
	// Copies the mip-sized region at source_offset of source's level 0 into mip and layer.
	void CopyMipRegion(Image& source, uint32_t mip, uint32_t layer, vk::Offset3D source_offset);
	// Copies the top-left corner of source's level 0, as large as mip, into mip and layer: a
	// level drawn into a larger render target (resampled when the two are scaled differently).
	void CopyMipCorner(Image& source, uint32_t mip, uint32_t layer);

	void InvalidateCpuWrite(uint64_t vaddr, uint64_t size) {
		if (ImageRangeOverlaps(info.data.address, info.data.size, vaddr, size)) {
			m_cpu_dirty        = true;
			m_maybe_cpu_dirty  = false;
			m_maybe_hash_valid = false;
		} else if (ImagePageRangesOverlap(info.data.address, info.data.size, vaddr, size)) {
			m_maybe_cpu_dirty = true;
		}
	}
	// The guest rewrote image bytes without a write fault (see TextureCache::MarkDirtyIfEdgesModified).
	void MarkCpuDirty() {
		m_cpu_dirty        = true;
		m_maybe_cpu_dirty  = false;
		m_maybe_hash_valid = false;
	}

	[[nodiscard]] bool IsCpuDirty() const { return m_cpu_dirty || m_maybe_cpu_dirty; }
	[[nodiscard]] bool IsDefinitelyCpuDirty() const { return m_cpu_dirty; }
	[[nodiscard]] bool IsMaybeCpuDirty() const { return m_maybe_cpu_dirty; }
	void               MarkMaybeCpuDirty() {
		if (!m_cpu_dirty) {
			m_maybe_cpu_dirty = true;
		}
	}
	[[nodiscard]] bool NeedsMaybeCpuHash() const {
		return m_maybe_cpu_dirty && !m_maybe_hash_valid;
	}
	void SetMaybeCpuHash(uint64_t hash) {
		if (!NeedsMaybeCpuHash()) {
			EXIT("image cannot initialize maybe-dirty hash\n");
		}
		m_maybe_cpu_hash   = hash;
		m_maybe_hash_valid = true;
	}
	[[nodiscard]] bool ResolveMaybeCpuHash(uint64_t hash) {
		if (!m_maybe_cpu_dirty || !m_maybe_hash_valid || m_cpu_dirty) {
			EXIT("image cannot resolve maybe-dirty hash\n");
		}
		m_maybe_cpu_dirty  = false;
		m_maybe_hash_valid = false;
		m_cpu_dirty |= hash != m_maybe_cpu_hash;
		return m_cpu_dirty;
	}

	void RefreshComplete() {
		if (!IsCpuDirty()) {
			EXIT("clean image cannot complete a refresh\n");
		}
		m_cpu_dirty        = false;
		m_maybe_cpu_dirty  = false;
		m_maybe_hash_valid = false;
	}

	[[nodiscard]] bool IsGpuModified() const noexcept { return m_gpu_modified; }
	void               MarkGpuModified(uint64_t write) noexcept {
		m_gpu_modified   = true;
		m_last_gpu_write = std::max(m_last_gpu_write, write);
	}
	[[nodiscard]] uint64_t LastGpuWrite() const noexcept { return m_last_gpu_write; }
	void               ClearGpuModified() noexcept { m_gpu_modified = false; }

	[[nodiscard]] bool IsBufferModified() const noexcept { return m_buffer_modified; }
	void               MarkBufferModified() noexcept { m_buffer_modified = true; }
	void               ClearBufferModified() noexcept { m_buffer_modified = false; }

	// `full_range` (implied by `pages`) covers the whole range the image is registered and
	// watched over; otherwise a PS4 render target ends at its real size, since the rest of its
	// PS5-layout range is the game's next allocation (God of War Ragnarok's lit target follows
	// its velocity target).
	[[nodiscard]] bool Overlaps(uint64_t address, uint64_t size, bool pages = false,
	                            bool full_range = false) const noexcept {
		const auto own = !pages && !full_range && info.gfx7_guest_size != 0 &&
		                         info.gfx7_guest_size < info.data.size
		                     ? info.gfx7_guest_size
		                     : info.data.size;
		return pages ? ImagePageRangesOverlap(info.data.address, own, address, size)
		             : ImageRangeOverlaps(info.data.address, own, address, size);
	}
	[[nodiscard]] bool SafeToDownload() const noexcept {
		return IsGpuModified() && !IsBufferModified() && !IsCpuDirty();
	}
	[[nodiscard]] bool IsTracked() const noexcept { return track_addr != 0 && track_addr_end != 0; }
	[[nodiscard]] bool IsReadTracked() const noexcept {
		return read_track_addr != 0 && read_track_addr_end != 0;
	}
	[[nodiscard]] uint64_t AccountedSize() const noexcept {
		return backing.image == nullptr ? 0 : Common::AlignUp(info.data.size, 1024);
	}
	[[nodiscard]] uint64_t HashGuestEdges() const;
	// Content hash of a small image's guest bytes at its last upload (see RefreshImage).
	[[nodiscard]] bool     HasUploadHash() const { return m_upload_hash_valid; }
	[[nodiscard]] uint64_t UploadHash() const { return m_upload_hash; }
	void                   SetUploadHash(uint64_t hash, bool valid) {
		m_upload_hash       = hash;
		m_upload_hash_valid = valid;
	}

	[[nodiscard]] bool IsScaled() const noexcept { return scale != 1.0f; }
	// A BCn image stored decoded on a GPU without BCn textures (see BcDecoder).
	[[nodiscard]] bool IsBcDecoded() const noexcept { return m_bc_decoded; }
	// Whether a view may use `format`: color images list the formats of their views, which keeps
	// the driver's framebuffer compression (see the constructor). Any format when nothing is listed.
	[[nodiscard]] bool ViewFormatAllowed(vk::Format format) const noexcept;
	// Set when a view outside the list was created anyway (internal copies and clears); the texture
	// cache then recreates the image without the list at its next lookup.
	[[nodiscard]] bool NeedsAnyViewFormat() const noexcept { return m_needs_any_view_format; }
	[[nodiscard]] static vk::Extent3D ScaledExtent(vk::Extent3D extent, float scale) noexcept;

	ImageInfo        info;
	float            scale = 1.0f;
	VulkanImage      backing;
	std::vector<CachedImageView> views;
	ImageUsage       usage;
	ImageBinding     binding;
	bool             registered     = false;
	mutable uint32_t query_epoch    = 0;
	uint64_t         track_addr     = 0;
	uint64_t         track_addr_end = 0;
	// XXH3 of the image's bytes on its untracked head and tail pages; 0 while tracked (or when
	// that edge is not checked).
	uint64_t         head_hash      = 0;
	uint64_t         tail_hash      = 0;
	// Pages read-watched (no access) after a GL2 writeback, so a CPU read downloads the image
	// (TextureCache::TrackImageRead).
	uint64_t         read_track_addr     = 0;
	uint64_t         read_track_addr_end = 0;
	ImageId          depth_id {};
	// The current stencil plane's mapping into the depth image, also retained by its association.
	ImageSubresourceRange stencil_subresources;
	uint64_t         tick_accessed_last = 0;
	// Order of the last GPU write as a target or storage image, and, for a PS4 1D-tiled texture, the
	// newest such write it has copied in (see TextureCache::AdoptGfx7MicroLevels).
	uint64_t         gpu_write_serial   = 0;
	uint64_t         adopted_serial     = 0;
	size_t           lru_id             = 0;

private:
	friend struct ImageTestAccess;

	void UploadBcDecoded(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer,
	                     uint64_t offset, uint64_t size);
	[[nodiscard]] bool SkipBcDecodedCopy(const Image& source) const;
	bool m_bc_decoded = false;
	std::vector<vk::Format> m_view_formats;
	bool                    m_needs_any_view_format = false;

	[[nodiscard]] static vk::ImageAspectFlags FullAspectMask(vk::Format format) noexcept;
	[[nodiscard]] static vk::ImageAspectFlags PrimaryAspect(vk::Format format) noexcept;
	[[nodiscard]] static uint32_t             CopyRows(uint64_t row_size, uint32_t rows,
	                                                   uint64_t capacity) noexcept;
	[[nodiscard]] static std::pair<uint32_t, uint32_t>
	SanitizeCopyLayers(const Image& source, const Image& destination, uint32_t depth);
	// Resampling paths for images whose host size differs from the guest size (`scale`).
	void UploadScaled(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer,
	                  uint64_t offset, uint64_t size);
	void DownloadScaled(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer,
	                    uint64_t offset, uint64_t size);
	void BlitImage(Image& source);
	void BlitMip(Image& source, uint32_t mip, uint32_t layer);

	GraphicContext&   m_graphics;
	CommandScheduler& m_scheduler;
	uint64_t          m_maybe_cpu_hash   = 0;
	uint64_t          m_upload_hash      = 0;
	bool              m_upload_hash_valid = false;
	bool              m_cpu_dirty        = false;
	bool              m_maybe_cpu_dirty  = false;
	bool              m_maybe_hash_valid = false;
	uint64_t          m_last_gpu_write  = 0;
	bool              m_gpu_modified     = false;
	bool              m_buffer_modified  = false;
};

namespace ImageOps {

void                                 Validate(const ImageInfo& info);
[[nodiscard]] Prospero::BufferFormat RenderTargetTransferFormat(uint32_t bytes_per_element);
/** Highest host-supported sample count not above info.samples (8 -> 4 -> 2 -> 1), queried
 * with the usage/flags the Image constructor will use. Unity titles ask for 8x MSAA that
 * many host GPUs cannot do for every format; without the downgrade the image-format check
 * terminates the emulator at boot. Guest-visible layout fields are not touched. */
[[nodiscard]] uint32_t ResolveHostSampleCount(GraphicContext& graphics, const ImageInfo& info);

} // namespace ImageOps

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_
