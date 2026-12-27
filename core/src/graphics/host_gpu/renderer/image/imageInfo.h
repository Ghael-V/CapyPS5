// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEINFO_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEINFO_H_

#include "common/assert.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

namespace Libs::Graphics {

enum class ColorTransform : uint32_t { None, SwapBgra16, Reverse10_11_11, Rotate2_10_10_10 };

enum class VideoOutCompression : uint8_t {
	Uncompressed,
	Dcc256_256_0,
	Dcc256_64_64,
	Dcc128_128_128,
	Unsupported
};

enum class ImageMetadataKind : uint8_t { None, Htile, Dcc, Cmask };

struct ImageMetadataInfo {
	GuestRange          range;
	ImageMetadataKind   kind                 = ImageMetadataKind::None;
	uint32_t            control              = 0;
	uint32_t            clear_word           = 0;
	uint32_t            clear_word_high      = 0; // CB_COLOR_CLEAR_WORD1, for 64-bit formats
	VideoOutCompression compression          = VideoOutCompression::Uncompressed;
	bool                stencil_compressed   = false;
	bool                clear_register_valid = false;
	bool                dcc_alpha_msb        = true;
	// PS4 (gfx7) depth HTile, rebuilt from the depth image when a shader reads it: 1 + its
	// addressing (bit 0 tiled, [2:1] pipe configuration), 0 when not a PS4 HTile.
	uint8_t             gfx7_htile           = 0;
	uint32_t            gfx7_htile_tiles_x   = 0; // pitch in 8x8 tiles
	uint64_t            gfx7_htile_slice     = 0; // bytes per slice in the gfx7 layout
};

struct ImageSubresources {
	uint32_t levels = 1;
	uint32_t layers = 1;

	// No ordering: {levels, layers} compares levels first, so {1, 8} < {10, 1}. Use Contains.
	[[nodiscard]] bool           operator==(const ImageSubresources&) const noexcept = default;
	[[nodiscard]] constexpr bool Contains(const ImageSubresources& other) const noexcept {
		return levels >= other.levels && layers >= other.layers;
	}
};

struct ImageSubresourceRange {
	uint32_t base_level                                      = 0;
	uint32_t level_count                                     = 1;
	uint32_t base_layer                                      = 0;
	uint32_t layer_count                                     = 1;
	auto     operator<=>(const ImageSubresourceRange&) const = default;
};

struct ImageMipInfo {
	// Guest mip chains run backwards within each layer or volume block-slice.
	// Tail levels share an offset and use tail_x/tail_y within that block.
	uint64_t offset                                 = 0;
	uint64_t size                                   = 0;
	// Padded dimensions in storage elements (compressed blocks for BC formats).
	uint32_t pitch                                  = 0;
	uint32_t height                                 = 0;
	uint64_t linear_offset                          = 0;
	uint64_t linear_size                            = 0; // Per transfer slice.
	uint32_t linear_pitch                           = 0; // Storage elements.
	uint32_t tail_x                                 = 0;
	uint32_t tail_y                                 = 0;
	uint32_t surface_z                              = 0;
	auto     operator<=>(const ImageMipInfo&) const = default;
};

struct ImageInfo {
	GuestRange                   data;
	GuestRange                   stencil;
	ImageMetadataInfo            metadata;
	uint32_t                     htile_clear_mask = UINT32_MAX;
	vk::Format                   pixel_format     = vk::Format::eUndefined;
	Prospero::BufferFormat       guest_format     = Prospero::BufferFormat::kInvalid;
	Prospero::ImageType          type             = Prospero::ImageType::kColor2D;
	vk::Extent3D                 extent           = {1, 1, 1};
	ImageSubresources            resources;
	uint32_t                     pitch           = 0;
	uint32_t                     bytes_per_block = 0;
	uint32_t                     samples         = 1; // of the host image
	// Fragments per texel in guest memory, when the host image has another count (EQAA targets, or
	// a count the host GPU lacks). 0: same as `samples`.
	uint32_t                     guest_samples   = 0;
	Prospero::TileMode           tile_mode       = Prospero::TileMode::kLinear;
	bool                         bgra16          = false;
	std::array<ImageMipInfo, 16> mip_layout {};
	TileTextureBlockLayout       tiling;
	uint64_t                     tiled_slice_stride = 0;
	// Nonzero for guest-linear and depth-plane transfers; tiled colors are mip-major.
	uint64_t linear_slice_stride = 0;
	uint32_t first_tail_level    = 16;
	// PS4 (gfx7) 1D-thin micro-tiled texture: its padded pitch, nonzero when guest memory is laid
	// out that way, and whether its mips are padded to powers of two.
	uint32_t gfx7_micro_pitch = 0;
	bool     gfx7_micro_pow2  = false;
	// With gfx7_micro_pitch: guest memory is linear (tile index 8), in raster order.
	bool     gfx7_linear      = false;
	// With gfx7_micro_pitch: a 1D-thick volume (tile index 19), micro tiles of 8x8x4 texels.
	bool     gfx7_micro_thick = false;
	// PS4 (gfx7) render target: the bytes it really occupies in guest memory, 0 when unknown.
	// data.size follows the gfx10 layout and can be larger, covering the game's next allocation.
	uint64_t gfx7_guest_size  = 0;
	// Views may use any compatible format: no format list (see Image::ViewFormatAllowed).
	bool     any_view_format  = false;

	struct Gfx7MicroLevel {
		uint32_t pitch  = 0; // blocks
		uint32_t height = 0; // blocks
		uint64_t size   = 0; // one slice (one 4-slice group when thick), bytes
		uint32_t groups = 1; // thick volumes: 4-slice groups of the level
	};
	[[nodiscard]] Gfx7MicroLevel Gfx7MicroLevelLayout(uint32_t level) const;
	[[nodiscard]] uint64_t       Gfx7MicroSize() const;
	// Slices a level holds: with POW2_PAD the count rounds up to a power of two (a cube's six faces
	// take the room of eight).
	[[nodiscard]] uint32_t       Gfx7MicroSlots() const;
	[[nodiscard]] uint64_t       Gfx7MicroLevelOffset(uint32_t level) const;

	void                                           UpdateSize();
	[[nodiscard]] uint64_t                         LinearSize(uint32_t levels = 0) const;
	[[nodiscard]] vk::Extent3D                     MipExtent(uint32_t level) const;
	[[nodiscard]] std::vector<vk::BufferImageCopy> BufferCopies(uint64_t buffer_offset = 0,
	                                                            uint32_t levels        = 0) const;

	[[nodiscard]] ColorTransform GetColorTransform() const noexcept {
		if (bgra16) return ColorTransform::SwapBgra16;
		switch (guest_format) {
			case Prospero::BufferFormat::k10_11_11Float:
				return ColorTransform::Reverse10_11_11;
			case Prospero::BufferFormat::k2_10_10_10UNorm:
				return ColorTransform::Rotate2_10_10_10;
			default: return ColorTransform::None;
		}
	}
	[[nodiscard]] constexpr uint32_t GuestSamples() const noexcept {
		return guest_samples != 0 ? guest_samples : samples;
	}
	[[nodiscard]] constexpr bool HasStencil() const noexcept { return !stencil.Empty(); }
	[[nodiscard]] constexpr bool HasMetadata() const noexcept {
		return metadata.kind != ImageMetadataKind::None;
	}
	[[nodiscard]] bool IsDepth() const noexcept;
	[[nodiscard]] bool IsBlock() const noexcept {
		return Prospero::BlockCompressedBytesPerBlock(guest_format) != 0;
	}
	[[nodiscard]] bool IsTiled() const noexcept { return tile_mode != Prospero::TileMode::kLinear; }
	[[nodiscard]] constexpr bool IsVolume() const noexcept {
		return type == Prospero::ImageType::kColor3D;
	}
	[[nodiscard]] constexpr uint32_t TransferLayers() const noexcept {
		return IsVolume() ? extent.depth : resources.layers;
	}
	[[nodiscard]] vk::Extent2D BlockExtent() const noexcept {
		const auto shift = Prospero::BlockCompressedBytesPerBlock(guest_format) != 0 ? 2u : 0u;
		return {pitch >> shift, extent.height >> shift};
	}
	[[nodiscard]] bool IsCompatible(const ImageInfo& other) const noexcept {
		return pixel_format == other.pixel_format && GuestSamples() == other.GuestSamples() &&
		       bytes_per_block == other.bytes_per_block &&
		       GetColorTransform() == other.GetColorTransform();
	}
	[[nodiscard]] int32_t MipOf(const ImageInfo& container) const noexcept {
		if (container.resources.levels > container.mip_layout.size()) {
			return -1;
		}
		for (uint32_t level = 0; level < container.resources.levels; level++) {
			if (SliceOf(container, static_cast<int32_t>(level)) >= 0) {
				return static_cast<int32_t>(level);
			}
		}
		return -1;
	}
	[[nodiscard]] int32_t SliceOf(const ImageInfo& container, int32_t mip) const noexcept {
		if (!IsCompatible(container) || tile_mode != container.tile_mode || type != container.type ||
		    IsVolume() || resources.levels != 1 || resources.layers == 0 ||
		    container.resources.layers == 0 || mip < 0 ||
		    static_cast<uint32_t>(mip) >= container.resources.levels ||
		    container.resources.levels > container.mip_layout.size() ||
		    !data.Valid() || !container.data.Valid() || data.address < container.data.address ||
		    data.End() > container.data.End()) {
			return -1;
		}
		if (HasStencil() != container.HasStencil() ||
		    (HasStencil() && (stencil.address < container.stencil.address ||
		                      stencil.End() > container.stencil.End()))) {
			return -1;
		}

		const auto  level  = static_cast<uint32_t>(mip);
		const auto& layout = container.mip_layout[level];
		if (extent.width != std::max(container.extent.width >> level, 1u) ||
		    extent.height != std::max(container.extent.height >> level, 1u) ||
		    extent.depth != container.extent.depth || mip_layout[0].pitch != layout.pitch ||
		    mip_layout[0].height != layout.height || layout.size == 0 ||
		    layout.size % container.resources.layers != 0 ||
		    container.data.size % container.resources.layers != 0 ||
		    data.size % resources.layers != 0) {
			return -1;
		}

		// PS5 block slices contain the entire reversed mip chain.
		const auto slice_stride = container.data.size / container.resources.layers;
		const auto child_stride = data.size / resources.layers;
		if (child_stride != layout.size / container.resources.layers ||
		    layout.offset >= slice_stride || child_stride > slice_stride - layout.offset ||
		    (resources.layers > 1 && child_stride != slice_stride)) {
			return -1;
		}
		const auto address_delta = data.address - container.data.address;
		if (address_delta < layout.offset || (address_delta - layout.offset) % slice_stride != 0) {
			return -1;
		}
		const auto layer = (address_delta - layout.offset) / slice_stride;
		if (layer > INT32_MAX || layer >= container.resources.layers ||
		    resources.layers > container.resources.layers - layer) {
			return -1;
		}
		return static_cast<int32_t>(layer);
	}
};

struct ImageViewInfo {
	vk::Format           format      = vk::Format::eUndefined;
	vk::ImageViewType    type        = vk::ImageViewType::e2D;
	vk::ImageAspectFlags aspect      = vk::ImageAspectFlagBits::eColor;
	uint32_t             base_level  = 0;
	uint32_t             level_count = 1;
	uint32_t             min_lod     = 0; // U4.8 clamp relative to base_level.
	uint32_t             base_layer  = 0;
	uint32_t             layer_count = 1;
	vk::ComponentMapping mapping     = {};
	vk::ImageUsageFlags  usage       = vk::ImageUsageFlagBits::eSampled;

	[[nodiscard]] bool operator==(const ImageViewInfo& rhs) const noexcept {
		return format == rhs.format && type == rhs.type && aspect == rhs.aspect &&
		       base_level == rhs.base_level && level_count == rhs.level_count &&
		       min_lod == rhs.min_lod && base_layer == rhs.base_layer &&
		       layer_count == rhs.layer_count && mapping.r == rhs.mapping.r &&
		       mapping.g == rhs.mapping.g && mapping.b == rhs.mapping.b &&
		       mapping.a == rhs.mapping.a && usage == rhs.usage;
	}
};

struct DepthFormatPolicy {
	Prospero::DepthFormat     depth_format;
	Prospero::BufferFormat    guest_format;
	uint32_t                  bytes_per_element;
	vk::Format                depth_attachment_format;
	std::array<vk::Format, 3> stencil_attachment_formats;
};

inline constexpr std::array<DepthFormatPolicy, 3> DEPTH_FORMAT_POLICIES {{
    {Prospero::DepthFormat::kZ16,
     Prospero::BufferFormat::k16UNorm,
     2,
     vk::Format::eD16Unorm,
     {vk::Format::eD16UnormS8Uint, vk::Format::eD24UnormS8Uint, vk::Format::eD32SfloatS8Uint}},
    {Prospero::DepthFormat::kZ32F,
     Prospero::BufferFormat::k32Float,
     4,
     vk::Format::eD32Sfloat,
     {vk::Format::eD32SfloatS8Uint, vk::Format::eUndefined, vk::Format::eUndefined}},
    // PS4 Z_24: a 32-bit element; D32 float holds every 24-bit unorm depth exactly.
    {Prospero::DepthFormat::kZ24,
     Prospero::BufferFormat::k32UInt,
     4,
     vk::Format::eD32Sfloat,
     {vk::Format::eD32SfloatS8Uint, vk::Format::eD24UnormS8Uint, vk::Format::eUndefined}},
}};

[[nodiscard]] inline constexpr const DepthFormatPolicy*
FindDepthFormatPolicy(Prospero::DepthFormat depth_format) noexcept {
	for (const auto& policy: DEPTH_FORMAT_POLICIES) {
		if (policy.depth_format == depth_format) {
			return &policy;
		}
	}
	return nullptr;
}

[[nodiscard]] inline constexpr const DepthFormatPolicy*
FindGuestDepthFormatPolicy(Prospero::BufferFormat guest_format) noexcept {
	for (const auto& policy: DEPTH_FORMAT_POLICIES) {
		if (policy.guest_format == guest_format) {
			return &policy;
		}
	}
	return nullptr;
}

[[nodiscard]] inline constexpr bool IsStencilAttachmentFormat(const DepthFormatPolicy& policy,
                                                              vk::Format format) noexcept {
	for (const auto candidate: policy.stencil_attachment_formats) {
		if (candidate != vk::Format::eUndefined && candidate == format) {
			return true;
		}
	}
	return false;
}

[[nodiscard]] inline constexpr vk::Format DepthAttachmentFormat(const DepthFormatPolicy& policy,
                                                                bool has_stencil) noexcept {
	return has_stencil ? policy.stencil_attachment_formats.front() : policy.depth_attachment_format;
}

[[nodiscard]] inline constexpr vk::Format
DepthAttachmentFormat(Prospero::DepthFormat   depth_format,
                      Prospero::StencilFormat stencil_format) noexcept {
	bool has_stencil = false;
	switch (stencil_format) {
		case Prospero::StencilFormat::kInvalid: break;
		case Prospero::StencilFormat::k8UInt: has_stencil = true; break;
		default: return vk::Format::eUndefined;
	}
	const auto* policy = FindDepthFormatPolicy(depth_format);
	return policy == nullptr ? vk::Format::eUndefined : DepthAttachmentFormat(*policy, has_stencil);
}

[[nodiscard]] inline constexpr vk::ImageUsageFlags DepthTargetImageUsage() noexcept {
	return vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled |
	       vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst;
}

[[nodiscard]] inline constexpr vk::Format DepthAspectTransferFormat(vk::Format format) noexcept {
	switch (format) {
		case vk::Format::eD16Unorm:
		case vk::Format::eD16UnormS8Uint: return vk::Format::eD16Unorm;
		case vk::Format::eD24UnormS8Uint: return vk::Format::eX8D24UnormPack32;
		case vk::Format::eD32Sfloat:
		case vk::Format::eD32SfloatS8Uint: return vk::Format::eD32Sfloat;
		default: return vk::Format::eUndefined;
	}
}

inline bool ImageInfo::IsDepth() const noexcept {
	return DepthAspectTransferFormat(pixel_format) != vk::Format::eUndefined;
}

[[nodiscard]] inline constexpr uint32_t DepthAspectTransferBytes(vk::Format format) noexcept {
	switch (DepthAspectTransferFormat(format)) {
		case vk::Format::eD16Unorm: return 2;
		case vk::Format::eX8D24UnormPack32:
		case vk::Format::eD32Sfloat: return 4;
		default: return 0;
	}
}

[[nodiscard]] inline constexpr uint32_t EncodeD16AsD24(uint16_t value) noexcept {
	return static_cast<uint32_t>((static_cast<uint64_t>(value) * 0x00ffffffu + 0x7fffu) / 0xffffu);
}

[[nodiscard]] inline uint32_t EncodeD16AsD32(uint16_t value) noexcept {
	return std::bit_cast<uint32_t>(static_cast<float>(value) / 65535.0f);
}

[[nodiscard]] inline constexpr bool IsSupportedDepthTargetFormat(const ImageInfo& info) {
	const auto* policy = FindGuestDepthFormatPolicy(info.guest_format);
	// A stencil-only target (no Z surface): an S8 attachment over the stencil plane.
	if (info.pixel_format == vk::Format::eS8Uint) {
		return info.guest_format == Prospero::BufferFormat::k8UInt && info.bytes_per_block == 1 &&
		       !info.HasStencil() && info.samples == 1 && info.resources.levels == 1 &&
		       info.metadata.kind != ImageMetadataKind::Dcc &&
		       info.metadata.kind != ImageMetadataKind::Cmask;
	}
	return policy != nullptr && info.bytes_per_block == policy->bytes_per_element &&
	       (info.HasStencil() ? IsStencilAttachmentFormat(*policy, info.pixel_format)
	                          : info.pixel_format == policy->depth_attachment_format);
}

[[nodiscard]] inline constexpr bool IsSupportedDepthPlaneReadback(const ImageInfo& info) {
	if (!IsSupportedDepthTargetFormat(info)) {
		return false;
	}
	const auto transfer_bytes = DepthAspectTransferBytes(info.pixel_format);
	return transfer_bytes == info.bytes_per_block ||
	       (info.bytes_per_block == sizeof(uint16_t) && transfer_bytes == sizeof(uint32_t));
}

[[nodiscard]] inline VideoOutCompression
ClassifyVideoOutCompression(bool compressed, uint64_t metadata_address, uint32_t dcc_control,
                            uint64_t dcc_clear_color) noexcept {
	constexpr uint32_t DCC_256_256_0   = 0x00000048u;
	constexpr uint32_t DCC_256_64_64   = 0x00000208u;
	constexpr uint32_t DCC_128_128_128 = 0x00100024u;
	if (!compressed) {
		return metadata_address == 0 && dcc_control == 0 && dcc_clear_color == 0
		           ? VideoOutCompression::Uncompressed
		           : VideoOutCompression::Unsupported;
	}
	if (metadata_address == 0 || (metadata_address & 0xffu) != 0) {
		return VideoOutCompression::Unsupported;
	}
	switch (dcc_control) {
		case DCC_256_256_0: return VideoOutCompression::Dcc256_256_0;
		case DCC_256_64_64: return VideoOutCompression::Dcc256_64_64;
		case DCC_128_128_128: return VideoOutCompression::Dcc128_128_128;
		default: return VideoOutCompression::Unsupported;
	}
}

struct VideoOutPixelFormatInfo {
	vk::Format             format            = vk::Format::eUndefined;
	Prospero::BufferFormat guest_format      = Prospero::BufferFormat::kInvalid;
	uint32_t               bytes_per_element = 0;
	bool                   bgra16            = false;
};

struct VideoOutFormatPolicy {
	uint64_t                pixel_format;
	VideoOutPixelFormatInfo info;
};

inline constexpr uint64_t VIDEO_OUT_PIXEL_FORMAT_R10_G10_B10_A2_BT2100_PQ = 0x8100070422000000ull;
inline constexpr uint64_t VIDEO_OUT_PIXEL_FORMAT_B10_G10_R10_A2_BT2100_PQ = 0x8100070400000000ull;
inline constexpr uint64_t VIDEO_OUT_PIXEL_FORMAT_R16_G16_B16_A16_FLOAT_FOR_BT2100_PQ =
    0xc001070722000000ull;
inline constexpr uint64_t VIDEO_OUT_PIXEL_FORMAT_B16_G16_R16_A16_FLOAT_FOR_BT2100_PQ =
    0xc001070700000000ull;

// Linear-light SDR VideoOut formats: their pixels need the sRGB transfer before the screen.
[[nodiscard]] constexpr bool IsLinearVideoOutPixelFormat(uint64_t format) {
	switch (format) {
		case 0x8100000622000000ull:
		case 0x8100000600000000ull:
		case 0xc001000622000000ull:
		case 0xc001000600000000ull: return true;
		default: return false;
	}
}

[[nodiscard]] constexpr bool IsHdrVideoOutPixelFormat(uint64_t format) {
	switch (format) {
		case VIDEO_OUT_PIXEL_FORMAT_R10_G10_B10_A2_BT2100_PQ:
		case VIDEO_OUT_PIXEL_FORMAT_B10_G10_R10_A2_BT2100_PQ:
		case VIDEO_OUT_PIXEL_FORMAT_R16_G16_B16_A16_FLOAT_FOR_BT2100_PQ:
		case VIDEO_OUT_PIXEL_FORMAT_B16_G16_R16_A16_FLOAT_FOR_BT2100_PQ: return true;
		default: return false;
	}
}

inline constexpr std::array<VideoOutFormatPolicy, 12> VIDEO_OUT_FORMAT_POLICIES {{
    {0x8000000022000000ull,
     {vk::Format::eR8G8B8A8Srgb, Prospero::BufferFormat::k8_8_8_8Srgb, 4, false}},
    {0x8000000000000000ull,
     {vk::Format::eB8G8R8A8Srgb, Prospero::BufferFormat::k8_8_8_8Srgb, 4, false}},
    {0x8100000022000000ull,
     {vk::Format::eA2B10G10R10UnormPack32, Prospero::BufferFormat::k10_10_10_2UNorm, 4, false}},
    {0x8100000000000000ull,
     {vk::Format::eA2R10G10B10UnormPack32, Prospero::BufferFormat::k10_10_10_2UNorm, 4, false}},
    {0x8100000622000000ull,
     {vk::Format::eA2B10G10R10UnormPack32, Prospero::BufferFormat::k10_10_10_2UNorm, 4, false}},
    {0x8100000600000000ull,
     {vk::Format::eA2R10G10B10UnormPack32, Prospero::BufferFormat::k10_10_10_2UNorm, 4, false}},
    {VIDEO_OUT_PIXEL_FORMAT_R10_G10_B10_A2_BT2100_PQ,
     {vk::Format::eA2B10G10R10UnormPack32, Prospero::BufferFormat::k10_10_10_2UNorm, 4, false}},
    {VIDEO_OUT_PIXEL_FORMAT_B10_G10_R10_A2_BT2100_PQ,
     {vk::Format::eA2R10G10B10UnormPack32, Prospero::BufferFormat::k10_10_10_2UNorm, 4, false}},
    {0xc001000622000000ull,
     {vk::Format::eR16G16B16A16Sfloat, Prospero::BufferFormat::k16_16_16_16Float, 8, false}},
    {0xc001000600000000ull,
     {vk::Format::eR16G16B16A16Sfloat, Prospero::BufferFormat::k16_16_16_16Float, 8, true}},
    {VIDEO_OUT_PIXEL_FORMAT_R16_G16_B16_A16_FLOAT_FOR_BT2100_PQ,
     {vk::Format::eR16G16B16A16Sfloat, Prospero::BufferFormat::k16_16_16_16Float, 8, false}},
    {VIDEO_OUT_PIXEL_FORMAT_B16_G16_R16_A16_FLOAT_FOR_BT2100_PQ,
     {vk::Format::eR16G16B16A16Sfloat, Prospero::BufferFormat::k16_16_16_16Float, 8, true}},
}};

[[nodiscard]] inline bool DecodeVideoOutPixelFormat(uint64_t                 pixel_format,
                                                    VideoOutPixelFormatInfo& info) {
	for (const auto& policy: VIDEO_OUT_FORMAT_POLICIES) {
		if (policy.pixel_format == pixel_format) {
			info = policy.info;
			return true;
		}
	}
	return false;
}

[[nodiscard]] inline bool IsSupportedVideoOutFormat(const ImageInfo& info) {
	for (const auto& policy: VIDEO_OUT_FORMAT_POLICIES) {
		if (info.pixel_format == policy.info.format &&
		    info.guest_format == policy.info.guest_format &&
		    info.bytes_per_block == policy.info.bytes_per_element &&
		    info.bgra16 == policy.info.bgra16) {
			return true;
		}
	}
	return false;
}

[[nodiscard]] inline bool DecodePackedColorClear(vk::Format format, uint32_t packed,
                                                 vk::ClearColorValue& clear) {
	vk::ClearColorValue next {};
	const auto unorm8 = [](uint32_t value) { return static_cast<float>(value & 0xffu) / 255.0f; };
	const auto srgb8  = [](uint32_t value) {
		const auto encoded = static_cast<float>(value & 0xffu) / 255.0f;
		return encoded <= 0.04045f ? encoded / 12.92f : std::pow((encoded + 0.055f) / 1.055f, 2.4f);
	};
	const auto float16 = [](uint32_t value) {
		const auto sign = (value & 0x8000u) << 16u;
		const auto exponent = (value >> 10u) & 0x1fu;
		const auto mantissa = value & 0x3ffu;
		if (exponent == 0) {
			return std::copysign(static_cast<float>(mantissa) * 0x1p-24f,
			                     std::bit_cast<float>(sign));
		}
		return std::bit_cast<float>(sign | ((exponent == 31 ? 255u : exponent + 112u) << 23u) |
		                            (mantissa << 13u));
	};
	switch (format) {
		case vk::Format::eR16G16Sfloat:
			next.float32[1] = float16(packed >> 16u);
			[[fallthrough]];
		case vk::Format::eR16Sfloat: next.float32[0] = float16(packed); break;
		case vk::Format::eR16G16Unorm:
			next.float32[1] = static_cast<float>(packed >> 16u) / 65535.0f;
			[[fallthrough]];
		case vk::Format::eR16Unorm:
			next.float32[0] = static_cast<float>(packed & 0xffffu) / 65535.0f;
			break;
		// A single-plane float target carries its clear as raw float bits, the same encoding the
		// depth decoder below uses. Without this the clear is discarded and the target keeps stale
		// contents.
		case vk::Format::eR32Sfloat: next.float32[0] = std::bit_cast<float>(packed); break;
		case vk::Format::eR32Uint: next.uint32[0] = packed; break;
		case vk::Format::eR32Sint: next.int32[0] = static_cast<int32_t>(packed); break;
		// Narrow targets hold their channels in the low bits of the first word. UFC 6 (PPSA23566)
		// fast-clears an R8_UINT map through CMASK every frame and then writes only part of it;
		// without these the clear was dropped and old contents piled up.
		case vk::Format::eR8Uint: next.uint32[0] = packed & 0xffu; break;
		case vk::Format::eR8Unorm: next.float32[0] = unorm8(packed); break;
		case vk::Format::eR8G8Uint:
			next.uint32[0] = packed & 0xffu;
			next.uint32[1] = (packed >> 8u) & 0xffu;
			break;
		case vk::Format::eR8G8Unorm:
			next.float32[0] = unorm8(packed);
			next.float32[1] = unorm8(packed >> 8u);
			break;
		case vk::Format::eR16Uint: next.uint32[0] = packed & 0xffffu; break;
		case vk::Format::eR8G8B8A8Srgb:
			next.float32[0] = srgb8(packed);
			next.float32[1] = srgb8(packed >> 8u);
			next.float32[2] = srgb8(packed >> 16u);
			next.float32[3] = unorm8(packed >> 24u);
			break;
		case vk::Format::eB8G8R8A8Srgb:
			next.float32[0] = srgb8(packed >> 16u);
			next.float32[1] = srgb8(packed >> 8u);
			next.float32[2] = srgb8(packed);
			next.float32[3] = unorm8(packed >> 24u);
			break;
		case vk::Format::eR8G8B8A8Unorm:
			next.float32[0] = unorm8(packed);
			next.float32[1] = unorm8(packed >> 8u);
			next.float32[2] = unorm8(packed >> 16u);
			next.float32[3] = unorm8(packed >> 24u);
			break;
		case vk::Format::eB8G8R8A8Unorm:
			next.float32[0] = unorm8(packed >> 16u);
			next.float32[1] = unorm8(packed >> 8u);
			next.float32[2] = unorm8(packed);
			next.float32[3] = unorm8(packed >> 24u);
			break;
		case vk::Format::eA2B10G10R10UnormPack32:
			next.float32[0] = static_cast<float>(packed & 0x3ffu) / 1023.0f;
			next.float32[1] = static_cast<float>((packed >> 10u) & 0x3ffu) / 1023.0f;
			next.float32[2] = static_cast<float>((packed >> 20u) & 0x3ffu) / 1023.0f;
			next.float32[3] = static_cast<float>((packed >> 30u) & 0x3u) / 3.0f;
			break;
		case vk::Format::eA2R10G10B10UnormPack32:
			next.float32[0] = static_cast<float>((packed >> 20u) & 0x3ffu) / 1023.0f;
			next.float32[1] = static_cast<float>((packed >> 10u) & 0x3ffu) / 1023.0f;
			next.float32[2] = static_cast<float>(packed & 0x3ffu) / 1023.0f;
			next.float32[3] = static_cast<float>((packed >> 30u) & 0x3u) / 3.0f;
			break;
		case vk::Format::eB10G11R11UfloatPack32: {
			// Unsigned floats with a 5-bit exponent: 6-bit mantissas for R and G, 5-bit for B.
			const auto ufloat = [](uint32_t value, uint32_t mantissa_bits) {
				const auto exponent = value >> mantissa_bits;
				const auto mantissa = value & ((1u << mantissa_bits) - 1u);
				const auto scale    = static_cast<float>(1u << mantissa_bits);
				if (exponent == 0) {
					return static_cast<float>(mantissa) / scale * 0x1p-14f;
				}
				return (1.0f + static_cast<float>(mantissa) / scale) *
				       std::ldexp(1.0f, static_cast<int>(exponent) - 15);
			};
			next.float32[0] = ufloat(packed & 0x7ffu, 6);
			next.float32[1] = ufloat((packed >> 11u) & 0x7ffu, 6);
			next.float32[2] = ufloat(packed >> 22u, 5);
			next.float32[3] = 1.0f;
			break;
		}
		default:
			// All-zero bits are zero in every float, normalized and integer format.
			if (packed != 0u) {
				return false;
			}
			break;
	}
	clear = next;
	return true;
}

// A register clear of a 64-bit color target: CB_COLOR_CLEAR_WORD0 holds the low half of the
// pixel and WORD1 the high half. Narrower formats only use the first word.
[[nodiscard]] inline bool DecodePackedColorClear64(vk::Format format, uint32_t low, uint32_t high,
                                                   vk::ClearColorValue& clear) {
	const auto float16 = [](uint32_t value) {
		const auto sign     = (value & 0x8000u) << 16u;
		const auto exponent = (value >> 10u) & 0x1fu;
		const auto mantissa = value & 0x3ffu;
		if (exponent == 0) {
			return std::copysign(static_cast<float>(mantissa) * 0x1p-24f, std::bit_cast<float>(sign));
		}
		return std::bit_cast<float>(sign | ((exponent == 31 ? 255u : exponent + 112u) << 23u) |
		                            (mantissa << 13u));
	};
	vk::ClearColorValue next {};
	switch (format) {
		case vk::Format::eR16G16B16A16Sfloat:
			next.float32[0] = float16(low & 0xffffu);
			next.float32[1] = float16(low >> 16u);
			next.float32[2] = float16(high & 0xffffu);
			next.float32[3] = float16(high >> 16u);
			break;
		case vk::Format::eR16G16B16A16Unorm:
			next.float32[0] = static_cast<float>(low & 0xffffu) / 65535.0f;
			next.float32[1] = static_cast<float>(low >> 16u) / 65535.0f;
			next.float32[2] = static_cast<float>(high & 0xffffu) / 65535.0f;
			next.float32[3] = static_cast<float>(high >> 16u) / 65535.0f;
			break;
		case vk::Format::eR16G16B16A16Uint:
			next.uint32[0] = low & 0xffffu;
			next.uint32[1] = low >> 16u;
			next.uint32[2] = high & 0xffffu;
			next.uint32[3] = high >> 16u;
			break;
		case vk::Format::eR32G32Sfloat:
			next.float32[0] = std::bit_cast<float>(low);
			next.float32[1] = std::bit_cast<float>(high);
			break;
		case vk::Format::eR32G32Uint:
			next.uint32[0] = low;
			next.uint32[1] = high;
			break;
		default: return DecodePackedColorClear(format, low, clear);
	}
	clear = next;
	return true;
}

// Unlike a register clear, a DWORD fill repeats the same word across the entire pixel.
// Keep this separate: the first register word alone cannot describe a 64-bit color.
[[nodiscard]] inline bool DecodeColorDwordFill(vk::Format format, uint32_t packed,
                                               vk::ClearColorValue& clear) {
	if ((format == vk::Format::eR16Sfloat || format == vk::Format::eR16Unorm ||
	     format == vk::Format::eR16Uint || format == vk::Format::eR8G8Unorm ||
	     format == vk::Format::eR8G8Uint) &&
	    (packed & 0xffffu) != (packed >> 16u)) {
		return false;
	}
	if ((format == vk::Format::eR8Unorm || format == vk::Format::eR8Uint) &&
	    packed != (packed & 0xffu) * 0x01010101u) {
		return false;
	}
	if (format == vk::Format::eR16G16B16A16Sfloat) {
		if (packed != 0) {
			return false;
		}
		clear = vk::ClearColorValue {};
		return true;
	}
	return DecodePackedColorClear(format, packed, clear);
}

[[nodiscard]] inline bool DecodePackedStencilClear(uint32_t packed, uint8_t& clear) {
	const auto value = static_cast<uint8_t>(packed);
	if (packed != static_cast<uint32_t>(value) * 0x01010101u) {
		return false;
	}
	clear = value;
	return true;
}

[[nodiscard]] inline bool DecodePackedDepthClear(vk::Format format, uint32_t packed, float& clear) {
	if (DepthAspectTransferFormat(format) == vk::Format::eD16Unorm) {
		// A DWORD fill contains two depth texels. Only equal halfwords are a uniform clear.
		const uint32_t depth = packed & 0xffffu;
		if ((packed >> 16u) != depth) {
			return false;
		}
		clear = static_cast<float>(depth) / 65535.0f;
		return true;
	}
	if (format != vk::Format::eD32Sfloat && format != vk::Format::eD32SfloatS8Uint) {
		return false;
	}
	const auto value = std::bit_cast<float>(packed);
	if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
		return false;
	}
	clear = value;
	return true;
}

[[nodiscard]] inline bool ImageRangeOverlaps(uint64_t left, uint64_t left_size, uint64_t right,
                                             uint64_t right_size) {
	if (left_size == 0 || right_size == 0 || left > UINT64_MAX - left_size ||
	    right > UINT64_MAX - right_size) {
		EXIT("invalid image overlap range\n");
	}
	return left < right + right_size && right < left + left_size;
}

[[nodiscard]] inline bool ImageRangeOverlaps(GuestRange left, GuestRange right) {
	return ImageRangeOverlaps(left.address, left.size, right.address, right.size);
}

[[nodiscard]] inline bool ImagePageRangesOverlap(uint64_t left, uint64_t left_size, uint64_t right,
                                                 uint64_t right_size) {
	if (left_size == 0 || right_size == 0 || left > UINT64_MAX - left_size ||
	    right > UINT64_MAX - right_size) {
		EXIT("invalid image page-overlap range\n");
	}
	const auto left_first  = left / TRACKER_PAGE_SIZE;
	const auto left_last   = (left + left_size - 1) / TRACKER_PAGE_SIZE;
	const auto right_first = right / TRACKER_PAGE_SIZE;
	const auto right_last  = (right + right_size - 1) / TRACKER_PAGE_SIZE;
	return left_first <= right_last && right_first <= left_last;
}

[[nodiscard]] inline bool ImagePageRangesOverlap(GuestRange left, GuestRange right) {
	return ImagePageRangesOverlap(left.address, left.size, right.address, right.size);
}

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEINFO_H_
