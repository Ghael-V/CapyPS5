// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/debugFlags.h"
#if defined(__ANDROID__)
#include "android/capyps5_jni.h"
#endif
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/hostMemory.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/HostFeatures.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>
#include <fmt/format.h>
#include <limits>
#include <mutex>
#include <span>
#include <vector>

#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif

namespace Libs::Graphics {

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;

} // namespace

vk::DescriptorType NativeDescriptorType(BindingKind kind) {
	const auto image_class = ShaderRecompiler::IR::ImageBindingResourceClass(kind);
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Sampled) {
		return vk::DescriptorType::eSampledImage;
	}
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Storage) {
		return vk::DescriptorType::eStorageImage;
	}
	switch (kind) {
		case BindingKind::Samplers: return vk::DescriptorType::eSampler;
		case BindingKind::Buffers:
		case BindingKind::Gds:
		case BindingKind::BdaPagetable:
		case BindingKind::FaultBuffer:
		case BindingKind::FlattenedSrt:
		case BindingKind::ShaderData:
		case BindingKind::SharedMemory: return vk::DescriptorType::eStorageBuffer;
		case BindingKind::Count: EXIT("invalid native descriptor binding kind");
	}
	EXIT("invalid native descriptor binding kind");
}

vk::DescriptorImageInfo MakeImageInfo(const TextureBinding& texture, uint32_t element) {
	vk::ImageView view = nullptr;
	if (texture.mip_views.empty()) {
		if (element == 0u) {
			view = texture.image_view;
		}
	} else if (element < texture.mip_views.size()) {
		view = texture.mip_views[element];
	}
	EXIT_IF(!texture.image_id || view == nullptr || texture.layout == vk::ImageLayout::eUndefined);
	return {nullptr, view, texture.layout};
}

static Prospero::ImageType TextureType(const ShaderTextureResource& descriptor) {
	const auto type = descriptor.Type();
	return type == Prospero::ImageType::kCube ? Prospero::ImageType::kColor2DArray : type;
}

// 1D textures are 2D images one texel high (HostFeatures::one_dimensional_as_2d), so they share
// 2D surfaces at their address.
static Prospero::ImageType TextureBaseType(Prospero::ImageType type) {
	const bool host_1d = !ShaderRecompiler::g_host_features.one_dimensional_as_2d;
	switch (type) {
		case Prospero::ImageType::kColor1D:
			return host_1d ? Prospero::ImageType::kColor1D : Prospero::ImageType::kColor2D;
		case Prospero::ImageType::kColor1DArray:
			return host_1d ? Prospero::ImageType::kColor1D : Prospero::ImageType::kColor2D;
		case Prospero::ImageType::kColor2DArray:
		case Prospero::ImageType::kColor2DMsaa:
		case Prospero::ImageType::kColor2DMsaaArray: return Prospero::ImageType::kColor2D;
		default: return type;
	}
}

static bool IsMultisampledTexture(Prospero::ImageType type) {
	return type == Prospero::ImageType::kColor2DMsaa ||
	       type == Prospero::ImageType::kColor2DMsaaArray;
}

static void TraceBufferContents(const char* kind, uint64_t address, uint64_t size, bool written) {
	if (!Common::DebugFlags::FrameTracing()) {
		return;
	}
	uint32_t words[16] = {};
	const bool ok = Libs::LibKernel::Memory::ReadGuestMemory(address, words,
	                                                         std::min<uint64_t>(size, sizeof(words)));
	Common::DebugFlags::FrameTrace("    %s 0x%llx size=%llu w=%d %s %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x",
	                               kind, static_cast<unsigned long long>(address),
	                               static_cast<unsigned long long>(size), written ? 1 : 0, ok ? "" : "(unreadable)",
	                               words[0], words[1], words[2], words[3], words[4], words[5], words[6],
	                               words[7], words[8], words[9], words[10], words[11]);
}

static vk::DescriptorBufferInfo
NativeStorageBuffer(RenderContext& context, const PreparedBindings::BufferSource& source,
                    const ShaderRecompiler::IR::BufferResource& resource, uint32_t& buffer_offset) {
	buffer_offset = 0;

	auto [address, size, id] = source;
	if (address == 0 || size == 0) {
		return {context.GetBufferCache().GetBuffer(NULL_BUFFER_ID).Handle(), 0, 16};
	}
	const auto& graphics  = context.GetGraphics();
	const auto  alignment = graphics.StorageMinAlignment();
	const auto  max_range = graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	if (size > max_range) {
		size = max_range;
	}
	TraceBufferContents("buf", address, size, resource.written);
	auto [buffer, offset] = context.GetBufferCache().ObtainBuffer(
	    address, size, resource.written,
	    resource.formatted || (resource.read && Config::SyncRawImageBuffersEnabled()), id);
	const auto aligned_offset = Common::AlignDown(offset, alignment);
	const auto adjustment     = offset - aligned_offset;
	if (adjustment >= 256 || size > max_range - adjustment) {
		LOGF("storage buffer offset adjustment is unsupported: adj=%llu size=%llu max=%u\n", adjustment, size, max_range);
		return {context.GetBufferCache().GetBuffer(NULL_BUFFER_ID).Handle(), 0, 16};
	}
	buffer_offset = static_cast<uint32_t>(adjustment);
	const vk::DescriptorBufferInfo result {buffer->Handle(), aligned_offset, size + adjustment};
	if (resource.written) {
		context.GetTextureCache().InvalidateMemoryFromGPU(address, size);
	}
	return result;
}

// Reserved and unsupported T# fields must be zero; perf_mod only scales sampler state and the
// mip-stats counter only counts sampling.
static bool IsCanonicalTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	constexpr uint32_t field1_reserved_mask = 1u << 29u;
	constexpr uint32_t field2_reserved_mask = 0xf0003000u;
	const uint32_t     field3_expected = descriptor.DstSelXYZW() |
	                                     (static_cast<uint32_t>(descriptor.BaseLevel()) << 12u) |
	                                     (static_cast<uint32_t>(descriptor.LastLevel()) << 16u) |
	                                     (static_cast<uint32_t>(descriptor.TileMode()) << 20u) |
	                                     (static_cast<uint32_t>(descriptor.Type()) << 28u);
	const uint32_t     field4_expected = descriptor.Depth() | (descriptor.BaseArray5() << 16u);
	const uint32_t     field5_expected = (static_cast<uint32_t>(descriptor.PerfMod5()) << 20u) |
	                                     (uint32_t {descriptor.MipStatsCntEn()} << 25u) |
	                                     (static_cast<uint32_t>(descriptor.MaxMip()) << 4u);
	if ((descriptor.fields[1] & field1_reserved_mask) != 0 ||
	    (descriptor.fields[2] & field2_reserved_mask) != 0 || descriptor.fields[3] != field3_expected) {
		return false;
	}
	if (r128) {
		return descriptor.fields[4] == 0 && descriptor.fields[5] == 0 && descriptor.fields[6] == 0 &&
		       descriptor.fields[7] == 0;
	}
	constexpr uint32_t array_pitch_mask  = 0xfu;
	constexpr uint32_t min_lod_warn_mask = 0xfffu << 8u;
	const uint32_t     field5_ignored =
	    min_lod_warn_mask |
	    (descriptor.Type() != Prospero::ImageType::kColor3D ? array_pitch_mask : 0u);
	return descriptor.fields[4] == field4_expected &&
	       (descriptor.fields[5] & ~field5_ignored) == field5_expected;
}

bool IsSupportedDepthTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	if (!IsCanonicalTextureEncoding(descriptor, r128)) {
		return false;
	}
	if (r128) {
		return true;
	}
	// Bits 0-7 name the mip-stats counter. A clear COMPRESSION_EN disables the metadata and its
	// settings.
	const auto         metadata_control = descriptor.fields[6] & 0x00ffff00u;
	constexpr uint32_t pipe_aligned     = 1u << 19u;
	if (!descriptor.MetaCompress()) {
		return true;
	}
	if (descriptor.MsaaDepth() && !IsMultisampledTexture(descriptor.Type())) {
		return false;
	}
	constexpr uint32_t htile_control = pipe_aligned | 1u << 21u;
	const uint32_t expected_control  = htile_control | (descriptor.MsaaDepth() ? (1u << 10u) : 0u);
	const auto     metadata_addr     = descriptor.MetaAddr() << 8u;
	return metadata_control == expected_control && GuestRange {metadata_addr, 1}.Valid() &&
	       (metadata_addr & 0x7fffu) == 0 &&
	       descriptor.TileMode() == Prospero::TileMode::kDepth;
}

static void ValidateSampledDepthBinding(const ShaderRecompiler::IR::ImageResource& resource,
                                        const ShaderTextureResource& descriptor, const Image& image,
                                        vk::Format view_format, uint64_t size) {
	const bool resource_ok = IsSupportedSampledDepthResource(resource);
	const bool encoding_ok = IsSupportedDepthTextureEncoding(descriptor, resource.r128);
	const bool view_ok =
	    IsSupportedSampledDepthView(image.info.pixel_format, view_format, descriptor.DstSelXYZW());
	if (resource_ok && encoding_ok && view_ok) {
		return;
	}
	const auto descriptor_pitch =
	    TileGetTexturePitch(descriptor.Format(), static_cast<uint32_t>(descriptor.Width5()) + 1u,
	                        descriptor.TileMode());
	EXIT("unsupported sampled depth image: resource=%d encoding=%d view=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d atomic=%d compare=%d "
	     "guest_format=%u swizzle=0x%03x image_format=%d view_format=%d image_layers=%u "
	     "descriptor_type=%u base_array=%u depth=%u descriptor_pitch=%u target_pitch=%u "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, encoding_ok, view_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.read, resource.written, resource.atomic,
	     resource.depth_compare, static_cast<uint32_t>(descriptor.Format()),
	     descriptor.DstSelXYZW(), static_cast<int>(image.info.pixel_format),
	     static_cast<int>(view_format), image.info.resources.layers,
	     static_cast<uint32_t>(descriptor.Type()), descriptor.BaseArray5(), descriptor.Depth(),
	     descriptor_pitch, image.info.pitch, descriptor.Base40(), size, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

static bool IsSupportedStorageTextureDescriptor(const ShaderRecompiler::IR::ImageResource& resource,
                                                const ShaderTextureResource& descriptor) {
	const auto tile              = descriptor.TileMode();
	// The GPU ignores BASE_ARRAY of 1D and 2D textures that are not arrays (measured on RDNA2;
	// PS4 keeps requiring 0).
	const bool single_slice_base_ok =
	    ShaderRecompiler::Decoder::GetGuestIsa() != ShaderRecompiler::Decoder::GuestIsa::Gfx7 ||
	    descriptor.BaseArray5() == 0;
	const bool is_color_1d       = descriptor.Type() == Prospero::ImageType::kColor1D;
	const bool is_color_1d_array = descriptor.Type() == Prospero::ImageType::kColor1DArray;
	const bool valid_1d_slice =
	    (is_color_1d && descriptor.Depth() == 0 && single_slice_base_ok) ||
	    (is_color_1d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_1d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1D &&
	                   descriptor.Height5() == 0 && valid_1d_slice;
	const bool is_1d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1DArray &&
	    is_color_1d_array && descriptor.Height5() == 0 &&
	    descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_color_2d       = descriptor.Type() == Prospero::ImageType::kColor2D;
	const bool is_color_2d_array = descriptor.Type() == Prospero::ImageType::kColor2DArray;
	const bool valid_2d_slice =
	    (is_color_2d && descriptor.Depth() == 0 && single_slice_base_ok) ||
	    (is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_2d =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2D && valid_2d_slice;
	// Storage cube coordinates address individual faces, including partial cube views.
	const bool is_cube = resource.cube && descriptor.Type() == Prospero::ImageType::kCube &&
	                     descriptor.Width5() == descriptor.Height5() &&
	                     descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_2d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray &&
	    ((!resource.cube && is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth()) ||
	     is_cube);
	const bool is_3d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D &&
	                   descriptor.Type() == Prospero::ImageType::kColor3D &&
	                   descriptor.BaseArray5() == 0;
	TileTextureBlockLayout tile_layout {};
	bool                   supported_tile = false;
	switch (tile) {
		case Prospero::TileMode::kLinear: supported_tile = true; break;
		case Prospero::TileMode::kDepth:
			supported_tile =
			    !resource.read && !Prospero::IsFmaskTextureFormat(descriptor.Format()) &&
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard256B:
			supported_tile =
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard4KB:
		case Prospero::TileMode::kStandard64KB:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, is_3d, tile_layout);
			break;
		case Prospero::TileMode::kDisplayable4KB:
		case Prospero::TileMode::kRenderTarget:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		default: break;
	}
	const auto swizzle = descriptor.DstSelXYZW();
	const bool supported_swizzle =
	    IsValidImageSwizzle(swizzle) &&
	    (swizzle == DstSel(4, 5, 6, 7) || !resource.read || resource.atomic);
	// A 4.8 fixed-point MIN_LOD at or below BASE_LEVEL clamps no level of the view.
	return (is_1d || is_1d_array || is_2d || is_2d_array || is_3d) && supported_tile &&
	       descriptor.BaseLevel() <= descriptor.LastLevel() &&
	       descriptor.MinLod() <= descriptor.BaseLevel() * 256u && supported_swizzle &&
	       descriptor.BCSwizzle() == 0 && !descriptor.MsaaDepth();
}

void ValidateStorageTexture(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, uint64_t size) {
	const auto format        = descriptor.Format();
	const bool resource_ok   = IsSupportedStorageImageResource(resource);
	const bool descriptor_ok = IsSupportedStorageTextureDescriptor(resource, descriptor);
	const bool encoding_ok   = IsCanonicalTextureEncoding(descriptor, resource.r128);
	const bool uint_resource    = resource.numeric_class == Prospero::TextureNumericClass::Uint;
	const bool raw_sint_storage = uint_resource &&
	    ShaderRecompiler::IR::RawSignedStorageFormat(resource, format) != Prospero::BufferFormat::kInvalid;
	const auto numeric_class =
	    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	// Atomics use the R32_UINT (R64_UINT) view every storage atomic gets, whatever the numeric type
	// of the one (two) 32-bit channels: the opcode carries the signedness (a PS4 title's
	// IMAGE_ATOMIC on an R32 SINT volume).
	const bool format_ok =
	    resource.atomic
	        ? uint_resource && ShaderRecompiler::IR::IsSupportedAtomicImageFormat(format, resource.atomic64)
	        : raw_sint_storage || (numeric_class != Prospero::TextureNumericClass::Unsupported &&
	                               numeric_class != Prospero::TextureNumericClass::Sint &&
	                               uint_resource == (numeric_class == Prospero::TextureNumericClass::Uint));
	if (resource_ok && descriptor_ok && encoding_ok && format_ok && size != 0) {
		return;
	}
	EXIT("unsupported storage texture: resource=%d descriptor=%d encoding=%d format=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u atomic=%d compare=%d "
	     "base_level=%u last_level=%u max_mip=%u min_lod=%u base_array=%u bc=%u msaa=%d "
	     "depth_tile_bpe=%u swizzle_ok=%d "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " extent=%ux%ux%u type=%u format=%u tile=%u swizzle=0x%03x read=%d written=%d "
	     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, descriptor_ok, encoding_ok, format_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.atomic, resource.depth_compare,
	     descriptor.BaseLevel(), descriptor.LastLevel(), descriptor.MaxMip(), descriptor.MinLod(),
	     descriptor.BaseArray5(), descriptor.BCSwizzle(), descriptor.MsaaDepth(),
	     Prospero::RenderTargetBytesPerElement(format),
	     IsValidImageSwizzle(descriptor.DstSelXYZW()), descriptor.Base40(), size,
	     static_cast<uint32_t>(descriptor.Width5()) + 1u,
	     static_cast<uint32_t>(descriptor.Height5()) + 1u,
	     static_cast<uint32_t>(descriptor.Depth()) + 1u, static_cast<uint32_t>(descriptor.Type()),
	     static_cast<uint32_t>(format), static_cast<uint32_t>(descriptor.TileMode()),
	     descriptor.DstSelXYZW(), resource.read, resource.written, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

static TextureCache::ImageDesc NullTextureDesc(const ShaderRecompiler::IR::ImageResource& resource,
                                               TextureCache::BindingType                  binding) {
	TextureCache::ImageDesc desc {};
	switch (resource.numeric_class) {
		case Prospero::TextureNumericClass::Float:
			desc.info.guest_format = Prospero::BufferFormat::k32Float;
			break;
		case Prospero::TextureNumericClass::Uint:
			desc.info.guest_format = resource.atomic64 ? Prospero::BufferFormat::k32_32UInt
			                                         : Prospero::BufferFormat::k32UInt;
			break;
		case Prospero::TextureNumericClass::Sint:
			desc.info.guest_format = Prospero::BufferFormat::k32SInt;
			break;
		default: EXIT("null image has unsupported numeric class\n");
	}
	desc.info.pixel_format    = VulkanFormat(desc.info.guest_format);
	desc.info.type            = Prospero::ImageType::kColor2D;
	desc.info.extent          = {1, 1, 1};
	desc.info.resources       = {1, 1};
	desc.info.bytes_per_block = Prospero::NumBytesPerElement(desc.info.guest_format);
	desc.info.samples         = 1;
	desc.info.mip_layout[0]   = {0, 0, 1, 1};
	desc.view_info.format     = resource.atomic64 ? vk::Format::eR64Uint : desc.info.pixel_format;
	desc.view_info.type       = vk::ImageViewType::e2D;
	desc.view_info.aspect     = vk::ImageAspectFlagBits::eColor;
	desc.view_info.usage      = binding == TextureCache::BindingType::Storage
	                                ? vk::ImageUsageFlagBits::eStorage
	                                : vk::ImageUsageFlagBits::eSampled;
	desc.type                 = binding;
	return desc;
}

static ImageViewInfo TextureViewInfo(const ShaderRecompiler::IR::ImageResource& resource,
                                     const ShaderTextureResource& descriptor, vk::Format format,
                                     const SurfaceFormatInfo& surface_format, bool storage,
                                     uint32_t view_levels, uint32_t image_layers) {
	ImageViewInfo view {};
	view.format      = format;
	view.aspect      = vk::ImageAspectFlagBits::eColor;
	view.base_level  = descriptor.BaseLevel();
	view.level_count = view_levels;
	const auto base_lod = view.base_level * 256u;
	const auto last_lod = base_lod + (view_levels - 1u) * 256u;
	const auto min_lod  = std::min<uint32_t>(descriptor.MinLod(), last_lod);
	if (min_lod > base_lod) {
		view.min_lod = min_lod - base_lod;
	}
	view.usage = storage ? vk::ImageUsageFlagBits::eStorage : vk::ImageUsageFlagBits::eSampled;
	view.mapping =
	    storage || resource.conversion_format != Prospero::BufferFormat::kInvalid
	        ? vk::ComponentMapping {}
	        : TextureGetComponentMapping(descriptor.DstSelXYZW(), surface_format.host_to_storage);
	// The shader declares a 1D image 2D when it is a host 2D image (HostFeatures::one_dimensional_as_2d).
	const bool host_1d = !ShaderRecompiler::g_host_features.one_dimensional_as_2d;
	// The GPU ignores BASE_ARRAY of 1D and 2D textures that are not arrays (measured on RDNA2 only,
	// so the PS4 path keeps it).
	const bool single_slice =
	    ShaderRecompiler::Decoder::GetGuestIsa() != ShaderRecompiler::Decoder::GuestIsa::Gfx7 &&
	    (descriptor.Type() == Prospero::ImageType::kColor1D ||
	     descriptor.Type() == Prospero::ImageType::kColor2D);
	const auto base_array = single_slice ? 0u : static_cast<uint32_t>(descriptor.BaseArray5());
	switch (resource.dimension) {
		case ShaderRecompiler::Decoder::ImageDimension::Dim1D:
			view.type       = host_1d ? vk::ImageViewType::e1D : vk::ImageViewType::e2D;
			view.base_layer = base_array;
			if (view.base_layer >= image_layers) {
				EXIT("texture base layer is out of bounds\n");
			}
			view.layer_count = 1;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1DArray:
			view.type       = host_1d ? vk::ImageViewType::e1DArray : vk::ImageViewType::e2DArray;
			view.base_layer = base_array;
			if (view.base_layer >= image_layers) {
				EXIT("texture array base layer is out of bounds\n");
			}
			view.layer_count = image_layers - view.base_layer;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim3D:
			view.type        = vk::ImageViewType::e3D;
			view.base_layer  = 0;
			view.layer_count = 1;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaaArray:
			view.type       = vk::ImageViewType::e2DArray;
			view.base_layer = base_array;
			if (view.base_layer >= image_layers) {
				EXIT("texture array base layer is out of bounds\n");
			}
			view.layer_count = image_layers - view.base_layer;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim2D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa:
			view.type       = vk::ImageViewType::e2D;
			view.base_layer = base_array;
			if (view.base_layer >= image_layers) {
				EXIT("texture base layer is out of bounds\n");
			}
			view.layer_count = 1;
			break;
		default: EXIT("unsupported texture view dimension\n");
	}
	return view;
}

static bool MatchTextureMipView(ImageInfo& info, ImageInfo physical, uint32_t physical_levels,
                                bool metadata, uint32_t view_levels, uint32_t& base_level) {
	physical.resources.levels = physical_levels;
	physical.UpdateSize();
	info.UpdateSize();
	const auto same_mip = [&](uint32_t target, uint32_t source) {
		const auto& left  = physical.mip_layout[target];
		const auto& right = info.mip_layout[source];
		return left.offset == right.offset && left.size == right.size &&
		       left.pitch == right.pitch && left.height == right.height &&
		       left.tail_x == right.tail_x && left.tail_y == right.tail_y &&
		       left.surface_z == right.surface_z &&
		       physical.MipExtent(target) == info.MipExtent(source);
	};
	if (physical.first_tail_level == info.first_tail_level &&
	    physical.tiled_slice_stride == info.tiled_slice_stride &&
	    physical.data.size == info.data.size) {
		bool matches = true;
		for (uint32_t level = 0; level < physical_levels; ++level) {
			matches &= same_mip(level, level);
		}
		if (matches) {
			return true;
		}
	}
	if (metadata ||
	    (info.TransferLayers() > 1 && physical.tiled_slice_stride != info.tiled_slice_stride)) {
		return false;
	}
	// T# addresses the last mip. A view can select the same stored subresources
	// with different mip indices; inaccessible mips need no host representation.
	for (uint32_t base = 0; base + view_levels <= physical_levels; ++base) {
		bool matches = true;
		for (uint32_t i = 0; i < view_levels; ++i) {
			const auto source = base_level + i;
			const auto target = base + i;
			if (!same_mip(target, source) ||
			    (target >= physical.first_tail_level) != (source >= info.first_tail_level)) {
				matches = false;
				break;
			}
		}
		if (matches) {
			info       = std::move(physical);
			base_level = base;
			return true;
		}
	}
	return false;
}

static bool ResolveTextureMipView(ImageInfo& info, uint32_t physical_levels, bool metadata,
                                  uint32_t view_levels, uint32_t& base_level) {
	if (!info.IsTiled()) {
		return false;
	}
	const ImageInfo declared = info;
	if (MatchTextureMipView(info, declared, physical_levels, metadata, view_levels, base_level)) {
		return true;
	}
	if (base_level < physical_levels) {
		return false;
	}
	// A view entirely past MAX_MIP addresses its own chain starting at its base mip (PPSA02110
	// compresses mip 1 through a T# that declares one level).
	ImageInfo  physical = declared;
	const auto mip      = declared.MipExtent(base_level);
	physical.extent     = {mip.width, mip.height, declared.IsVolume() ? mip.depth : 1u};
	return MatchTextureMipView(info, physical, view_levels, metadata, view_levels, base_level);
}

TextureBinding RenderExecutor::ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                                              const ShaderRecompiler::IR::DescriptorValue& value) {
	if (resource.atomic64 && !m_context.GetGraphics().shader_image_int64_atomics_enabled) {
		EXIT("64-bit image atomics require shaderImageInt64Atomics\n");
	}
	auto descriptor = DecodeNativeDescriptor<ShaderTextureResource>(value);
	const bool storage = resource.written;
	if (storage) {
		ValidateStorageImageResource(resource);
	}

	auto& texture_cache = m_context.GetTextureCache();
	// A k8UInt T# that only takes unread atomic ORs binds the null image too (see DropsAtomicUpdates).
	if (descriptor.IsNull() ||
	    (resource.atomic && ShaderRecompiler::IR::DropsAtomicUpdates(resource, descriptor.Format()))) {
		auto       desc = NullTextureDesc(resource, storage ? TextureCache::BindingType::Storage
		                                                    : TextureCache::BindingType::Texture);
		const auto id   = texture_cache.FindImage(desc);
		return {id, nullptr, std::move(desc)};
	}

	const auto address         = descriptor.Base40();
	const auto width           = static_cast<uint32_t>(descriptor.Width5()) + 1u;
	const auto height          = static_cast<uint32_t>(descriptor.Height5()) + 1u;
	const auto base_level      = descriptor.BaseLevel();
	const auto last_level      = descriptor.LastLevel();
	const auto type            = TextureType(descriptor);
	const bool multisampled    = IsMultisampledTexture(type);
	const auto max_mip         = resource.r128 ? last_level : descriptor.MaxMip();
	auto       physical_levels = multisampled ? 1u : static_cast<uint32_t>(max_mip) + 1u;
	// IMAGE_STORE addresses BASE_LEVEL; only IMAGE_STORE_MIP selects other view mips.
	const bool single_storage_mip =
	    storage && resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic;
	auto view_levels = multisampled || single_storage_mip
	                       ? 1u
	                       : static_cast<uint32_t>(last_level - base_level) + 1u;
	auto levels =
	    multisampled ? 1u : std::max(physical_levels, base_level + view_levels);
	const auto tile       = descriptor.TileMode();
	const bool depth_tile = tile == Prospero::TileMode::kDepth;
	const bool msaa_tile  = depth_tile || tile == Prospero::TileMode::kRenderTarget;
	const bool msaa_array = type == Prospero::ImageType::kColor2DMsaaArray;
	if (!multisampled && base_level > last_level) {
		// No valid view: memory that is not a T# (GOW Ragnarok reads one holding floats on a path
		// it does not use). The GPU would not stop for it; bind the null image instead.
		Common::DebugFlags::NoteOnce("CapyPS5-Tex", (static_cast<uint64_t>(descriptor.fields[0]) << 32u) |
		                                                descriptor.fields[3],
		                             "texture with BASE_LEVEL %u > LAST_LEVEL %u bound as null "
		                             "(dwords %08x,%08x,%08x,%08x)",
		                             base_level, last_level, descriptor.fields[0], descriptor.fields[1],
		                             descriptor.fields[2], descriptor.fields[3]);
		auto       desc = NullTextureDesc(resource, storage ? TextureCache::BindingType::Storage
		                                                    : TextureCache::BindingType::Texture);
		const auto id   = texture_cache.FindImage(desc);
		return {id, nullptr, std::move(desc)};
	}
	if (multisampled &&
	    (base_level != 0 || last_level == 0 || last_level > 3 || max_mip != last_level ||
	     !msaa_tile || (descriptor.MsaaDepth() && !depth_tile) ||
	     (!msaa_array && (descriptor.Depth() != 0 || descriptor.BaseArray5() != 0)))) {
		EXIT("unsupported texture mip view: base=%u last=%u levels=%u max=%u type=%u tile=%u "
		     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d "
		     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
		     base_level, last_level, levels, descriptor.MaxMip(),
		     static_cast<uint32_t>(descriptor.Type()), static_cast<uint32_t>(tile),
		     static_cast<uint32_t>(resource.resource_class),
		     static_cast<uint32_t>(resource.numeric_class),
		     static_cast<uint32_t>(resource.dimension), static_cast<uint32_t>(resource.mip_mode),
		     resource.read, resource.written, descriptor.fields[0], descriptor.fields[1],
		     descriptor.fields[2], descriptor.fields[3], descriptor.fields[4], descriptor.fields[5],
		     descriptor.fields[6], descriptor.fields[7]);
	}
	const auto samples = multisampled ? 1u << last_level : 1u;
	const auto depth          = static_cast<uint32_t>(descriptor.Depth()) + 1u;
	const auto format         = ShaderRecompiler::IR::ReadsDepthBits(resource)
	                                ? Prospero::BufferFormat::k16UNorm
	                                : descriptor.Format();
	const auto surface_format = TextureGetSurfaceFormatInfo(format);
	const bool sampled_numeric_class =
	    storage || resource.numeric_class ==
	                   Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	if (!storage && resource.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled &&
	    !sampled_numeric_class) {
		EXIT("sampled image numeric class mismatch: numeric=%u format=%u addr=0x%016" PRIx64 "\n",
		     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(format), address);
	}

	const bool    volume       = type == Prospero::ImageType::kColor3D;
	const bool    layered      = type == Prospero::ImageType::kColor1DArray ||
	                             type == Prospero::ImageType::kColor2DArray ||
	                             type == Prospero::ImageType::kColor2DMsaaArray;
	auto          image_layers = layered ? depth : 1u;
	// A cube holds six faces even when DEPTH, its last face slice, ends before them (Teardown's
	// sky cube has DEPTH 0).
	if (descriptor.Type() == Prospero::ImageType::kCube) {
		image_layers = std::max(image_layers, 6u);
	}
	auto          view_base    = static_cast<uint32_t>(base_level);
	auto pixel_format = surface_format.vk_format;
	// Vulkan guarantees depth formats only for 2D images (Adreno rejects 1D depth), so 3D textures
	// (and 1D textures hosted as 1D images) sampled with a compare keep their color format.
	if (resource.depth_compare && TextureBaseType(type) == Prospero::ImageType::kColor2D) {
		if (const auto* depth_format = FindGuestDepthFormatPolicy(format)) {
			pixel_format = depth_format->depth_attachment_format;
		}
	}
	const auto raw_sint_format = ShaderRecompiler::IR::RawSignedStorageFormat(resource, format);
	const auto storage_view_format = resource.atomic64 ? vk::Format::eR64Uint
	                                 : storage && resource.atomic ? vk::Format::eR32Uint
	                                 : raw_sint_format != Prospero::BufferFormat::kInvalid
	                                     ? VulkanFormat(raw_sint_format)
	                                     : SrgbStorageViewFormat(pixel_format);
	const auto view_format         = storage && storage_view_format != vk::Format::eUndefined
	                                     ? storage_view_format
	                                     : pixel_format;
	const auto block_bytes         = Prospero::BlockCompressedBytesPerBlock(format);
	TextureCache::ImageDesc desc {};
	desc.info.data         = {address, 0};
	desc.info.pixel_format = pixel_format;
	desc.info.guest_format = format;
	desc.info.type         = TextureBaseType(type);
	desc.info.extent       = {width, height, volume ? depth : 1u};
	desc.info.resources    = {levels, image_layers};
	desc.info.bytes_per_block =
	    block_bytes != 0 ? block_bytes : Prospero::NumBytesPerElement(format);
	desc.info.samples   = samples;
	desc.info.tile_mode = tile;
	static Common::DebugFlags::CachedValue trace_avplayer("debug.capy.avplayer_tex", 0);
	if (trace_avplayer.Get() != 0) {
		const auto count = std::min<uint32_t>(
		    Common::DebugFlags::g_avplayer_video_count.load(std::memory_order_acquire),
		    Common::DebugFlags::g_avplayer_video_addresses.size());
		for (uint32_t i = 0; i < count; i++) {
			const auto start = Common::DebugFlags::g_avplayer_video_addresses[i].load(
			    std::memory_order_acquire);
			const auto size = Common::DebugFlags::g_avplayer_video_sizes[i].load(
			    std::memory_order_relaxed);
			if (start != 0 && address >= start && address - start < size) {
				#if defined(__ANDROID__)
				static std::atomic_uint logged {0};
				if (logged.fetch_add(1, std::memory_order_relaxed) < 100) {
					__android_log_print(ANDROID_LOG_WARN, "CapyPS5-AvTex",
					                    "buffer=%u offset=0x%llx image=0x%llx fmt=%u %ux%u "
					                    "pitch=%u tile=0x%x vkfmt=%d",
					                    i, static_cast<unsigned long long>(address - start),
					                    static_cast<unsigned long long>(address),
					                    static_cast<uint32_t>(format), width, height,
					                    TileGetTexturePitch(format, width, tile),
					                    static_cast<uint32_t>(tile), static_cast<int>(pixel_format));
				}
				#endif
				break;
			}
		}
	}
	Common::DebugFlags::FrameTrace(
	    "  tex addr=0x%llx fmt=%u %ux%ux%u levels=%u/%u layers=%u tile=0x%x read=%d written=%d",
	    static_cast<unsigned long long>(address), static_cast<uint32_t>(format), width, height, depth,
	    view_levels, levels, image_layers, static_cast<uint32_t>(tile), resource.read ? 1 : 0,
	    resource.written ? 1 : 0);
	if (tile == Prospero::TileMode::kDisplayable4KB) {
		Common::DebugFlags::NoteOnce("CapyPS5-Tile", address,
		    "texture tile=0x16 addr=0x%llx fmt=%u %ux%ux%u levels=%u layers=%u read=%d written=%d",
		    static_cast<unsigned long long>(address), static_cast<uint32_t>(format), width, height,
		    depth, levels, image_layers, resource.read ? 1 : 0, resource.written ? 1 : 0);
	}
	if (levels > physical_levels) {
		if (!ResolveTextureMipView(desc.info, physical_levels,
		                           !resource.r128 && descriptor.MetaCompress(), view_levels,
		                           view_base)) {
			// The layout stores no mip past MAX_MIP here, so a view starting in the chain ends at
			// MAX_MIP; dynamic-mip shaders still count mips up to LAST_LEVEL.
			if (resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
				EXIT("unsupported texture mip view changes physical layout: base=%u last=%u "
				     "max=%u extent=%ux%ux%u tile=%u\n",
				     base_level, last_level, max_mip, width, height, depth,
				     static_cast<uint32_t>(tile));
			}
			if (base_level < physical_levels) {
				view_levels                = physical_levels - base_level;
				desc.info.resources.levels = physical_levels;
			} else {
				// A view past MAX_MIP whose address is the chain start (Astro Bot binds one address
				// with BASE_LEVEL 1..6 and builds one level more than MAX_MIP declares). Grow the
				// chain only if the guest mapping holds it: reading a level the allocation lacks
				// loses the device.
				const auto extended    = base_level + view_levels;
				auto       grown       = desc.info;
				grown.resources.levels = extended;
				grown.UpdateSize();
				if (m_context.IsMapped(address, grown.data.size)) {
					physical_levels            = extended;
					desc.info.resources.levels = extended;
					Common::DebugFlags::NoteOnce(
					    "CapyPS5-Tex", address ^ 0x6d69707061737400ull,
					    "texture 0x%llx mip view past MAX_MIP (base=%u last=%u max=%u %ux%u tile=%u): "
					    "the mapping holds %u levels",
					    static_cast<unsigned long long>(address), base_level, last_level, max_mip, width,
					    height, static_cast<uint32_t>(tile), extended);
				} else if (storage) {
					// A storage write lands on the level the descriptor selects; the deepest stored
					// mip is another level, so reject the view rather than update it.
					EXIT("unsupported storage texture mip view past MAX_MIP: base=%u last=%u "
					     "max=%u extent=%ux%u tile=%u addr=0x%010" PRIx64 "\n",
					     base_level, last_level, max_mip, width, height,
					     static_cast<uint32_t>(tile), address);
				} else {
					// The span is not mapped: the stored chain ends at MAX_MIP and the view asks for
					// a level the game never allocated. Sample the deepest stored one.
					view_base                  = physical_levels - 1u;
					view_levels                = 1u;
					desc.info.resources.levels = physical_levels;
					Common::DebugFlags::NoteOnce(
					    "CapyPS5-Tex", address ^ 0x6d69707061737401ull,
					    "texture 0x%llx mip view past MAX_MIP (base=%u last=%u max=%u %ux%u tile=%u): "
					    "%llu bytes not mapped, sampling level %u",
					    static_cast<unsigned long long>(address), base_level, last_level, max_mip, width,
					    height, static_cast<uint32_t>(tile),
					    static_cast<unsigned long long>(grown.data.size), physical_levels - 1u);
				}
			}
			desc.info.data.size = 0;
			desc.info.UpdateSize();
		}
	} else {
		desc.info.UpdateSize();
	}
	// PS4 tiled textures are aligned to their gfx7 tiles, not to the gfx10 swizzle block that
	// stands in for them here (small targets sit on 32 KiB boundaries).
	const auto alignment =
	    tile == Prospero::TileMode::kLinear ||
	            ShaderRecompiler::Decoder::GetGuestIsa() == ShaderRecompiler::Decoder::GuestIsa::Gfx7
	        ? 256u
	        : desc.info.tiling.block.block_size;
	// A texture over memory with no mapped byte (stale descriptor on a path the shader does not
	// take) reads nothing on the GPU; bind the null image. The host check keeps a texture whose
	// memory the GPU was never told about (but the guest mapped) out of this path.
	if (desc.info.data.size != 0 && !m_context.IsAnyMapped(address, desc.info.data.size) &&
	    !LibKernel::Memory::IsHostRangeMapped(address & ~uint64_t {0xfff}, 0x1000)) {
		Common::DebugFlags::NoteOnce("CapyPS5-Tex", address ^ 0x756e6d6170ull,
		                             "texture 0x%llx size=%llu has no mapped byte: bound as null",
		                             static_cast<unsigned long long>(address),
		                             static_cast<unsigned long long>(desc.info.data.size));
		auto       null_desc = NullTextureDesc(resource, storage ? TextureCache::BindingType::Storage
		                                                         : TextureCache::BindingType::Texture);
		const auto id        = texture_cache.FindImage(null_desc);
		return {id, nullptr, std::move(null_desc)};
	}
	EXIT_NOT_IMPLEMENTED(desc.info.data.size == 0 || alignment == 0 ||
	                     (address & (static_cast<uint64_t>(alignment) - 1u)) != 0);
	if (storage) {
		ValidateStorageTexture(resource, descriptor, desc.info.data.size);
	}
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth &&
	    !desc.info.IsDepth()) {
		TileSizeAlign metadata_size {};
		(void)TileGetDccSize(width, height, volume ? depth : image_layers,
		                     desc.info.bytes_per_block, physical_levels, tile, metadata_size,
		                     std::countr_zero(samples));
		desc.info.metadata.kind          = ImageMetadataKind::Dcc;
		desc.info.metadata.range         = {descriptor.MetaAddr() << 8u, metadata_size.size};
		desc.info.metadata.dcc_alpha_msb = descriptor.DccAlphaPos();
	}
	if ((descriptor.fields[7] & 0x80000000u) != 0u && (descriptor.fields[7] & 0x1fu) == 8u) {
		// A PS4 linear texture: its rows are as long as the T# says, not as gfx10 would pad them.
		desc.info.gfx7_micro_pitch = ((descriptor.fields[7] >> 5u) & 0x3fffu) + 1u;
		desc.info.gfx7_micro_pow2  = (descriptor.fields[7] & 0x40000000u) != 0u;
		desc.info.gfx7_linear      = true;
		desc.info.data.size        = desc.info.Gfx7MicroSize();
	}
	if ((descriptor.fields[7] & 0x80000000u) != 0u && (descriptor.fields[7] & 0x1fu) == 13u) {
		// A PS4 1D-thin texture (see Gfx7TextureSharpToGfx10).
		desc.info.gfx7_micro_pitch = ((descriptor.fields[7] >> 5u) & 0x3fffu) + 1u;
		desc.info.gfx7_micro_pow2  = (descriptor.fields[7] & 0x40000000u) != 0u;
		desc.info.data.size        = std::max(desc.info.data.size, desc.info.Gfx7MicroSize());
		// A render target in that mode is sampled as what the GPU drew, not from guest memory.
		ImageInfo target {};
		// Only a surface of the same kind: a volume drawn by layers is converted when it is found.
		if (texture_cache.FindTargetInfoAt(address, width, height, &target) &&
		    target.type == desc.info.type && target.resources.layers >= desc.info.resources.layers &&
		    target.resources.levels >= desc.info.resources.levels) {
			desc.info = target;
		}
	}
	if ((descriptor.fields[7] & 0x80000000u) != 0u && (descriptor.fields[7] & 0x1fu) == 19u &&
	    desc.info.IsVolume()) {
		// A PS4 1D-thick volume: 8x8x4 micro tiles in raster order.
		desc.info.gfx7_micro_pitch = ((descriptor.fields[7] >> 5u) & 0x3fffu) + 1u;
		desc.info.gfx7_micro_pow2  = (descriptor.fields[7] & 0x40000000u) != 0u;
		desc.info.gfx7_micro_thick = true;
		desc.info.data.size        = desc.info.Gfx7MicroSize();
	}
	const bool gfx7_guest = ShaderRecompiler::Decoder::GetGuestIsa() == ShaderRecompiler::Decoder::GuestIsa::Gfx7;
	// The mapping check covers the PS4 size of level 0 (padded pitch x height), not the gfx10
	// layout: that one pads the height further and its tail can run past the game's allocation.
	auto guest_size = desc.info.data.size;
	if ((descriptor.fields[7] & 0x80000000u) != 0u) {
		const uint64_t pitch  = ((descriptor.fields[7] >> 5u) & 0x3fffu) + 1u;
		const uint64_t rows   = height;
		const uint64_t slices = uint64_t {desc.info.resources.layers} * desc.info.extent.depth;
		const uint64_t level0 = block_bytes != 0
		                            ? ((pitch + 3u) / 4u) * ((rows + 3u) / 4u) * block_bytes
		                            : pitch * rows * desc.info.bytes_per_block;
		guest_size = std::min<uint64_t>(guest_size, level0 * slices);
	}
	const auto data_end = desc.info.data.address + guest_size;
	if (desc.info.data.size == 0 || guest_size == 0 ||
	    (gfx7_guest && (data_end < desc.info.data.address || data_end > (1ull << 40u) ||
	                    LibKernel::Memory::ClampRangeSize(
	                        LibKernel::Memory::FoldGuestAddress(desc.info.data.address), 1) == 0 ||
	                    LibKernel::Memory::ClampRangeSize(
	                        LibKernel::Memory::FoldGuestAddress(data_end - 1u), 1) == 0))) {
		// A PS4 T# whose layout is empty or whose memory is not mapped (a stale table record):
		// sample nothing.
		Common::DebugFlags::NoteOnce("CapyPS5-Gfx7Tex", address ^ 0x5a45524full,
		                             "texture 0x%llx %ux%u has an empty PS4 layout, bound as null",
		                             static_cast<unsigned long long>(address), width, height);
		auto       null_desc = NullTextureDesc(resource, storage ? TextureCache::BindingType::Storage
		                                                         : TextureCache::BindingType::Texture);
		// The shader was specialized for this T#'s mip count: keep it on the null image.
		null_desc.info.resources.levels   = std::max(resource.mip_count, 1u);
		null_desc.view_info.level_count = std::max(resource.mip_count, 1u);
		if (resource.mip_count > 1u) {
			const uint32_t side       = 1u << std::min(resource.mip_count - 1u, 14u);
			null_desc.info.extent     = {side, side, 1};
		}
		const auto id        = texture_cache.FindImage(null_desc);
		return {id, nullptr, std::move(null_desc)};
	}
	desc.view_info = TextureViewInfo(resource, descriptor, view_format, surface_format, storage,
	                                 view_levels, desc.info.resources.layers);
	desc.view_info.base_level = view_base;
	desc.type = storage ? TextureCache::BindingType::Storage : TextureCache::BindingType::Texture;

	if (Common::DebugFlags::VideoProbeEnabled() && width == 1920 && height == 1080 &&
	    format == Prospero::BufferFormat::k8_8_8_8UNorm) {
		Common::DebugFlags::g_video_probe_size.store(desc.info.data.size, std::memory_order_relaxed);
		const auto previous = Common::DebugFlags::g_video_probe_address.exchange(address);
		if (previous != address) {
			Common::DebugFlags::NoteOnce("CapyPS5-VideoProbe", address,
			    "sample image=0x%llx size=%llu pitch=%u tile=0x%x",
			    static_cast<unsigned long long>(address),
			    static_cast<unsigned long long>(desc.info.data.size), desc.info.pitch,
			    static_cast<uint32_t>(tile));
		}
	}
	if (multisampled) {
		// As for a render target: the host image may need fewer samples than guest memory holds.
		desc.info.guest_samples = samples;
		desc.info.samples       = ImageOps::ResolveHostSampleCount(m_context.GetGraphics(), desc.info);
	}
	auto       id                  = texture_cache.FindImage(desc);
#if defined(__ANDROID__)
	// Save selected sampled textures after their upload, before the draw reads them
	// (`debug.capy.dump_tex_addr` = an address, or (width << 16) | height for the first 8
	// textures of that size, each address and mip count once).
	static Common::DebugFlags::CachedValue dump_tex_addr("debug.capy.dump_tex_addr", 0);
	static std::mutex                         dumped_mutex;
	static std::vector<uint64_t>              dumped;
	const auto requested = static_cast<uint64_t>(dump_tex_addr.Get());
	const auto dump_key  = address ^ (uint64_t {desc.info.resources.levels} << 48u);
	const bool selected  = requested != 0 &&
	                      (address == requested ||
	                       (requested < (1ull << 32u) && requested == ((uint64_t {width} << 16u) | height)));
	bool       dump_now  = false;
	if (selected) {
		std::scoped_lock lock(dumped_mutex);
		if (dumped.size() < 8u && std::find(dumped.begin(), dumped.end(), dump_key) == dumped.end()) {
			dumped.push_back(dump_key);
			dump_now = true;
		}
	}
	if (dump_now) {
		const auto dir = AndroidGetFilesDir() + "/watch";
		Common::File::CreateDirectories(dir);
		const auto path = fmt::format("{}/tex_{:x}_l{}.img", dir, address, desc.info.resources.levels);
		const bool ok = texture_cache.DebugSaveImageLinear(id, path);
		// The guest bytes too, as the game laid them out (tile index and pitch logged below).
		std::vector<uint8_t> raw(desc.info.data.size);
		bool raw_ok = !raw.empty() && LibKernel::Memory::ReadGuestMemory(address, raw.data(), raw.size());
		if (raw_ok) {
			const auto raw_path = fmt::format("{}/tex_{:x}_l{}.raw", dir, address, desc.info.resources.levels);
			auto*      out      = std::fopen(raw_path.c_str(), "wb");
			raw_ok              = out != nullptr && std::fwrite(raw.data(), 1, raw.size(), out) == raw.size();
			if (out != nullptr) {
				std::fclose(out);
			}
		}
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-TexDump",
		                    "addr=0x%llx %ux%u fmt=%u image=%u save=%d path=%s raw=%d size=%llu gfx7 tile=%u "
		                    "pitch=%u levels=%u",
		                    static_cast<unsigned long long>(address), width, height,
		                    static_cast<uint32_t>(format), static_cast<uint32_t>(id.index),
		                    ok ? 1 : 0, path.c_str(), raw_ok ? 1 : 0,
		                    static_cast<unsigned long long>(raw.size()), descriptor.fields[7] & 0x1fu,
		                    ((descriptor.fields[7] >> 5u) & 0x3fffu) + 1u, desc.info.resources.levels);
		const auto& found = texture_cache.GetImage(id);
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-TexDump",
		                    "  image %u: addr=0x%llx size=%llu %ux%u levels=%u target=%d gpu_modified=%d "
		                    "gfx7 linear=%d micro_pitch=%u",
		                    static_cast<uint32_t>(id.index),
		                    static_cast<unsigned long long>(found.info.data.address),
		                    static_cast<unsigned long long>(found.info.data.size), found.info.extent.width,
		                    found.info.extent.height, found.info.resources.levels, found.binding.is_target ? 1 : 0,
		                    found.IsGpuModified() ? 1 : 0, found.info.gfx7_linear ? 1 : 0,
		                    found.info.gfx7_micro_pitch);
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-TexDump", "  overlapping:%s",
		                    texture_cache.DebugDescribeImagesAt(address, desc.info.data.size).c_str());
	}
#endif
	auto*      image               = &texture_cache.GetImage(id);
	const bool stencil_association = static_cast<bool>(image->depth_id);
	if (stencil_association) {
		id    = image->depth_id;
		image = &texture_cache.GetImage(id);
	} else if (image->info.IsDepth()) {
		if (storage) {
			EXIT("depth target cannot be bound as a storage image\n");
		}
		ValidateSampledDepthBinding(resource, descriptor, *image, pixel_format,
		                            desc.info.data.size);
	} else if (storage) {
		ValidateStorageColorView(image->info.pixel_format, view_format, descriptor.DstSelXYZW());
	} else {
		(void)SelectSampledColorView(image->info.pixel_format, pixel_format,
		                             descriptor.DstSelXYZW());
	}
	// The recompiler declares a 2D MSAA T# sampled as 2D a 2D image (ReadsFirstSample): it reads
	// sample 0 (KytyPS5 pull request #2650).
	const bool first_sample =
	    !storage && multisampled &&
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	if (first_sample && (stencil_association || image->info.IsDepth())) {
		EXIT("sample 0 of a multisampled depth or stencil texture is not supported\n");
	}
	TextureBinding binding {id, nullptr, std::move(desc)};
	binding.first_sample = first_sample;
	return binding;
}

static vk::Sampler NativeSampler(RenderContext&                       context,
                                 const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                 uint32_t index,
                                 const ShaderRecompiler::IR::DescriptorValue& value) {
	auto        descriptor = DecodeNativeDescriptor<ShaderSamplerResource>(value);
	const auto& sampler = program.info.samplers[index];
	if (!sampler.depth_compare) {
		descriptor.fields[0] &= ~(0x7u << 12u);
	}
	if (sampler.force_point_filtering) {
		descriptor.SetPointFiltering();
	}
	Common::DebugFlags::FrameTrace("    sampler[%u] mag=%u min=%u mip=%u point=%d int_border=%d", index,
	                               descriptor.XyMagFilter(), descriptor.XyMinFilter(),
	                               descriptor.MipFilter(), sampler.force_point_filtering ? 1 : 0,
	                               sampler.integer_border ? 1 : 0);
	return context.GetSamplerCache().GetSampler(descriptor, sampler.integer_border);
}

static vk::DescriptorBufferInfo NativeUpload(RenderContext&            context,
                                             std::span<const uint32_t> data) {
	EXIT_IF(data.empty());
	auto& command_buffer = context.GetCommandScheduler().Current();
	EXIT_IF(command_buffer.IsInvalid());
	// Guest buffer uploads can fill the shared stream ring before the GPU retires a frame.
	// Keep per-draw descriptors in their own ring so those uploads do not stall every draw.
	// `debug.capy.descriptor_stream 0` restores the shared ring for comparisons.
	static Common::DebugFlags::CachedValue descriptor_stream("debug.capy.descriptor_stream", 1);
	auto& cache = context.GetBufferCache();
	auto& buffer = descriptor_stream.Get() != 0
	                   ? cache.GetDescriptorBuffer()
	                   : cache.GetUtilityBuffer(MemoryUsage::Stream);
	const auto offset = buffer.Copy(data.data(), data.size_bytes(), 256);
	return {buffer.Handle(), offset, data.size_bytes()};
}

void RenderExecutor::BindImage(ImageId id, bool storage) {
	auto& image = m_context.GetTextureCache().GetImage(id);
	if (image.info.data.Empty()) {
		return;
	}
	if (image.binding.is_bound) {
		image.binding.force_general |= image.binding.shader_write != storage;
	}
	image.binding.is_bound = true;
	image.binding.shader_write |= storage;
	m_bound_images.push_back(id);
}

void RenderExecutor::BindRenderTarget(ImageId id) {
	auto& image             = m_context.GetTextureCache().GetImage(id);
	image.binding.is_target = true;
	m_bound_images.push_back(id);
}

void RenderExecutor::ResetBindings() {
	for (const auto id: m_bound_images) {
		if (auto* image = m_context.GetTextureCache().m_slot_images.try_get(id); image != nullptr) {
			image->binding = {};
		}
	}
	m_bound_images.clear();
}

void RenderExecutor::PrepareBindings(const ShaderStageRuntime& runtime,
                                     PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(!runtime);
	const auto& program  = *runtime.program;
	const auto& snapshot = *runtime.resources;
	prepared.runtime = &runtime;
	prepared.gds = {nullptr, 0, VK_WHOLE_SIZE};
	prepared.flattened_srt = {};
	prepared.shader_data_buffer = {};
	prepared.shared_memory = {};
	prepared.images.resize(program.info.images.size());
	prepared.image_sources.resize(program.info.images.size());
	prepared.samplers.clear();
	prepared.shader_data.clear();
	// `debug.capy.resolve_cache 1`: an image resolved from the same resource and descriptor is
	// kept while ResolveCache::Reuse says FindImage would find it again. A frame trace resolves
	// every image so that it logs them.
	auto&      resolve_cache  = m_context.GetResolveCache();
	const bool reuse_resolves = ResolveCache::Enabled() && !Common::DebugFlags::FrameTracing();
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		auto&       image    = prepared.images[i];
		auto&       source   = prepared.image_sources[i];
		const auto& resource = program.info.images[i];
		if (reuse_resolves && source.valid && source.value == snapshot.images[i] &&
		    source.resource == resource && resolve_cache.Reuse(image.image_id, image.desc.stamp)) {
			BindImage(image.image_id, image.desc.type == TextureCache::BindingType::Storage);
			continue;
		}
		auto binding = ResolveTexture(resource, snapshot.images[i]);
		Common::DebugFlags::FrameTrace("    image[%u] class=%u vkfmt=%d dim=%u mips=%u conv=%u swz=%d%d%d%d aspect=0x%x storage=%d", i,
		                               static_cast<uint32_t>(program.info.images[i].numeric_class),
		                               static_cast<int>(binding.desc.view_info.format),
		                               static_cast<uint32_t>(program.info.images[i].dimension),
		                               program.info.images[i].mip_count,
		                               static_cast<uint32_t>(program.info.images[i].conversion_format),
		                               static_cast<int>(binding.desc.view_info.mapping.r),
		                               static_cast<int>(binding.desc.view_info.mapping.g),
		                               static_cast<int>(binding.desc.view_info.mapping.b),
		                               static_cast<int>(binding.desc.view_info.mapping.a),
		                               static_cast<uint32_t>(binding.desc.view_info.aspect),
		                               binding.desc.type == TextureCache::BindingType::Storage ? 1 : 0);
		BindImage(binding.image_id, binding.desc.type == TextureCache::BindingType::Storage);
		binding.mip_views.swap(image.mip_views);
		binding.mip_views.clear();
		image = std::move(binding);
		source.valid = reuse_resolves;
		if (reuse_resolves) {
			source.value    = snapshot.images[i];
			source.resource = resource;
		}
	}
	prepared.samplers.reserve(program.info.samplers.size());
	for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
		prepared.samplers.push_back(NativeSampler(
		    m_context, program, i, snapshot.samplers[program.info.samplers[i].snapshot_index]));
	}
	prepared.shader_data.reserve(program.bindings.ShaderDataDwords());
	for (const auto reg: program.info.user_data_registers) {
		prepared.shader_data.push_back(snapshot.user_data[reg - program.user_data_base]);
	}
	prepared.shader_data.resize(program.bindings.ShaderDataDwords());
	if (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::Gds)] != 0) {
		prepared.gds.buffer = m_context.GetBufferCache().GetGdsBuffer()->Handle();
	}
}

void RenderExecutor::FindBuffers(std::span<PreparedBindings* const> stages) {
	KYTY_PROFILER_FUNCTION();
	auto& cache = m_context.GetBufferCache();
	for (auto* stage: stages) {
		auto& prepared = *stage;
		EXIT_IF(prepared.runtime == nullptr || !*prepared.runtime);
		const auto& program  = *prepared.runtime->program;
		const auto& snapshot = *prepared.runtime->resources;
#if defined(__ANDROID__)
		static std::atomic_uint video_buffer_logs {0};
		if (Common::DebugFlags::VideoProbeEnabled() && video_buffer_logs.load() < 8) {
			bool video_input = false;
			const auto count = std::min<uint32_t>(Common::DebugFlags::g_avplayer_video_count.load(),
			    Common::DebugFlags::g_avplayer_video_addresses.size());
			for (const auto& value: snapshot.buffers) {
				const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(value);
				for (uint32_t i = 0; i < count; i++) {
					const auto start = Common::DebugFlags::g_avplayer_video_addresses[i].load();
					const auto size = Common::DebugFlags::g_avplayer_video_sizes[i].load();
					video_input |= start != 0 && descriptor.Base48() < start + size &&
					    start < descriptor.Base48() + descriptor.GetSize();
				}
			}
			if (video_input && video_buffer_logs.fetch_add(1) < 8) {
				__android_log_print(ANDROID_LOG_WARN, "CapyPS5-VideoProbe",
				    "NV12 shader stage=%u hash=0x%llx", static_cast<uint32_t>(program.stage),
				    static_cast<unsigned long long>(program.shader_hash));
				for (uint32_t i = 0; i < snapshot.buffers.size(); i++) {
					const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[i]);
					__android_log_print(ANDROID_LOG_WARN, "CapyPS5-VideoProbe",
					    "  buffer[%u] addr=0x%llx size=%llu read=%d written=%d", i,
					    static_cast<unsigned long long>(descriptor.Base48()),
					    static_cast<unsigned long long>(descriptor.GetSize()),
					    program.info.buffers[i].read ? 1 : 0, program.info.buffers[i].written ? 1 : 0);
				}
			}
		}
#endif
		const auto& layout = program.bindings;
		prepared.buffer_sources.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
		if (layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)] == 0) {
			continue;
		}
		for (uint32_t resource = 0; resource < program.info.buffers.size(); ++resource) {
			const auto& metadata = program.info.buffers[resource];
			if (metadata.descriptor_index == UINT32_MAX) continue;
			auto& source = prepared.buffer_sources[metadata.descriptor_index];
			const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
			const auto address = descriptor.Base48();
			// `setprop debug.capy.zero_stride_payload 0` binds only NumRecords bytes again for
			// zero-stride OOB_SELECT=2 vector fetches (KytyPS5 fde0b98 semantics, via BufferBindingSize).
			static Common::DebugFlags::CachedValue zero_stride_payload("debug.capy.zero_stride_payload", 1);
			auto size = zero_stride_payload.Get() != 0 ? BufferBindingSize(metadata, descriptor)
			                                           : descriptor.GetSize();
			size = std::min<uint64_t>(size, GuestRange::Available(address));
			if (size == 0) {
				Common::DebugFlags::FrameTrace("    buf[%u] dropped: addr=0x%llx size=%llu records=%u stride=%u",
				                               resource, static_cast<unsigned long long>(address),
				                               static_cast<unsigned long long>(size), descriptor.NumRecords(),
				                               static_cast<uint32_t>(descriptor.Stride()));
				source = {};
				continue;
			}
			const auto& graphics = m_context.GetGraphics();
			const auto limit = uint64_t {graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange} -
			                   (graphics.StorageMinAlignment() - 1);
			size = std::min({size, uint64_t {256} * 1024 * 1024, limit});

			if (descriptor.NumRecords() == UINT32_MAX) {
				if (program.info.buffers[resource].written) {
					// Sentinel write ranges end before tables captured by any bound stage.
					for (const auto* reader: stages) {
						for (const auto [read_address, read_size]: reader->runtime->resources->specialization_reads) {
							if (read_size == 0) continue;
							if (read_address > address) {
								size = std::min(size, read_address - address);
							} else if (address - read_address < read_size) {
								EXIT("scalar resource reads overlap a shader buffer write\n");
							}
						}
					}
				}
			}
			const auto requested = size;
			size = cache.FitWindow(address, Libs::LibKernel::Memory::ClampRangeSize(address, size));
			if (size != requested) {
				Common::DebugFlags::FrameTrace("    buf[%u] clamped: addr=0x%llx size=%llu -> %llu records=%u",
				                               resource, static_cast<unsigned long long>(address),
				                               static_cast<unsigned long long>(requested),
				                               static_cast<unsigned long long>(size), descriptor.NumRecords());
			}
			if (size == 0) {
				source = {};
				continue;
			}
			source = {address, size, cache.FindBuffer(address, size)};
		}
	}
}

void RenderExecutor::RebindBuffers(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(prepared.runtime == nullptr || !*prepared.runtime);
	const auto& program   = *prepared.runtime->program;
	const auto& snapshot  = *prepared.runtime->resources;
	const auto& layout    = program.bindings;
	EXIT_IF(prepared.buffer_sources.size() != layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);

	prepared.buffers.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
	EXIT_IF(prepared.shader_data.size() != layout.ShaderDataDwords());
	std::fill(prepared.shader_data.begin() + layout.memory_offset_dword,
	          prepared.shader_data.end(), 0);
	auto pack_memory_offset = [&](uint32_t index, uint32_t offset) {
		const auto dword = layout.memory_offset_dword + index / 4u;
		const auto shift = (index % 4u) * 8u;
		prepared.shader_data[dword] |= offset << shift;
	};
	for (const auto& resource: program.info.buffers) {
		const auto index = resource.descriptor_index;
		if (index == UINT32_MAX) continue;
		uint32_t buffer_offset = 0;
		prepared.buffers[index] = NativeStorageBuffer(m_context, prepared.buffer_sources[index],
		                                              resource, buffer_offset);
		pack_memory_offset(index, buffer_offset);
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0) {
		prepared.flattened_srt = NativeUpload(m_context, snapshot.flattened_srt);
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::ShaderData)] != 0) {
		prepared.shader_data_buffer = NativeUpload(m_context, prepared.shader_data);
	}
}

void RenderExecutor::RebindImages(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(prepared.runtime == nullptr || !*prepared.runtime);
	const auto& program  = *prepared.runtime->program;
	const auto& snapshot = *prepared.runtime->resources;
	auto&       images   = prepared.images;
	EXIT_IF(images.size() != program.info.images.size());
	auto& texture_cache = m_context.GetTextureCache();
	// Acquire each view before a later overlapping descriptor can replace its image.
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		const auto old_image = texture_cache.m_slot_images.try_get(images[i].image_id);
		if (old_image == nullptr || (!old_image->registered && !old_image->info.data.Empty()) ||
		    old_image->binding.needs_rebind) {
			if (old_image != nullptr) {
				old_image->binding = {};
			}
			images[i] = ResolveTexture(program.info.images[i], snapshot.images[i]);
			BindImage(images[i].image_id,
			          images[i].desc.type == TextureCache::BindingType::Storage);
		}
		auto& binding = images[i];
		binding.mip_views.clear();
		const auto& resource = program.info.images[i];
		if (resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
			EXIT_IF(resource.mip_count == 0u ||
			        resource.mip_count != binding.desc.view_info.level_count);
			binding.mip_views.reserve(resource.mip_count);
			for (uint32_t mip = 0; mip < resource.mip_count; mip++) {
				auto desc = binding.desc;
				desc.view_info.base_level += mip;
				desc.view_info.level_count = 1;
				// The shader selects the mip after applying the guest minimum LOD.
				desc.view_info.min_lod = 0;
				binding.mip_views.push_back(texture_cache.FindTexture(binding.image_id, desc));
			}
			binding.image_view = binding.mip_views.front();
		} else if (binding.first_sample) {
			binding.image_view = texture_cache.FindFirstSampleTexture(binding.image_id, binding.desc);
		} else {
			binding.image_view = texture_cache.FindTexture(binding.image_id, binding.desc);
		}
		auto&      image   = texture_cache.GetImage(binding.image_id);
		const bool storage = binding.desc.type == TextureCache::BindingType::Storage;
		image.usage.storage |= storage;
		image.usage.texture |= !storage;
	}
}

void RenderExecutor::PrepareGraphicsBindings(std::span<PreparedBindings* const> stages,
                                             std::span<RenderColorInfo> colors) {
	bool uses_dma = false;
	FindBuffers(stages);
	for (auto* stage: stages) {
		uses_dma |= stage->runtime->program->info.uses_dma;
	}
	if (uses_dma) {
		m_context.PrepareBda();
	}
	for (auto* stage: stages) {
		RebindImages(*stage);
	}
	auto& cache = m_context.GetTextureCache();
	for (auto& target: colors) {
		EXIT_IF(!target.image_id);
		const auto old_image = cache.m_slot_images.try_get(target.image_id);
		if (old_image == nullptr || (!old_image->registered && !old_image->info.data.Empty()) ||
		    old_image->binding.needs_rebind) {
			if (old_image != nullptr) {
				old_image->binding = {};
			}
			target.desc.view_info.base_level = target.guest_mip_level;
			target.desc.view_info.base_layer = target.guest_array_layer;
			target.image_id = cache.FindImage(target.desc);
			BindRenderTarget(target.image_id);
		}
	}
	// Discovery can read back PS5 metadata and submit the scheduler. Reserve draw buffers only
	// after image identities are final; attachment layout transitions follow buffer alias copies.
	for (auto* stage: stages) {
		RebindBuffers(*stage);
	}
}

void RenderExecutor::CommitBindings(CommandBuffer&                     buffer,
                                    vk::PipelineBindPoint              pipeline_bind_point,
                                    const PipelineCache::Pipeline&     pipeline,
                                    std::span<PreparedBindings* const> prepared_bindings) {
	KYTY_PROFILER_FUNCTION();
	// Off by default: on the stock Adreno driver it sampled the wrong mips (GOW Ragnarok's menu
	// logo came out blurred and blocky); Turnip was fine. `debug.capy.sample_in_general 1` enables it.
	static Common::DebugFlags::CachedValue sample_in_general("debug.capy.sample_in_general", 0);
	auto   vk_buffer        = buffer.Handle();
	size_t image_descriptor_count = 0;
	size_t write_count      = 0;
	ShaderRecompiler::IR::PushData push_data;
	bool                           has_push_data = false;
	constexpr auto                 GraphicsStages =
	    vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eMeshEXT |
	    vk::ShaderStageFlagBits::eTessellationControl |
	    vk::ShaderStageFlagBits::eTessellationEvaluation | vk::ShaderStageFlagBits::eFragment;
	vk::ShaderStageFlags push_stages = pipeline_bind_point == vk::PipelineBindPoint::eGraphics
	                                       ? vk::ShaderStageFlagBits::eFragment
	                                       : vk::ShaderStageFlags {};
	for (const auto* prepared: prepared_bindings) {
		EXIT_IF(prepared == nullptr || prepared->runtime == nullptr || !*prepared->runtime);
		const auto& program = *prepared->runtime->program;
		write_count += std::popcount(program.bindings.descriptor_mask);
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto count = program.bindings.descriptor_counts[index];
			if (index >= ShaderRecompiler::IR::FirstImageBinding &&
			    index <= static_cast<size_t>(BindingKind::Samplers)) {
				image_descriptor_count += count;
			}
		}
		const auto shader_stage = ProgramShaderStage(program);
		push_stages |= shader_stage;
		EXIT_IF((pipeline_bind_point == vk::PipelineBindPoint::eGraphics &&
		         (shader_stage & GraphicsStages) == vk::ShaderStageFlags {}) ||
		        (pipeline_bind_point == vk::PipelineBindPoint::eCompute &&
		         shader_stage != vk::ShaderStageFlagBits::eCompute));
	}
	for (const auto* reader: prepared_bindings) {
		const auto& reads = reader->runtime->resources->specialization_reads;
		if (reads.empty()) continue;
		for (const auto* writer: prepared_bindings) {
			if (writer->runtime->program->has_address_writes) {
				EXIT("scalar resource reads cannot be proven disjoint from shader address writes\n");
			}
		}
		for (const auto [address, size]: reads) {
			for (const auto id: m_bound_images) {
				const auto* image = m_context.GetTextureCache().m_slot_images.try_get(id);
				if (image == nullptr ||
				    (!image->binding.shader_write && !image->binding.is_target)) continue;
				for (const auto written: {image->info.data, image->info.stencil,
				                          image->info.metadata.range}) {
					if (written.size != 0 && ImageRangeOverlaps(address, size,
					                                          written.address, written.size)) {
						// PS4 target sizes are estimated with PS5 layouts and can run past the real
						// surface into the buffer placed right after it.
						if (ShaderRecompiler::Decoder::GetGuestIsa() ==
						    ShaderRecompiler::Decoder::GuestIsa::Gfx7) {
							Common::DebugFlags::NoteOnce(
							    "CapyPS5-Gfx7Tex", 0x4f56000000000000ull | (address & 0xffffffffffffull),
							    "scalar read 0x%llx+0x%llx overlaps image 0x%llx+0x%llx",
							    static_cast<unsigned long long>(address), static_cast<unsigned long long>(size),
							    static_cast<unsigned long long>(written.address),
							    static_cast<unsigned long long>(written.size));
							continue;
						}
						EXIT("scalar resource reads overlap an image or attachment write\n");
					}
				}
			}
			for (const auto* writer: prepared_bindings) {
				const auto& program = *writer->runtime->program;
				for (const auto& resource: program.info.buffers) {
					if (!resource.written || resource.descriptor_index == UINT32_MAX) continue;
					const auto& written = writer->buffer_sources[resource.descriptor_index];
					if (written.size != 0 && ImageRangeOverlaps(address, size,
					                                          written.address, written.size)) {
						// The scalar values were read when the draw was recorded; a write by this
						// draw to the same bytes would not be seen. Little Nightmares binds a large
						// RW buffer that spans its constants, so warn instead of closing.
						Common::DebugFlags::NoteOnce(
						    "CapyPS5-Shader", address ^ (written.address << 1u),
						    "scalar reads 0x%llx+%llu overlap a shader buffer write 0x%llx+%llu",
						    static_cast<unsigned long long>(address), static_cast<unsigned long long>(size),
						    static_cast<unsigned long long>(written.address),
						    static_cast<unsigned long long>(written.size));
					}
				}
			}
		}
	}
	m_descriptor_images.resize(image_descriptor_count);
	m_descriptor_writes.clear();
	m_descriptor_writes.reserve(write_count);
	size_t image_cursor = 0;
	std::array<vk::DescriptorBufferInfo, 2> address_buffers;

	for (auto* prepared: prepared_bindings) {
		const auto& program       = *prepared->runtime->program;
		auto&       descriptors   = *prepared;
		const auto  shader_stage  = ProgramShaderStage(program);
		const auto  shader_stages = ShaderPipelineStages(shader_stage);
		if (descriptors.gds.buffer != nullptr) {
			buffer.EndRendering();
			const auto barrier = MakeGdsDependency(descriptors.gds.buffer);
			vk_buffer.pipelineBarrier(
			    vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer |
			        vk::PipelineStageFlagBits::eAllGraphics |
			        vk::PipelineStageFlagBits::eComputeShader,
			    shader_stages, vk::DependencyFlags {}, 0, nullptr, 1, &barrier, 0, nullptr);
		}

		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			auto& image   = m_context.GetTextureCache().GetImage(descriptors.images[i].image_id);
			auto& binding = descriptors.images[i];
			const auto&                 view = binding.desc.view_info;
			const ImageSubresourceRange range {view.base_level, view.level_count, view.base_layer,
			                                   view.layer_count};
			const bool storage = binding.desc.type == TextureCache::BindingType::Storage;
			if (image.info.data.Empty()) {
				image.Transit(vk::ImageLayout::eGeneral,
				              storage ? vk::AccessFlagBits2::eShaderRead |
				                            vk::AccessFlagBits2::eShaderWrite
				                      : vk::AccessFlagBits2::eShaderRead,
				              range, vk_buffer);
			} else if (image.binding.is_target) {
				const auto layout = image.binding.attachment_layout;
				EXIT_IF(layout == vk::ImageLayout::eUndefined);
				if (image.info.IsDepth()) {
					const auto host_view =
					    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
					EXIT_IF(storage || host_view == image.views.end());
					const auto aspect = host_view->info.aspect;
					if (aspect & ~DepthReadableAspects(layout)) {
						EXIT("sampling a writable depth/stencil attachment aspect\n");
					}
				}
				image.Transit(layout,
				              image.binding.attachment_access | vk::AccessFlagBits2::eShaderRead |
				                  (image.binding.shader_write ? vk::AccessFlagBits2::eShaderWrite
				                                              : vk::AccessFlags2 {}),
				              {}, vk_buffer);
			} else if (image.binding.force_general && !image.info.IsDepth()) {
				const vk::AccessFlags2 storage_access = image.binding.shader_write
				                                            ? vk::AccessFlagBits2::eShaderWrite
				                                            : vk::AccessFlags2 {};
				image.Transit(vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | storage_access, {}, vk_buffer);
			} else if (storage) {
				image.Transit(vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
				              range, vk_buffer);
			} else if (!image.info.IsDepth() && image.backing.state.layout == vk::ImageLayout::eGeneral &&
			           sample_in_general.Get() != 0) {
				// Uploads and compute writes leave color images in GENERAL, which sampling also
				// accepts: switching layout here would end the active render pass for every newly
				// bound texture (`debug.capy.sample_in_general 1`; off by default).
				image.Transit(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead, range, vk_buffer);
			} else {
				image.Transit(image.info.IsDepth() ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
				                                   : vk::ImageLayout::eShaderReadOnlyOptimal,
				              vk::AccessFlagBits2::eShaderRead, range, vk_buffer);
			}
			binding.layout = image.backing.state.layout;
			if (binding.first_sample) {
				// The descriptor holds the sample-0 copy, which keeps its own layout.
				auto& cache = m_context.GetTextureCache();
				if (const auto copy_id = cache.FirstSampleCopy(binding.image_id)) {
					auto& copy = cache.GetImage(copy_id);
					copy.Transit(vk::ImageLayout::eShaderReadOnlyOptimal,
					             vk::AccessFlagBits2::eShaderRead, {}, vk_buffer);
					binding.layout = copy.backing.state.layout;
				}
			}
		}

		std::array<size_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto kind = static_cast<BindingKind>(index);
			vk::WriteDescriptorSet write {};
			write.dstBinding = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
			write.descriptorType = NativeDescriptorType(kind);
			write.descriptorCount = program.bindings.descriptor_counts[index];
			const auto image_start = image_cursor;
			if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) !=
			    ShaderRecompiler::IR::ImageResourceClass::None) {
				image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = image_start;
				image_cursor += write.descriptorCount;
			} else {
				switch (kind) {
					case BindingKind::Buffers:
						EXIT_IF(descriptors.buffers.size() != write.descriptorCount);
						for (const auto& view: descriptors.buffers) {
							EXIT_IF(view.buffer == nullptr);
						}
						write.pBufferInfo = descriptors.buffers.data();
						break;
					case BindingKind::BdaPagetable:
					case BindingKind::FaultBuffer: {
						auto& cache = m_context.GetBufferCache();
						const auto* bda_buffer = kind == BindingKind::BdaPagetable
						                             ? cache.GetBdaPageTableBuffer()
						                             : cache.GetFaultBuffer();
						auto& view = address_buffers[kind == BindingKind::FaultBuffer];
						view = {bda_buffer->Handle(), 0, bda_buffer->Size()};
						write.pBufferInfo = &view;
						break;
					}
					case BindingKind::FlattenedSrt:
					case BindingKind::ShaderData:
					case BindingKind::SharedMemory:
					case BindingKind::Gds: {
						const vk::DescriptorBufferInfo* view = &descriptors.gds;
						if (kind == BindingKind::FlattenedSrt) {
							view = &descriptors.flattened_srt;
						} else if (kind == BindingKind::ShaderData) {
							view = &descriptors.shader_data_buffer;
						} else if (kind == BindingKind::SharedMemory) {
							view = &descriptors.shared_memory;
						}
						EXIT_IF(view->buffer == nullptr);
						write.pBufferInfo = view;
						break;
					}
					case BindingKind::Samplers:
						for (const auto sampler: descriptors.samplers) {
							EXIT_IF(sampler == nullptr);
							m_descriptor_images[image_cursor++] = {sampler, nullptr, vk::ImageLayout::eUndefined};
						}
						break;
					case BindingKind::Count: EXIT("invalid descriptor binding kind");
				}
			}
			if (image_cursor != image_start) {
				write.pImageInfo = m_descriptor_images.data() + image_start;
			}
			m_descriptor_writes.push_back(write);
		}
		for (uint32_t i = 0; i < program.info.images.size(); ++i) {
			const auto& resource = program.info.images[i];
			const auto& texture = descriptors.images[i];
			EXIT_IF(resource.mip_count != (texture.mip_views.empty() ? 1u : texture.mip_views.size()));
			const auto kind = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
			const auto start = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] +
			                   resource.descriptor_index;
			for (uint32_t mip = 0; mip < resource.mip_count; ++mip) {
				m_descriptor_images[start + mip] = MakeImageInfo(texture, mip);
			}
		}

		const auto shader_data_dwords = program.bindings.ShaderDataDwords();
		EXIT_IF(prepared->shader_data.size() != shader_data_dwords);
		if (program.bindings.UsesPushData()) {
			std::ranges::copy(prepared->shader_data,
			                  push_data.dwords.begin() + program.bindings.push_data_start_dword);
			has_push_data = true;
		}
	}

	push_data.dwords[ShaderRecompiler::IR::PushData::ScaledMaskDword]      = m_scaled_push[0];
	push_data.dwords[ShaderRecompiler::IR::PushData::PixelScaledMaskDword] = m_scaled_push[1];
	if (pipeline_bind_point == vk::PipelineBindPoint::eCompute) {
		push_stages = vk::ShaderStageFlagBits::eCompute;
	}
	if (has_push_data) {
		vk_buffer.pushConstants(pipeline.pipeline_layout, push_stages, 0, sizeof(push_data),
		                        push_data.dwords.data());
	} else if (push_stages) {
		vk_buffer.pushConstants(
		    pipeline.pipeline_layout, push_stages,
		    ShaderRecompiler::IR::PushData::ScaledMaskDword * sizeof(uint32_t), 2u * sizeof(uint32_t),
		    push_data.dwords.data() + ShaderRecompiler::IR::PushData::ScaledMaskDword);
	}
	m_scaled_push = {};

	if (!m_descriptor_writes.empty()) {
		EXIT_IF(pipeline.descriptor_set_layout == nullptr);
		if (pipeline.uses_push_descriptors) {
			vk_buffer.pushDescriptorSetKHR(pipeline_bind_point, pipeline.pipeline_layout, 0,
			                               static_cast<uint32_t>(m_descriptor_writes.size()),
			                               m_descriptor_writes.data());
		} else {
			const auto set = m_context.GetDescriptorHeap().Commit(pipeline.descriptor_set_layout);
			for (auto& write: m_descriptor_writes) {
				write.dstSet = set;
			}
			m_context.GetGraphics().device.updateDescriptorSets(
			    static_cast<uint32_t>(m_descriptor_writes.size()), m_descriptor_writes.data(), 0,
			    nullptr);
			vk_buffer.bindDescriptorSets(pipeline_bind_point, pipeline.pipeline_layout, 0, 1, &set,
			                             0, nullptr);
		}
	}
}

} // namespace Libs::Graphics
