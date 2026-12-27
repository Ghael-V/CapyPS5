// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/host_gpu/renderer/colorRenderTarget.h"

#include "common/assert.h"
#include "common/debugFlags.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/HostFeatures.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>

namespace Libs::Graphics {

static bool DccAlphaOnMsb(const HW::ColorInfo& info) {
	switch (info.format) {
		case Prospero::ChannelLayout::k10_10_10_2:
		case Prospero::ChannelLayout::k10_10_10_2Float:
		case Prospero::ChannelLayout::k5_5_5_1: return true;
		case Prospero::ChannelLayout::k2_10_10_10:
		case Prospero::ChannelLayout::k1_5_5_5: return false;
		default: break;
	}
	const auto components =
	    Prospero::ResolveRenderTargetFormat(info.format, info.channel_type).components;
	if (components == 1) {
		return info.channel_order != Prospero::ChannelOrder::kStandard;
	}
	return components == 3 || info.channel_order == Prospero::ChannelOrder::kStandard ||
	       info.channel_order == Prospero::ChannelOrder::kAlt;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void RenderExecutor::ResolveRenderColorTarget(CommandBuffer& buffer, RenderColorInfo& r,
                                              uint32_t         render_target_slice_offset,
                                              uint32_t rt_slot, bool ignore_target_mask,
                                              bool exact_format) {
	KYTY_PROFILER_FUNCTION();
	const auto& hw = buffer.GetRegisters();

	const auto& rt      = hw.GetRenderTarget(rt_slot);
	auto        mask    = render_target_mask_slot(hw.GetRenderTargetMask(), rt_slot);
	if (ignore_target_mask && rt.base.addr != 0 && mask == 0) {
		mask = 0x0f;
	}

	r             = {};
	r.target_slot = rt_slot;

	if (rt.base.addr == 0 || mask == 0) {
		if (graphics_debug_dump_enabled()) {
			static std::atomic_uint log_count = 0;
			const auto              log_id    = log_count.fetch_add(1, std::memory_order_relaxed);
			if (log_id < 128) {
				LOGF("RenderColorTarget: no color output slot=%" PRIu32 " base=0x%010" PRIx64
				     " slot_mask=0x%01" PRIx32 " target_mask=0x%08" PRIx32
				     " rt_slice_offset=%" PRIu32 "\n",
				     rt_slot, rt.base.addr, mask, hw.GetRenderTargetMask(),
				     render_target_slice_offset);
			}
		}

		return;
	}
	// Past the mask check the resolve depends only on the registers, the draw's slice offset and
	// exact_format (debug.capy.resolve_cache).
	if (m_context.GetResolveCache().FindColor(rt_slot, rt, render_target_slice_offset, exact_format,
	                                          r)) {
		BindRenderTarget(r.image_id);
		return;
	}
	const auto samples = render_sample_count(rt.attrib.num_fragments);
	if (samples == 0 || rt.attrib.num_samples < rt.attrib.num_fragments) {
		EXIT("unsupported render-target sample configuration: samples=%u fragments=%u\n",
		     rt.attrib.num_samples, rt.attrib.num_fragments);
	}
	// EQAA covers a pixel with more samples than the colors it stores. A Vulkan pass has one count
	// for everything, so the host target stores a color per coverage sample, as the depth buffer
	// drawn with it does; guest memory keeps the fragments. When the depth buffer has the lower
	// count too, or a texel has a single color (its texture is not multisampled), the pass uses
	// the fragments and only edge quality is lost.
	auto host_samples = samples;
	if (rt.attrib.num_samples != rt.attrib.num_fragments && samples > 1) {
		const auto& z         = hw.GetDepthRenderTarget();
		const bool  has_depth = z.z_info.format != Prospero::DepthFormat::kInvalid;
		if (!has_depth || z.z_info.num_samples != rt.attrib.num_fragments) {
			host_samples = render_sample_count(std::min(rt.attrib.num_samples, 3u));
		}
	}
	const uint32_t levels = rt.attrib2.num_mip_levels + 1u;
	static constexpr std::array image_types {Prospero::ImageType::kColor1D,
	                                         Prospero::ImageType::kColor2D,
	                                         Prospero::ImageType::kColor3D};
	if (rt.attrib3.dimension >= image_types.size()) {
		EXIT("unsupported render-target dimension: %u\n", rt.attrib3.dimension);
	}
	const auto image_type = image_types[rt.attrib3.dimension];
	const bool is_1d      = image_type == Prospero::ImageType::kColor1D;
	const bool volume     = image_type == Prospero::ImageType::kColor3D;
	if (is_1d && rt.attrib2.height != 0) {
		EXIT("1D render target has nonzero height: %u\n", rt.attrib2.height);
	}
	if (!volume && rt.attrib3.depth != 0) {
		EXIT("non-3D render target has nonzero depth: %u\n", rt.attrib3.depth);
	}
	if (is_1d && samples != 1) {
		EXIT("multisampled 1D render targets are unsupported\n");
	}
	if (volume && samples != 1) {
		EXIT("multisampled 3D render targets are unsupported\n");
	}
	const uint32_t depth = volume ? rt.attrib3.depth + 1u : 1u;
	// For volumes, CB_COLOR_VIEW bounds exported slices; ATTRIB3 defines storage depth.
	// The host attachment contains only the selected slices that exist in this mip.
	const uint32_t last_layer = volume
	                                ? std::min(rt.view.last_array_slice_index,
	                                           std::max(depth >> rt.view.current_mip_level, 1u) - 1u)
	                                : rt.view.last_array_slice_index;
	const auto view = ResolveTargetViewInfo(
	    rt.view.base_array_slice_index, last_layer, render_target_slice_offset);
	switch (view.type) {
		case TargetViewType::Image2D:
		case TargetViewType::Image2DArray: break;
		case TargetViewType::Unsupported:
			EXIT("invalid render-target view: base=%u last=%u draw_offset=%u\n",
			     rt.view.base_array_slice_index, rt.view.last_array_slice_index,
			     render_target_slice_offset);
	}
	if (graphics_debug_dump_enabled()) {
		static std::atomic_uint log_count = 0;
		const auto              log_id    = log_count.fetch_add(1, std::memory_order_relaxed);
		if (log_id < 128) {
			LOGF("RenderColorTarget: inspect slot=%" PRIu32 " base=0x%010" PRIx64
			     " mask=0x%01" PRIx32 " attrib2_width=%" PRIu32 " attrib2_height=%" PRIu32
			     " attrib3_tile=0x%08" PRIx32 " attrib3_dim=0x%08" PRIx32 " fmt=0x%08" PRIx32
			     " nfmt=0x%08" PRIx32 " order=0x%08" PRIx32 "\n",
			     rt_slot, rt.base.addr, mask, rt.attrib2.width, rt.attrib2.height,
			     static_cast<uint32_t>(rt.attrib3.tile_mode), rt.attrib3.dimension,
			     static_cast<uint32_t>(rt.info.format), static_cast<uint32_t>(rt.info.channel_type),
			     static_cast<uint32_t>(rt.info.channel_order));
		}
	}

	const bool tile         = !RenderIsColorTileModeLinear(rt.attrib3.tile_mode);
	const bool depth_tile   = rt.attrib3.tile_mode == Prospero::TileMode::kDepth;
	bool       texture_tile = false;
	switch (rt.attrib3.tile_mode) {
		case Prospero::TileMode::kStandard256B:
		case Prospero::TileMode::kStandard4KB:
		case Prospero::TileMode::kStandard64KB:
		case Prospero::TileMode::kDepth:
		case Prospero::TileMode::kDisplayable4KB: texture_tile = true; break;
		case Prospero::TileMode::kLinear:
		case Prospero::TileMode::kRenderTarget: break;
		default: EXIT("unknown tile mode: %u\n", static_cast<uint32_t>(rt.attrib3.tile_mode));
	}
	if (samples > 1 && (!tile || levels != 1)) {
		EXIT("multisampled render targets require a single-mip tiled surface\n");
	}
	if (texture_tile && samples != 1) {
		EXIT("texture-tiled color render targets do not support multisampling\n");
	}
	if (volume && !tile) {
		EXIT("linear 3D render targets are unsupported\n");
	}

	const uint32_t width  = rt.attrib2.width + 1;
	const uint32_t height = rt.attrib2.height + 1;
	const auto target_format =
	    TextureGetRenderTargetFormat(rt.info.format, rt.info.channel_type, rt.info.channel_order);
	// A surface with one stored level starts every MIP_LEVEL at the base address, so a level with
	// mip 0's padded pitch aliases mip 0's top-left texels.
	uint32_t mip = rt.view.current_mip_level;
	if (mip != 0 && levels == 1 && samples == 1 && !volume &&
	    TileGetTexturePitch(target_format.guest_format, std::max(width >> mip, 1u),
	                        rt.attrib3.tile_mode) ==
	        TileGetTexturePitch(target_format.guest_format, width, rt.attrib3.tile_mode)) {
		mip = 0;
	}
	if (mip >= levels) {
		EXIT("unsupported render-target mip range: current=%u levels=%u\n",
		     rt.view.current_mip_level, levels);
	}
	const auto bytes_per_element = target_format.bytes_per_element;
	if (bytes_per_element == 0) {
		EXIT("render-target format has no valid element size\n");
	}
	const auto transfer_format = ImageOps::RenderTargetTransferFormat(bytes_per_element);
	TileTextureBlockLayout texture_tile_layout {};
	// CMASK and FMASK addresses matter only with fast clears or FMASK compression, both refused
	// below: drivers point them at the surface itself when those are off, so they are not checked.
	if (texture_tile &&
	    (!TileGetTextureBlockLayout(transfer_format, rt.attrib3.tile_mode, volume,
	                                texture_tile_layout) ||
	     (rt.base.addr & (texture_tile_layout.block.block_size - 1u)) != 0 ||
	     rt.info.fmask_compression_enable || rt.info.fmask_data_compression_disable ||
	     rt.info.fmask_one_frag_mode || rt.info.cmask_fast_clear_enable ||
	     rt.info.dcc_compression_enable || rt.dcc_addr.addr != 0 ||
	     rt.dcc.data_write_on_dcc_clear_to_reg)) {
		EXIT("unsupported texture-tiled render target: addr=0x%016" PRIx64 " tile=%u"
		     " dimension=%u depth=%u levels=%u layer=%u/%u samples=%u fragments=%u bpe=%u"
		     " cmask=0x%016" PRIx64 " fmask=0x%016" PRIx64 " dcc=0x%016" PRIx64 "\n",
		     rt.base.addr, static_cast<uint32_t>(rt.attrib3.tile_mode), rt.attrib3.dimension,
		     rt.attrib3.depth, levels, view.base_layer, view.image_layers, rt.attrib.num_samples,
		     rt.attrib.num_fragments, bytes_per_element, rt.cmask.addr, rt.fmask.addr,
		     rt.dcc_addr.addr);
	}
	if (depth_tile && (is_1d || volume || view.base_layer != 0 || view.image_layers != 1)) {
		EXIT("unsupported depth-tiled color render-target view: dimension=%u depth=%u"
		     " layer=%u/%u\n",
		     rt.attrib3.dimension, rt.attrib3.depth, view.base_layer, view.image_layers);
	}
	auto& desc = r.desc;
	desc.type              = TextureCache::BindingType::RenderTarget;
	desc.info.data            = {rt.base.addr, 0};
	desc.info.pixel_format = target_format.format;
	desc.info.guest_format = target_format.guest_format;
	// 1D targets are 2D images one texel high (HostFeatures::one_dimensional_as_2d).
	const bool host_1d     = is_1d && !ShaderRecompiler::g_host_features.one_dimensional_as_2d;
	desc.info.type         = is_1d && !host_1d ? Prospero::ImageType::kColor2D : image_type;
	desc.info.extent       = {width, height, depth};
	desc.info.resources       = {levels, volume ? 1u : view.image_layers};
	desc.info.bytes_per_block = bytes_per_element;
	desc.info.samples         = samples;
	desc.info.tile_mode       = rt.attrib3.tile_mode;
	if (rt.attrib3.tile_mode == Prospero::TileMode::kDisplayable4KB) {
		Common::DebugFlags::NoteOnce("CapyPS5-Tile", rt.base.addr | 1u,
		    "render target tile=0x16 addr=0x%llx fmt=%u %ux%u levels=%u bpe=%u",
		    static_cast<unsigned long long>(rt.base.addr), static_cast<uint32_t>(desc.info.guest_format),
		    width, height, levels, bytes_per_element);
	}
	if (!volume && rt.attrib3.tile_mode == Prospero::TileMode::kRenderTarget &&
	    levels > std::bit_width(std::max(width, height))) {
		EXIT("unsupported render-target mip count\n");
	}
	desc.info.UpdateSize();
	if (rt.attrib2.gfx7_pitch != 0u && rt.attrib2.gfx7_height != 0u && levels == 1u && samples == 1u) {
		desc.info.gfx7_guest_size = uint64_t {rt.attrib2.gfx7_pitch} * rt.attrib2.gfx7_height *
		                            bytes_per_element * desc.info.resources.layers;
	}
	if (!desc.info.data.Valid()) {
		EXIT("render-target backing range is invalid\n");
	}
	// Unity titles request 8x MSAA that many host GPUs cannot do for every format; clamp to
	// the best supported sample count instead of dying in the image-format check. The guest
	// layout above keeps the game's own fragment count.
	desc.info.guest_samples = samples;
	desc.info.samples       = host_samples;
	desc.info.samples       = ImageOps::ResolveHostSampleCount(buffer.GetGraphics(), desc.info);
	if (desc.info.samples != samples || rt.attrib.num_samples != rt.attrib.num_fragments) {
		Common::DebugFlags::NoteOnce("CapyPS5-Msaa", rt.base.addr,
		    "color target %ux%u: %u samples, %u fragments; host uses %u",
		    width, height, 1u << rt.attrib.num_samples, samples, desc.info.samples);
	}
	const bool has_dcc        = rt.info.dcc_compression_enable && rt.dcc_addr.addr != 0;
	const bool has_cmask      = !rt.info.dcc_compression_enable && rt.info.cmask_fast_clear_enable &&
	                            rt.cmask.addr != 0 && samples == 1 &&
	                            !rt.info.fmask_compression_enable &&
	                            !rt.attrib3.write_vrs_rate_hint_to_cmask;
	if (has_dcc || has_cmask) {
		TileSizeAlign metadata_size {};
		const auto layers = volume ? depth : view.image_layers;
		if (has_dcc) {
			(void)TileGetDccSize(width, height, layers, bytes_per_element, levels,
			                     rt.attrib3.tile_mode, metadata_size, rt.attrib.num_fragments);
			desc.info.metadata.dcc_alpha_msb = DccAlphaOnMsb(rt.info);
		} else if (ShaderRecompiler::Decoder::GetGuestIsa() ==
		               ShaderRecompiler::Decoder::GuestIsa::Gfx7 &&
		           rt.cmask.gfx7_slice_blocks != 0) {
			// PS4: CB_COLOR_CMASK_SLICE gives the slice size in 128-byte (128x128-pixel) blocks.
			metadata_size.size  = uint64_t {rt.cmask.gfx7_slice_blocks} * 128u * layers;
			metadata_size.align = 256;
		} else {
			(void)TileGetCmaskSize(width, height, layers, levels, metadata_size);
		}
		// DCC owns the clear when both planes are enabled; single-sample CMASK stays expanded.
		desc.info.metadata.kind = has_dcc ? ImageMetadataKind::Dcc : ImageMetadataKind::Cmask;
		desc.info.metadata.range = {has_dcc ? rt.dcc_addr.addr : rt.cmask.addr, metadata_size.size};
		desc.info.metadata.clear_word           = rt.clear_word0.word0;
		desc.info.metadata.clear_word_high      = rt.clear_word1.word1;
		desc.info.metadata.clear_register_valid = true;
	}
	desc.view_info.format = target_format.format;
	if (host_1d) {
		desc.view_info.type =
		    view.layer_count == 1 ? vk::ImageViewType::e1D : vk::ImageViewType::e1DArray;
	} else {
		desc.view_info.type =
		    view.layer_count == 1 ? vk::ImageViewType::e2D : vk::ImageViewType::e2DArray;
	}
	desc.view_info.aspect      = vk::ImageAspectFlagBits::eColor;
	desc.view_info.base_level  = mip;
	desc.view_info.level_count = 1;
	desc.view_info.base_layer  = view.base_layer;
	desc.view_info.layer_count = view.layer_count;
	desc.view_info.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	auto& texture_cache        = m_context.GetTextureCache();
	r.guest_mip_level          = mip;
	r.guest_array_layer        = view.base_layer;
	r.image_id                 = texture_cache.FindImage(r.desc, exact_format);
	// The image may exist with another host sample count.
	r.desc.info.samples        = texture_cache.GetImage(r.image_id).backing.samples;
	if (r.desc.info.gfx7_guest_size != 0) {
		// The image may have been created earlier from a texture descriptor.
		texture_cache.GetImage(r.image_id).info.gfx7_guest_size = r.desc.info.gfx7_guest_size;
	}
	r.export_mapping           = target_format.export_mapping;
	BindRenderTarget(r.image_id);
	m_context.GetResolveCache().SetColor(rt_slot, rt, render_target_slice_offset, exact_format, r);
}

} // namespace Libs::Graphics
