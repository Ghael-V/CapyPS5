// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "common/assert.h"
#include "common/debugFlags.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/telemetry.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/dispatchSplit.h"
#include "graphics/host_gpu/renderer/gpuProfiler.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/OrderedCount.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#if defined(__ANDROID__)
#include "android/capyps5_jni.h"
#endif

namespace Libs::Graphics {
static bool FillSourcesDisjoint(std::span<const ShaderRecompiler::IR::DescriptorValue> sources,
                                 GuestRange destination, uint32_t output_buffer = UINT32_MAX) {
	for (uint32_t i = 0; i < sources.size(); ++i) {
		if (i == output_buffer) continue;
		const auto source = DecodeNativeDescriptor<ShaderBufferResource>(sources[i]);
		const auto bytes  = source.GetSize();
		if (source.Base48() < destination.End() && destination.address < source.Base48() + bytes)
			return false;
	}
	return true;
}

bool RenderExecutor::TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
                                                const CommandBuffer&          buffer) {
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	if (resources.buffers.size() != program.info.buffers.size()) {
		EXIT("compute runtime buffer count does not match shader metadata\n");
	}
	// `setprop debug.capy.htile_clear_strict 0` restores the old rule (a dispatch that also writes
	// plain buffers, images or addresses may still become a clear, dropping those writes).
	static Common::DebugFlags::CachedValue htile_clear_strict("debug.capy.htile_clear_strict", 1);
	const bool                             strict = htile_clear_strict.Get() != 0;
	// A whole-surface clear needs no XOR-swizzled tile addresses, and image and address writes
	// reach memory other than metadata.
	if (program.info.has_bitwise_xor ||
	    (strict && (program.has_address_writes ||
	                std::ranges::any_of(program.info.images,
	                                    [](const auto& image) { return image.written; })))) {
		return false;
	}
	auto& cache = buffer.GetContext().GetTextureCache();
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource   = program.info.buffers[i];
		const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		const bool  meta       = cache.IsMeta(descriptor.Base48());
		// Only write-only metadata becomes a clear: metadata that is also read is not proven to be
		// fully overwritten, and writes to other memory must still happen.
		if ((strict && resource.written != meta) || (meta && (!resource.written || resource.read))) {
			return false;
		}
	}

	// Games reuse the memory of HTile ranges for other data, and a cached depth image can outlive
	// that reuse. Only a write of the live HTile range or of whole layers of it is a metadata clear; consuming any
	// other drops the dispatch's real writes (a work queue that is then never reset hangs the
	// GPU, a larger buffer is never filled). PS4 HTile sizes are our own estimate of the base
	// console's layout, so PS4 clears keep the old rule by default.
	// `setprop debug.capy.htile_clear_exact`: 1 PS5 only (default), 2 also PS4, 0 off (any write
	// that starts at an HTile range is a clear, as before).
	static Common::DebugFlags::CachedValue htile_clear_exact("debug.capy.htile_clear_exact", 1);
	const auto                             exact_mode = htile_clear_exact.Get();
	const bool                             exact =
	    exact_mode >= 2 ||
	    (exact_mode == 1 && ShaderRecompiler::Decoder::GetGuestIsa() !=
	                            ShaderRecompiler::Decoder::GuestIsa::Gfx7);
	// The dispatch is skipped only when every range it writes is a clear; otherwise it also runs.
	bool cleared       = false;
	bool only_metadata = true;
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource = program.info.buffers[i];
		if (resource.written) {
			const auto descriptor =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			const auto base = descriptor.Base48();
			// A real clear can also write other layers than the last bound view recorded.
			const auto slices = exact ? cache.MetaWrittenSlices(base, descriptor.GetSize()) : UINT32_MAX;
			if (slices != 0 && cache.ClearMeta(base, slices)) {
				cleared = true;
			} else {
				only_metadata = false;
			}
		}
	}
	return cleared && only_metadata;
}

bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                              uint32_t group_y, uint32_t group_z, uint32_t mode,
                              ShaderBufferResource& resolved_descriptor, uint32_t& resolved_clear,
                              uint64_t& resolved_size) {
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	if (fill.kind != ShaderRecompiler::IR::UniformFillKind::Buffer) {
		return false;
	}
	const auto element_size = fill.words * sizeof(uint32_t);
	const auto descriptor =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
	if (Common::DebugFlags::FrameTracing()) {
		Common::DebugFlags::FrameTrace(
		    "    fill words=%u stride=%u fmt=%u swz=%d idxstride=%u addtid=%d records=%u threads=%u,%u,%u "
		    "gstride=%u groups=%u,%u,%u mode=0x%x dtd=%d",
		    fill.words, descriptor.Stride(), static_cast<uint32_t>(descriptor.Format()),
		    descriptor.SwizzleEnabled() ? 1 : 0, descriptor.IndexStride(), descriptor.AddTid() ? 1 : 0,
		    descriptor.NumRecords(), input.threads_num[0], input.threads_num[1], input.threads_num[2],
		    fill.group_stride[0], group_x, group_y, group_z, mode, input.dispatch_thread_dimensions ? 1 : 0);
	}
	constexpr std::array formats {
	    Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt,
	    Prospero::BufferFormat::k32_32_32UInt, Prospero::BufferFormat::k32_32_32_32UInt};
	if (descriptor.Stride() != element_size || descriptor.Format() != formats[fill.words - 1] ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.Base48() == 0) {
		return false;
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 ||
	    // ORDER_MODE (0x40) only orders wave launches; PS4 dispatches leave it clear.
	    (mode | 0x40u) != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	const uint64_t invocations = input.dispatch_thread_dimensions
	                                 ? group_x
	                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
	// A fill guarded by `index < limit` writes the first min(threads, limit) elements the buffer
	// holds; one without a guard must cover the buffer exactly.
	const bool     limited  = fill.limit != UINT32_MAX;
	const uint64_t elements = limited ? std::min<uint64_t>({invocations, fill.limit, descriptor.NumRecords()})
	                                  : invocations;
	const auto     size     = limited ? elements * element_size : descriptor.GetSize();
	if ((!limited && invocations != descriptor.NumRecords()) || size == 0 || size > UINT32_MAX ||
	    (input.dispatch_thread_dimensions &&
	     (group_x % input.threads_num[0] != 0 || input.dispatch_threads_num[0] != group_x ||
	      input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1))) {
		return false;
	}
	if (!FillSourcesDisjoint(resources.buffers, {descriptor.Base48(), size}, fill.resource))
		return false;
	resolved_descriptor = descriptor;
	resolved_clear      = fill.value;
	resolved_size       = size;
	return true;
}

// Full-screen compute passes written for the guest resolution still ran one thread per guest
// pixel on downscaled images (debug.capy.res_scale), several threads writing each host texel.
// When a dispatch only writes downscaled images and its grid covers them exactly, run the grid
// of the host size instead (IR::ScaledDispatchBit maps IDs back to guest threads). Shaders whose
// threads cooperate (LDS, GDS, cross-lane shuffles, barriers, derivatives) or that write
// buffers keep the full grid. Experimental and off by default: no tested game qualified yet
// (Born of Bread's full-screen passes write buffers); `setprop debug.capy.scaled_dispatch 1`.
static bool DownscaleComputeGrid(const ShaderComputeInputInfo& input, const PreparedBindings& bindings,
                                 TextureCache& cache, uint32_t& group_x, uint32_t& group_y) {
	static Common::DebugFlags::CachedValue enabled("debug.capy.scaled_dispatch", 0);
	const float scale = TextureCache::ResolutionScale();
	if (enabled.Get() == 0 || scale == 1.0f || input.dispatch_thread_dimensions) {
		return false;
	}
	const auto& info = input.stage.program->info;
	if (info.uses_lds || info.uses_gds || info.subgroup_shuffle || info.subgroup_barrier ||
	    info.compute_derivatives || HasShaderBufferWrites(input.stage)) {
		return false;
	}
	bool has_group = false;
	bool has_local = false;
	for (const auto& stage_input: info.inputs) {
		if (stage_input.kind == ShaderRecompiler::IR::StageInputKind::NumWorkgroups) {
			return false;
		}
		has_group |= stage_input.kind == ShaderRecompiler::IR::StageInputKind::WorkgroupId;
		has_local |= stage_input.kind == ShaderRecompiler::IR::StageInputKind::LocalInvocationId;
	}
	if (!has_group || !has_local) {
		return false;
	}
	uint32_t width = 0, height = 0;
	for (uint32_t i = 0; i < info.images.size() && i < bindings.images.size(); i++) {
		if (!info.images[i].written) {
			continue;
		}
		if (i >= ShaderRecompiler::IR::ScaledImageResources) {
			return false;
		}
		if (!bindings.images[i].image_id) {
			return false;
		}
		const auto& image = cache.GetImage(bindings.images[i].image_id);
		if (!image.IsScaled() || image.scale != scale ||
		    bindings.images[i].desc.view_info.base_level != 0) {
			return false;
		}
		const auto& extent = image.info.extent;
		if (width != 0 && (extent.width != width || extent.height != height)) {
			return false;
		}
		width  = extent.width;
		height = extent.height;
	}
	const auto size_x = std::max(input.threads_num[0], 1u);
	const auto size_y = std::max(input.threads_num[1], 1u);
	const auto covers = [](uint64_t threads, uint32_t pixels, uint32_t size) {
		return threads >= pixels && threads < static_cast<uint64_t>(pixels) + size;
	};
	if (width == 0 || !covers(static_cast<uint64_t>(group_x) * size_x, width, size_x) ||
	    !covers(static_cast<uint64_t>(group_y) * size_y, height, size_y)) {
		return false;
	}
	const auto host = [scale](uint32_t pixels, uint32_t size) {
		const auto threads = static_cast<uint32_t>(std::ceil(static_cast<float>(pixels) * scale));
		return std::max((threads + size - 1u) / size, 1u);
	};
	group_x = host(width, size_x);
	group_y = host(height, size_y);
	return true;
}

bool RenderExecutor::TryConsumeComputeImageClear(const ShaderComputeInputInfo& input,
                                                CommandBuffer& command, uint32_t group_x,
                                                uint32_t group_y, uint32_t group_z, uint32_t mode) {
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	auto&       cache     = command.GetContext().GetTextureCache();
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Image) {
		if ((mode | 0x40u) != 0x41u || input.dispatch_thread_dimensions || fill.value > 255 ||
		    input.threads_num[2] != 1)
			return false;
		const auto  descriptor = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[0]);
		const auto& resource   = program.info.images[0];
		if (descriptor.IsNull() || descriptor.Format() != Prospero::BufferFormat::k8UInt ||
		    descriptor.Type() != Prospero::ImageType::kColor2DArray || descriptor.MetaCompress() ||
		    descriptor.WriteCompress() || descriptor.BaseLevel() > descriptor.LastLevel() ||
		    descriptor.BaseLevel() > descriptor.MaxMip() ||
		    descriptor.BaseArray5() > descriptor.Depth() || descriptor.DstSelX() != 4)
			return false;
		const std::array extents {
		    std::max(1u, (descriptor.Width5() + 1u) >> descriptor.BaseLevel()),
		    std::max(1u, (descriptor.Height5() + 1u) >> descriptor.BaseLevel()),
		    descriptor.Depth() - descriptor.BaseArray5() + 1u};
		const std::array groups {group_x, group_y, group_z};
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const uint64_t threads = input.threads_num[axis];
			// Guest image writes outside the descriptor dimensions are discarded. Only the
			// final workgroup may extend beyond the selected image view.
			if (threads == 0 || threads != fill.group_stride[axis] ||
			    groups[axis] != (extents[axis] + threads - 1) / threads ||
			    groups[axis] * threads > UINT32_MAX) return false;
		}
		const auto  binding     = ResolveTexture(resource, resources.images[0]);
		const auto& destination = binding.desc.info.data;
		if (!FillSourcesDisjoint(resources.buffers, destination)) return false;
		std::scoped_lock lock {cache.m_lock};
		const auto&      image = cache.GetImage(binding.image_id);
		const auto&      view  = binding.desc.view_info;
		if (image.backing.format != vk::Format::eD32SfloatS8Uint || image.info.samples != 1 ||
		    image.info.stencil != destination || view.base_level >= image.backing.mip_levels ||
		    view.base_layer >= image.backing.layers || view.layer_count != extents[2] ||
		    view.layer_count > image.backing.layers - view.base_layer ||
		    std::max(1u, image.info.extent.width >> view.base_level) != extents[0] ||
		    std::max(1u, image.info.extent.height >> view.base_level) != extents[1]) return false;
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eStencil, view.base_level,
		                                       1, view.base_layer, view.layer_count};
		vk::ClearValue clear {};
		clear.depthStencil = vk::ClearDepthStencilValue {0.0f, fill.value};
		cache.ClearImage(command, binding.image_id, image.backing.format, range, clear);
		return true;
	}
	ShaderBufferResource descriptor;
	uint32_t             packed_clear = 0;
	uint64_t             size         = 0;
	if (!ResolveComputeBufferFill(input, group_x, group_y, group_z, mode, descriptor, packed_clear,
	                              size)) {
		return false;
	}
	if (!cache.ClearImageFromBuffer(command, descriptor.Base48(), size, packed_clear)) {
		// A plain buffer fill (color metadata keys in UE4) is cheaper on the CPU: running it on
		// the GPU made the next CPU read of those keys wait for the GPU to go idle.
		// `setprop debug.capy.cpu_fill 0` runs these fills on the GPU again.
		static Common::DebugFlags::CachedValue cpu_fill("debug.capy.cpu_fill", 1);
		// UE transient memory aliases the metadata keys with large dead images, which kept these
		// fills on the GPU and made every later metadata read wait for it (Guri, EDF). The fill
		// still runs in command order, so an image only aliasing the range loses nothing it
		// still needs. `setprop debug.capy.cpu_fill_alias 0` keeps such fills on the GPU.
		static Common::DebugFlags::CachedValue cpu_fill_alias("debug.capy.cpu_fill_alias", 1);
		constexpr uint64_t MaxCpuFill = 16ull << 20u;
		auto& buffers = command.GetContext().GetBufferCache();
		if (cpu_fill.Get() == 0 || size > MaxCpuFill ||
		    (cpu_fill_alias.Get() == 0 && cache.HasImagesInRegion(descriptor.Base48(), size)) ||
		    buffers.HasAsyncDownloadIn(descriptor.Base48(), size) ||
		    !buffers.FillMemory(descriptor.Base48(), size, packed_clear)) {
			return false;
		}
		// FillMemory writes through the backing alias, bypassing texture write faults.
		// Invalidate overlapping images explicitly or they retain stale GPU contents.
		// debug.capy.cpu_fill_invalidate=0 restores the old ownership behavior.
		static Common::DebugFlags::CachedValue cpu_fill_invalidate("debug.capy.cpu_fill_invalidate", 1);
		if (cpu_fill_invalidate.Get() != 0) {
			cache.InvalidateMemory(descriptor.Base48(), size);
		}
		Common::DebugFlags::FrameTrace("    -> filled on the CPU");
	} else {
		// The image takes the fill as its clear, but the game may have reused the memory and mean
		// the fill for its new owner (a CMASK over an old image): the bytes are written as well.
		// Larger fills only clear the image, for the time the CPU would need.
		// `debug.capy.fill_cleared_image`: largest size in KiB, 0 never writes them.
		static Common::DebugFlags::CachedValue fill_cleared("debug.capy.fill_cleared_image", 1024);
		const auto limit   = static_cast<uint64_t>(std::max<int64_t>(fill_cleared.Get(), 0)) << 10u;
		auto&      buffers = command.GetContext().GetBufferCache();
		if (size <= limit && !buffers.HasAsyncDownloadIn(descriptor.Base48(), size) &&
		    buffers.FillMemory(descriptor.Base48(), size, packed_clear)) {
			cache.MarkClearInMemory(descriptor.Base48(), size);
		}
	}
	static std::atomic<uint32_t> logged_clears {0};
	if (logged_clears.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("GraphicsRenderDispatchDirect: compute image clear shader=0x%016" PRIx64
		     " addr=0x%016" PRIx64 " size=0x%016" PRIx64 " value=0x%08" PRIx32 "\n",
		     input.stage.program->shader_hash, descriptor.Base48(), size, packed_clear);
	}
	return true;
}

static void BindSharedMemory(RenderContext& context, ShaderComputeInputInfo& input,
                             PreparedBindings& bindings, uint64_t indirect_args = 0) {
	if (input.stage.program->bindings.descriptor_counts[
	        static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory)] == 0) {
		return;
	}
	auto& cache = context.GetBufferCache();
	if (indirect_args != 0) {
		cache.ReadMemory(indirect_args, sizeof(vk::DispatchIndirectCommand));
		std::memcpy(input.workgroup_counts, reinterpret_cast<const void*>(indirect_args),
		            sizeof(input.workgroup_counts));
	}
	// LDS has no contents to preserve between dispatches. The existing shader hazard
	// barriers also order other users of this GPU-only utility buffer.
	auto& storage = cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
	const auto limit = std::min<uint64_t>(storage.Size(),
	    context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange);
	uint64_t size = sizeof(uint32_t);
	if (std::ranges::find(input.workgroup_counts, 0u) == std::end(input.workgroup_counts)) {
		size = uint64_t {input.lds_size_dwords} * sizeof(uint32_t);
		EXIT_IF(size == 0 || size > limit);
		for (const auto count: input.workgroup_counts) {
			EXIT_IF(size > limit / count);
			size *= count;
		}
	}
	bindings.shared_memory = {storage.Handle(), 0, size};
}

// Records one guest dispatch. Past maxComputeWorkGroupCount it is recorded as pieces within the
// limits, each with its first group in the program's group-base shader data
// (Bindings::group_base_dword), which the translated shader adds to gl_WorkGroupID and
// gl_GlobalInvocationID. The LDS-in-storage slot indexes the piece's own groups, so those pieces
// are serialized. Idea from tarek369/KytyPS5-Android 0835ee42.
static void RecordGuestDispatch(vk::CommandBuffer command, const GraphicContext& graphics,
                                const DispatchGroups& groups,
                                const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                const PipelineCache::Pipeline& pipeline) {
	const auto&          max = graphics.GetPhysicalDeviceProperties().limits.maxComputeWorkGroupCount;
	const DispatchGroups limits {max[0], max[1], max[2]};
	if (DispatchFits(groups, limits)) {
		command.dispatch(groups[0], groups[1], groups[2]);
		return;
	}
	using ShaderRecompiler::IR::PushData;
	const auto& bindings       = program.bindings;
	const bool  reads_ids      = bindings.group_base_dword != PushData::NoStart;
	const bool  lds_in_storage = bindings.descriptor_counts[static_cast<size_t>(
	                                 ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory)] != 0;
	if (reads_ids && !bindings.UsesPushData()) {
		// Shader data in a uniform buffer: no per-piece base. Recorded unsplit, as before.
		Common::DebugFlags::NoteOnce("CapyPS5-Dispatch", program.shader_hash,
		                             "dispatch %ux%ux%u over the limits, shader data not in push data: unsplit",
		                             groups[0], groups[1], groups[2]);
		command.dispatch(groups[0], groups[1], groups[2]);
		return;
	}
	const uint32_t base_offset = reads_ids ? (bindings.push_data_start_dword + bindings.group_base_dword) * 4u : 0u;
	uint32_t       recorded    = 0;
	const auto     pieces      = ForEachDispatchPiece(groups, limits, [&](const DispatchPiece& piece) {
		if (lds_in_storage && recorded != 0) {
			vk::MemoryBarrier barrier {};
			barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
			barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
			command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
			                        vk::PipelineStageFlagBits::eComputeShader, {}, 1, &barrier, 0, nullptr, 0, nullptr);
		}
		if (reads_ids) {
			command.pushConstants(pipeline.pipeline_layout, vk::ShaderStageFlagBits::eCompute, base_offset,
			                      sizeof(piece.base), piece.base.data());
		}
		command.dispatch(piece.count[0], piece.count[1], piece.count[2]);
		recorded++;
	});
	if (reads_ids) {
		// Later dispatches of this pipeline without a re-commit see base 0 again.
		const DispatchGroups zero {};
		command.pushConstants(pipeline.pipeline_layout, vk::ShaderStageFlagBits::eCompute, base_offset, sizeof(zero),
		                      zero.data());
	}
	Common::DebugFlags::NoteOnce("CapyPS5-Dispatch", program.shader_hash ^ 1u,
	                             "dispatch %ux%ux%u over the limits %ux%ux%u: %u pieces%s%s", groups[0], groups[1],
	                             groups[2], limits[0], limits[1], limits[2], pieces,
	                             reads_ids ? " (group base in push data)" : " (ids unused)",
	                             lds_in_storage ? " (serialized: LDS in storage buffer)" : "");
}

// Wave-ordered DS_ORDERED_COUNT (`debug.capy.ordered_count`, OrderedCount.h): every dispatch of a
// shader with ordered counts starts with its turn counters at zero. Its waves skip waiting (the
// unordered approximation) when the switch is off again, when the dispatch is split into pieces
// (their gl_NumWorkGroups are the pieces' own), or when the switch is a wave limit N > 1 and the
// dispatch may have more waves (`waves` 0: unknown, an indirect dispatch).
static void ResetOrderedCount(vk::CommandBuffer command, const BufferCache& cache,
                              const ShaderRecompiler::IR::CompiledShaderInfo& program, uint64_t waves,
                              bool split, uint32_t mode) {
	namespace OrderedCount = ShaderRecompiler::OrderedCount;
	const auto* gds = cache.GetGdsBuffer();
	if (!program.info.ordered_count || gds == nullptr ||
	    gds->Size() < uint64_t {OrderedCount::RegionOffset} + OrderedCount::RegionBytes) {
		return;
	}
	const auto setting = OrderedCount::Mode();
	const bool bypass  = setting == 0 || split ||
	                    (setting > 1 && (waves == 0 || waves > static_cast<uint64_t>(setting)));
	// COMPUTE_DISPATCH_INITIATOR.ORDERED_APPEND_MODE: one turn per workgroup instead of per wave.
	constexpr uint32_t OrderedAppendPerWorkgroup = 1u << 4u;
	const bool per_workgroup = (mode & OrderedAppendPerWorkgroup) != 0u;
	static_assert(OrderedCount::BypassDword == 0u && OrderedCount::PerGroupDword == 1u);
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
	                       vk::AccessFlagBits::eTransferWrite;
	before.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
	                        vk::PipelineStageFlagBits::eTransfer, {}, 1, &before, 0, nullptr, 0, nullptr);
	// Three disjoint fills: bypass flag, per-workgroup flag, then the counters.
	const uint64_t region = OrderedCount::RegionOffset;
	command.fillBuffer(gds->Handle(), region, 4u, bypass ? 1u : 0u);
	command.fillBuffer(gds->Handle(), region + 4u, 4u, per_workgroup ? 1u : 0u);
	command.fillBuffer(gds->Handle(), region + 8u, OrderedCount::UsedDwords * 4u - 8u, 0u);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
	                        {}, 1, &after, 0, nullptr, 0, nullptr);
	if (!bypass) {
		Common::DebugFlags::NoteOnce("CapyPS5-Ordered", program.shader_hash,
		                             "cs %016llx: DS_ORDERED_COUNT in wave order (mode 0x%x, %llu waves)",
		                             static_cast<unsigned long long>(program.shader_hash), mode,
		                             static_cast<unsigned long long>(waves));
	}
}


void RenderExecutor::DispatchDirect(uint64_t submit_id, CommandBuffer& buffer,
                                    uint32_t thread_group_x, uint32_t thread_group_y,
                                    uint32_t thread_group_z, uint32_t mode, bool async_compute) {
	EXIT_IF(buffer.IsInvalid());
	m_context.GetTextureCache().ReleaseRetiredImages();
	m_context.GetCommandScheduler().StartOperation();
	auto& ctx    = buffer.GetRegisters();
	auto& sh_ctx = buffer.GetShaders();

	buffer.SetDebugInfo(static_cast<uint32_t>(CommandBufferDebugOp::DispatchDirect), submit_id,
	                    thread_group_x, thread_group_y, thread_group_z, mode,
	                    sh_ctx.GetCs().cs_regs.data_addr);

	if (thread_group_x == 0 || thread_group_y == 0 || thread_group_z == 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: skipping zero-sized dispatch groups=%ux%ux%u "
			     "mode=0x%08" PRIx32 " shader=0x%016" PRIx64 "\n",
			     thread_group_x, thread_group_y, thread_group_z, mode,
			     sh_ctx.GetCs().cs_regs.data_addr);
		}
		return;
	}

	Common::LockGuard lock(m_context.GetMutex());
	if (sh_ctx.GetCs().cs_regs.data_addr == 0) {
		LOGF("GraphicsRenderDispatchDirect: temporary: ignoring dispatch with null CS shader, "
		     "groups=%ux%ux%u mode=%u\n",
		     thread_group_x, thread_group_y, thread_group_z, mode);
		return;
	}

	if (sh_ctx.GetCs().cs_regs.data_addr == 0) {
		return;
	}
	Common::DebugFlags::FrameTrace("dispatch %ux%ux%u cs=0x%llx async=%d", thread_group_x,
	                               thread_group_y, thread_group_z,
	                               static_cast<unsigned long long>(sh_ctx.GetCs().cs_regs.data_addr),
	                               async_compute ? 1 : 0);

	constexpr uint32_t DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS = 1u << 5u;
	constexpr uint32_t DISPATCH_INITIATOR_BASE_BITS             = 0x41u;
	constexpr uint32_t DISPATCH_INITIATOR_MODIFIER_BITS         = 0xa038u;
	constexpr uint32_t DISPATCH_INITIATOR_KNOWN_MASK =
	    DISPATCH_INITIATOR_BASE_BITS | DISPATCH_INITIATOR_MODIFIER_BITS;

	const uint32_t unknown_mode_bits = mode & ~DISPATCH_INITIATOR_KNOWN_MASK;
	if (unknown_mode_bits != 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: unknown dispatch initiator bits "
			     "mode=0x%08" PRIx32 " unknown=0x%08" PRIx32 " shader=0x%016" PRIx64
			     " groups=%ux%ux%u\n",
			     mode, unknown_mode_bits, sh_ctx.GetCs().cs_regs.data_addr, thread_group_x,
			     thread_group_y, thread_group_z);
		}
	}

	const auto& cs_regs = sh_ctx.GetCs();
	const auto& sh_regs = ctx.GetShaderRegisters();

	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	const bool use_thread_dimensions = (mode & DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	input_info.dispatch_thread_dimensions = use_thread_dimensions;
	input_info.workgroup_counts[0] = thread_group_x;
	input_info.workgroup_counts[1] = thread_group_y;
	input_info.workgroup_counts[2] = thread_group_z;
	if (use_thread_dimensions) {
		const uint32_t group_sizes[] = {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                                cs_regs.cs_regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; ++axis) {
			const auto size = std::max(group_sizes[axis], 1u);
			const auto threads = input_info.workgroup_counts[axis];
			input_info.workgroup_counts[axis] = threads / size + (threads % size != 0u);
		}
	}
	const auto compute_program =
	    m_context.GetPipelineCache().GetComputeProgram(cs_regs, sh_regs, input_info);
	if (!compute_program) return;
	if (use_thread_dimensions) {
		input_info.dispatch_threads_num[0]    = thread_group_x;
		input_info.dispatch_threads_num[1]    = thread_group_y;
		input_info.dispatch_threads_num[2]    = thread_group_z;
	}

	const auto& program   = *input_info.stage.program;
	const auto& resources = *input_info.stage.resources;
	// Names this dispatch in CapyPS5-Watch logs until it returns.
	struct WatchShader {
		explicit WatchShader(uint64_t hash) { Common::DebugFlags::t_watch_shader = hash; }
		~WatchShader() { Common::DebugFlags::t_watch_shader = 0; }
	} watch_shader {program.shader_hash};
	if (resources.specialization_reads.empty() &&
	    (TryConsumeComputeMetaClear(input_info, buffer) ||
	     TryConsumeComputeImageClear(input_info, buffer, thread_group_x, thread_group_y,
	                                 thread_group_z, mode))) {
		ResetBindings();
		return;
	}
	{
		// `debug.capy.meta_wait_log 1` also notes uniform fills that still run as dispatches.
		static Common::DebugFlags::CachedValue meta_wait_log("debug.capy.meta_wait_log", 0);
		if (meta_wait_log.Get() != 0 && resources.uniform_fill.kind != ShaderRecompiler::IR::UniformFillKind::None) {
			Common::DebugFlags::NoteOnce("CapyPS5-Fill", program.shader_hash ^ 0x6469737061746368ull,
			                             "cs %016llx: uniform fill kind %d dispatched on the GPU "
			                             "(specialization reads %zu, groups %u,%u,%u, mode 0x%x)",
			                             static_cast<unsigned long long>(program.shader_hash),
			                             static_cast<int>(resources.uniform_fill.kind),
			                             resources.specialization_reads.size(), thread_group_x,
			                             thread_group_y, thread_group_z, mode);
		}
	}

	if (use_thread_dimensions) {
		const uint32_t old_x = thread_group_x;
		const uint32_t old_y = thread_group_y;
		const uint32_t old_z = thread_group_z;
		thread_group_x       = input_info.workgroup_counts[0];
		thread_group_y       = input_info.workgroup_counts[1];
		thread_group_z       = input_info.workgroup_counts[2];

		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: use-thread-dimensions %ux%ux%u / %ux%ux%u -> "
			     "groups %ux%ux%u\n",
			     old_x, old_y, old_z, std::max(cs_regs.cs_regs.num_thread_x, 1u),
			     std::max(cs_regs.cs_regs.num_thread_y, 1u),
			     std::max(cs_regs.cs_regs.num_thread_z, 1u), thread_group_x, thread_group_y,
			     thread_group_z);
		}
	}

	buffer.EndRendering();
	auto& bindings = m_compute_bindings;
	PrepareBindings(input_info.stage, bindings);
	if (program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
		std::copy(std::begin(input_info.dispatch_threads_num), std::end(input_info.dispatch_threads_num),
		          bindings.shader_data.begin() + program.bindings.dispatch_thread_dword);
	}
	PreparedBindings* descriptor_stage = &bindings;
	FindBuffers(std::span {&descriptor_stage, 1u});
	if (program.info.uses_dma) {
		m_context.PrepareBda();
	}
	RebindImages(bindings);
	BindSharedMemory(m_context, input_info, bindings);
	RebindBuffers(bindings);
	uint32_t scaled_mask = ScaledImageMask(bindings);
	if (DownscaleComputeGrid(input_info, bindings, m_context.GetTextureCache(), thread_group_x,
	                         thread_group_y)) {
		scaled_mask |= ShaderRecompiler::IR::ScaledDispatchBit;
		Common::DebugFlags::FrameTrace("    -> downscaled grid %ux%u", thread_group_x, thread_group_y);
	}
	auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(
	    input_info, compute_program, scaled_mask & ShaderRecompiler::IR::ShadowScaleBit);
	m_scaled_push = {scaled_mask, 0u};
	if (pipeline.pipeline == nullptr) {
		// The driver rejected this shader (logged once by the pipeline cache): skip the dispatch.
		ResetBindings();
		return;
	}

	auto              vk_buffer        = buffer.Handle();
	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	bool has_storage_writes = bindings.shared_memory.buffer != nullptr ||
	    HasShaderBufferWrites(input_info.stage);
	has_storage_writes =
	    std::any_of(program.info.images.begin(), program.info.images.end(),
	                [](const auto& image) {
		                return image.written &&
		                       image.resource_class ==
		                           ShaderRecompiler::IR::ImageResourceClass::Storage;
	                }) ||
	    has_storage_writes;
	if (has_storage_writes) {
		// A host fence used to serialize every dispatch. Preserve its read-before-write ordering
		// while allowing the queue to execute asynchronously.
		ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	if (Config::GraphicsDebugDumpEnabled()) {
		const auto sampled_images = std::count_if(
		    program.info.images.begin(), program.info.images.end(), [](const auto& image) {
			    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
		    });
		const uint32_t frame_num = static_cast<uint32_t>(m_context.GetGpu().GetFrameNum());
		LOGF("GraphicsRenderDispatchDirect: frame=%u shader=0x%016" PRIx64
		     " hash=0x%016" PRIx64 " tick=%" PRIu64
		     " groups=%ux%ux%u mode=0x%08" PRIx32 " local=%ux%ux%u "
		     "buffers=%zu textures=%zu sampled=%zu storage=%zu samplers=%zu push=%u\n",
		     frame_num, sh_ctx.GetCs().cs_regs.data_addr, program.shader_hash,
		     m_context.GetCommandScheduler().CurrentTick(),
		     thread_group_x, thread_group_y, thread_group_z, mode,
		     input_info.threads_num[0], input_info.threads_num[1],
		     input_info.threads_num[2], program.info.buffers.size(), program.info.images.size(),
		     sampled_images, program.info.images.size() - sampled_images,
		     program.info.samplers.size(),
		     program.bindings.UsesPushData()
		         ? static_cast<uint32_t>(sizeof(ShaderRecompiler::IR::PushData))
		         : 0u);
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			const auto& buffer = program.info.buffers[i];
			const auto  r      = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			LOGF("  CS buffer[%u]: source=%u usage=%s addr=0x%012" PRIx64
			     " stride=%u records=%u format=%u\n",
			     i, buffer.source, buffer.written ? "read-write" : "read-only", r.Base48(),
			     r.Stride(), r.NumRecords(), r.RawFormat());
		}
		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			const auto& image = program.info.images[i];
			const auto  r     = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
			LOGF("  CS texture[%u]: source=%u usage=%s sampled=%s addr=0x%010" PRIx64
			     " type=%u fmt=%u extent=%ux%u depth=%u levels=%u tile=%u\n",
			     i, image.source, image.written ? "read-write" : "read-only",
			     image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled
			         ? "true"
			         : "false",
			     r.Base40(), static_cast<uint32_t>(r.Type()), static_cast<uint32_t>(r.Format()),
			     static_cast<uint32_t>(r.Width5()) + 1u, static_cast<uint32_t>(r.Height5()) + 1u,
			     static_cast<uint32_t>(r.Depth()) + 1u,
			     r.Type() == Prospero::ImageType::kColor2DMsaa ||
			             r.Type() == Prospero::ImageType::kColor2DMsaaArray
			         ? 1u
			         : static_cast<uint32_t>(image.r128 ? r.LastLevel() : r.MaxMip()) + 1u,
			     static_cast<uint32_t>(r.TileMode()));
		}
		for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
			const auto r = DecodeNativeDescriptor<ShaderSamplerResource>(
			    resources.samplers[program.info.samplers[i].snapshot_index]);
			LOGF("  CS sampler[%u]: source=%u clamp=%u/%u/%u filter=%u/%u/%u mip=%u "
			     "lod=%u-%u bias=%d\n",
			     i, program.info.samplers[i].source, static_cast<uint32_t>(r.ClampX()),
			     static_cast<uint32_t>(r.ClampY()), static_cast<uint32_t>(r.ClampZ()),
			     static_cast<uint32_t>(r.XyMagFilter()), static_cast<uint32_t>(r.XyMinFilter()),
			     static_cast<uint32_t>(r.ZFilter()), static_cast<uint32_t>(r.MipFilter()),
			     static_cast<uint32_t>(r.MinLod()), static_cast<uint32_t>(r.MaxLod()),
			     static_cast<int32_t>(r.LodBias()));
		}
	}

	if (program.info.ordered_count) {
		const auto& limit = m_context.GetGraphics().GetPhysicalDeviceProperties().limits.maxComputeWorkGroupCount;
		const DispatchGroups groups {thread_group_x, thread_group_y, thread_group_z};
		const DispatchGroups limits {limit[0], limit[1], limit[2]};
		const uint32_t threads = std::max(input_info.threads_num[0], 1u) *
		                         std::max(input_info.threads_num[1], 1u) *
		                         std::max(input_info.threads_num[2], 1u);
		const uint32_t wave_size = std::max(program.wave_size, 1u);
		const uint64_t waves = uint64_t {thread_group_x} * thread_group_y * thread_group_z *
		                       ((threads + wave_size - 1u) / wave_size);
		ResetOrderedCount(vk_buffer, m_context.GetBufferCache(), program, waves,
		                  !DispatchFits(groups, limits), mode);
	}
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	const bool profile = GpuProfiler::Enabled();
	if (profile) {
		GpuProfiler::BeginDispatch(m_context.GetGraphics(), vk_buffer, sh_ctx.GetCs().cs_regs.data_addr,
		                           thread_group_x * thread_group_y * thread_group_z);
	}
	// Bisection aid: `setprop debug.capy.skip_cs 0x<address>` drops dispatches of that shader,
	// which measures its real cost where Adreno timestamps misattribute work.
	static Common::DebugFlags::CachedValue skip_cs("debug.capy.skip_cs", 0);
	if (skip_cs.Get() == 0 ||
	    static_cast<uint64_t>(skip_cs.Get()) != sh_ctx.GetCs().cs_regs.data_addr) {
		RecordGuestDispatch(vk_buffer, m_context.GetGraphics(), {thread_group_x, thread_group_y, thread_group_z},
		                    program, pipeline);
	}
	if (profile) {
		GpuProfiler::EndScope(vk_buffer);
	}

	// The removed host fence also ordered read-only dispatches before later writers.
	ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	// `debug.capy.nan_hunt N`: check every float image this dispatch writes for NaN and infinities.
	if (TextureCache::NanHuntMode() != 0) {
		static uint64_t hunt_frame = 0;
		static uint32_t dispatches = 0;
		const auto      frame      = Common::Telemetry::g_game_frames.load(std::memory_order_relaxed);
		if (frame != hunt_frame) {
			hunt_frame = frame;
			dispatches = 0;
		}
		dispatches++;
		for (uint32_t i = 0; i < bindings.images.size() && i < program.info.images.size(); i++) {
			if (program.info.images[i].written && bindings.images[i].image_id) {
				m_context.GetTextureCache().DebugScanImageNan(
				    bindings.images[i].image_id,
				    fmt::format("dispatch #{} cs=0x{:x} image{}", dispatches,
				                sh_ctx.GetCs().cs_regs.data_addr, i));
			}
		}
	}
#if defined(__ANDROID__)
	// `setprop debug.capy.watch_cs 0x<cs>` + `debug.capy.watch_dump N`: save the images the next N
	// dispatches of that compute shader write to <files>/watch/cs_<game frame>_<n>_<image>.img.
	static Common::DebugFlags::CachedValue watch_cs("debug.capy.watch_cs", 0);
	static Common::DebugFlags::CachedValue watch_cs_dump("debug.capy.watch_dump", 0);
	static int64_t                         watch_cs_left = 0;
	static int64_t                         watch_cs_seen = 0;
	if (watch_cs_dump.Get() != watch_cs_seen) {
		watch_cs_seen = watch_cs_dump.Get();
		watch_cs_left = watch_cs_seen;
	}
	if (watch_cs_left > 0 && watch_cs.Get() != 0 &&
	    static_cast<uint64_t>(watch_cs.Get()) == sh_ctx.GetCs().cs_regs.data_addr) {
		const auto dir = AndroidGetFilesDir() + "/watch";
		Common::File::CreateDirectories(dir);
		for (uint32_t i = 0; i < bindings.images.size() && i < program.info.images.size(); i++) {
			// `debug.capy.watch_reads 1`: save the images the dispatch reads too.
			static Common::DebugFlags::CachedValue watch_reads("debug.capy.watch_reads", 0);
			if ((!program.info.images[i].written && watch_reads.Get() == 0) || !bindings.images[i].image_id) {
				continue;
			}
			char name[80];
			std::snprintf(name, sizeof(name), "/cs_%06llu_%03lld_%u.img",
			              static_cast<unsigned long long>(Common::Telemetry::g_game_frames.load()),
			              static_cast<long long>(watch_cs_seen - watch_cs_left), i);
			m_context.GetTextureCache().DebugSaveImageLinear(bindings.images[i].image_id, dir + name);
		}
		watch_cs_left--;
	}
#endif
	ResetBindings();
}

void RenderExecutor::DispatchIndirect(uint64_t submit_id, CommandBuffer& buffer,
                                      uint64_t args_addr, uint32_t mode, bool async_compute) {
	EXIT_IF(buffer.IsInvalid() || args_addr == 0 || (args_addr & 3u) != 0 ||
	        (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0);
	m_context.GetTextureCache().ReleaseRetiredImages();
	m_context.GetCommandScheduler().StartOperation();
	buffer.SetDebugInfo(static_cast<uint32_t>(CommandBufferDebugOp::DispatchIndirect), submit_id,
	                    static_cast<uint32_t>(args_addr), static_cast<uint32_t>(args_addr >> 32u),
	                    0, mode, buffer.GetShaders().GetCs().cs_regs.data_addr);
	Common::LockGuard lock(m_context.GetMutex());
	const auto& cs_regs = buffer.GetShaders().GetCs();
	if (cs_regs.cs_regs.data_addr == 0) {
		return;
	}
	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	input_info.indirect_args_address = args_addr;
	const auto compute_program = m_context.GetPipelineCache().GetComputeProgram(
	    cs_regs, buffer.GetRegisters().GetShaderRegisters(), input_info);
	if (!compute_program) return;
	buffer.EndRendering();
	auto& bindings = m_compute_bindings;
	PrepareBindings(input_info.stage, bindings);
	PreparedBindings* descriptor_stage = &bindings;
	FindBuffers(std::span {&descriptor_stage, 1u});
	const auto& program = *input_info.stage.program;
	if (program.info.uses_dma) {
		m_context.PrepareBda();
	}
	BindSharedMemory(m_context, input_info, bindings, args_addr);
	RebindImages(bindings);
	const auto indirect_scaled_mask = ScaledImageMask(bindings);
	auto&      pipeline             = m_context.GetPipelineCache().GetComputePipeline(
	    input_info, compute_program, indirect_scaled_mask & ShaderRecompiler::IR::ShadowScaleBit);
	m_scaled_push = {indirect_scaled_mask, 0u};
	if (pipeline.pipeline == nullptr) {
		// The driver rejected this shader (logged once by the pipeline cache): skip the dispatch.
		ResetBindings();
		return;
	}
	// Acquiring arguments can merge cache buffers; finalize shader bindings afterward.
	const auto [args_buffer, args_offset] = m_context.GetBufferCache().ObtainBuffer(
	    args_addr, sizeof(vk::DispatchIndirectCommand), false);
	EXIT_IF(args_buffer == nullptr || (args_offset & 3u) != 0);
	// A group count past maxComputeWorkGroupCount (65535 on the Adreno) is undefined in
	// vkCmdDispatchIndirect and can lose the device: a pass on the GPU copies the counts, or zeros
	// for such a dispatch, into the buffer the dispatch reads. Recorded before CommitBindings, whose
	// descriptors and push constants it would otherwise disturb; the indirect-read barrier below
	// orders its write. `setprop debug.capy.dispatch_indirect_sanitize 0` reads the guest
	// arguments directly again.
	static Common::DebugFlags::CachedValue sanitize_args("debug.capy.dispatch_indirect_sanitize", 1);
	vk::Buffer     indirect_buffer = args_buffer->Handle();
	vk::DeviceSize indirect_offset = args_offset;
	if (sanitize_args.Get() != 0) {
		if (m_dispatch_arguments == nullptr) {
			m_dispatch_arguments = std::make_unique<DispatchArgumentSanitizer>(
			    m_context.GetGraphics(), m_context.GetCommandScheduler());
		}
		indirect_buffer = m_dispatch_arguments->Record(buffer.Handle(), *args_buffer, args_offset).Handle();
		indirect_offset = 0;
	}
	RebindBuffers(bindings);
	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	const auto vk_buffer = buffer.Handle();
	const bool has_storage_writes = bindings.shared_memory.buffer != nullptr ||
	    HasShaderBufferWrites(input_info.stage) ||
	    std::any_of(program.info.images.begin(), program.info.images.end(), [](const auto& image) {
		    return image.written && image.resource_class ==
		                                ShaderRecompiler::IR::ImageResourceClass::Storage;
	    });
	if (has_storage_writes) {
		ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	vk::MemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead;
	vk_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllGraphics |
	                              vk::PipelineStageFlagBits::eComputeShader |
	                              vk::PipelineStageFlagBits::eTransfer,
	                          vk::PipelineStageFlagBits::eDrawIndirect, {},
	                          1, &barrier, 0, nullptr, 0, nullptr);
	// The group count is only known on the GPU: 0 waves, ordered only with the switch at 1.
	ResetOrderedCount(vk_buffer, m_context.GetBufferCache(), program, 0u, false, mode);
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	vk_buffer.dispatchIndirect(indirect_buffer, indirect_offset);
	ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	ResetBindings();
}

} // namespace Libs::Graphics
