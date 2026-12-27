// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

#pragma once

#include <cstdint>

namespace Libs::Graphics::ShaderRecompiler {

// Optional Vulkan features of the selected device that change the emitted SPIR-V. They are set
// once at device creation, before any shader is compiled.
struct HostFeatures {
	bool clip_distance = true;
	bool cull_distance = true;
	bool output_layer = true;
	bool output_viewport_index = true;
	bool buffer_int64_atomics = true;
	// 8-bit storage buffer access (VK_KHR_8bit_storage). Adreno 6xx + Turnip does not
	// expose it; when false, 8-bit buffer loads/stores are compiled against the 32-bit
	// buffer alias and the SPIR-V subword emulators handle the shift/mask extraction
	// and the atomic read-modify-write stores.
	bool buffer_u8 = true;
	// gl_BaseVertex/gl_BaseInstance, needed for GPU-side indirect draws.
	bool draw_parameters = false;
	// BaryCoordKHR for pixel inputs read per vertex. Without it those inputs are declared as
	// ordinary interpolated (or flat) inputs, and per-vertex reads get the interpolated value.
	bool fragment_barycentric = true;
	// OpReadClockKHR Device tick in picoseconds (VK_KHR_shader_clock shaderDeviceClock); 0 without
	// it, and S_MEMREALTIME then keeps a constant.
	uint32_t device_clock_period_ps = 0;
	// The device has shaderSubgroupClock but no shaderDeviceClock: S_MEMREALTIME reads the
	// Subgroup-scope clock, assumed to tick at the same period (KytyPS5 pull request #2666).
	bool subgroup_clock = false;
	// shaderResourceMinLod: image_sample _cl variants clamp their LOD with MinLod.
	bool min_lod = false;
	// shaderFloat64. Without it (the stock Adreno driver) F64 values live in shaders as F32 and
	// are converted to and from their 64-bit IEEE patterns where they meet registers: less
	// precision, but the pipelines link (they were rejected with "Failed to link shaders").
	bool float64 = true;
	// VkPhysicalDeviceSubgroupProperties::supportedStages. The stock Adreno driver lists compute
	// only: in its other stages each invocation runs as a one-lane wave (see EmitterState::single_lane).
	uint32_t subgroup_stages = 0xffffffffu;
	// subgroupBroadcastDynamicId: OpGroupNonUniformBroadcast may read a lane computed at run time.
	bool broadcast_dynamic_id = false;
	// Quad operations in pixel shaders: DPP quad_perm reads the helper lanes through them.
	bool fragment_quad_operations = false;
	// Driver quirk (driverQuirks.cpp): pixel shaders that can kill export gl_FragCoord.z as their
	// depth. The stock Adreno driver's low-resolution Z otherwise rejected later fragments of such
	// draws in whole 8x8 blocks (God of War Ragnarok's dithered foliage left 8x8 holes in the depth).
	bool kill_exports_depth = false;
	// 1D textures and color targets are host 2D images one texel high (as in KytyPS5 e6cc1ce), so
	// a 1D T# can view a 2D surface at its address (a depth target sampled as 1D); shaders declare
	// those images 2D and read their first row. `debug.capy.host_1d_as_2d 0` (read at device
	// creation) keeps host 1D images and views.
	bool one_dimensional_as_2d = true;
};

inline HostFeatures g_host_features;

} // namespace Libs::Graphics::ShaderRecompiler
