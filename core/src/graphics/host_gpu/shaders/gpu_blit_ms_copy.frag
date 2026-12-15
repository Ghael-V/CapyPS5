// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors (KytyPS5 pull request #2768)
// SPDX-License-Identifier: GPL-2.0-only

// Copies a multisampled image into another of a different format, one sample per invocation
// (BlitHelper::CopyMsaa). Color images are read and written through same-size uint formats, so
// the copy is a bit-exact reinterpretation; depth to depth converts by value.
// SRC_UINT: color source; SRC_FLOAT: depth source. DST_UINT: color destination; else depth.
#version 450 core
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_GOOGLE_include_directive : require

#include "gpu_tiler_color.inc"

#if defined(SRC_UINT)
layout(binding = 0, set = 0) uniform utexture2DMS src_tex;
#else
layout(binding = 0, set = 0) uniform texture2DMS src_tex;
#endif

#if defined(DST_UINT)
layout(location = 0) out uvec4 out_color;
#endif

layout(push_constant, std430) uniform Params {
	uint src_transform;
	uint dst_transform;
	// 0 = D32 float, 1 = D16 unorm, 2 = D24 unorm.
	uint src_kind;
	uint dst_kind;
} params;

void main() {
	const ivec2 coord = ivec2(gl_FragCoord.xy);
	uint  words[4]    = uint[4](0u, 0u, 0u, 0u);
	float depth       = 0.0;
#if defined(SRC_UINT)
	const uvec4 px = texelFetch(src_tex, coord, gl_SampleID);
	words          = uint[4](px.x, px.y, px.z, px.w);
#else
	const float d = texelFetch(src_tex, coord, gl_SampleID).x;
	depth         = d;
	if (params.src_kind == 0u) {
		words[0] = floatBitsToUint(d);
	} else if (params.src_kind == 1u) {
		words[0] = uint(round(d * 65535.0));
	} else {
		words[0] = uint(round(d * 16777215.0));
	}
#endif
	// As TileManager::TransformColor: undo the source order, then apply the destination one.
	if (params.src_transform != 0u || params.dst_transform != 0u) {
		uvec2 value = uvec2(words[0], words[1]);
		value       = transform_color(value, params.src_transform, false);
		value       = transform_color(value, params.dst_transform, true);
		words[0]    = value.x;
		words[1]    = value.y;
	}
#if defined(DST_UINT)
	out_color = uvec4(words[0], words[1], words[2], words[3]);
#else
	float out_depth;
#if defined(SRC_FLOAT)
	// Depth to depth converts by value: texelFetch returns the normalized depth and the depth
	// write converts it to the destination format.
	out_depth = depth;
#else
	if (params.dst_kind == 0u) {
		out_depth = uintBitsToFloat(words[0]);
	} else if (params.dst_kind == 1u) {
		out_depth = float(words[0] & 0xffffu) / 65535.0;
	} else {
		out_depth = float(words[0] & 0x00ffffffu) / 16777215.0;
	}
#endif
	gl_FragDepth = out_depth;
#endif
}
