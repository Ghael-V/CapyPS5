// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors (KytyPS5 pull request #2650)
// SPDX-License-Identifier: GPL-2.0-only

// Copies sample 0 of a multisampled color image into a one-sample image (BlitHelper::CopyFirstSample).
#version 450 core
#extension GL_EXT_samplerless_texture_functions : require

layout(binding = 0, set = 0) uniform utexture2DMS source;
layout(location = 0) out uvec4 color;

void main() {
	color = texelFetch(source, ivec2(gl_FragCoord.xy), 0);
}
