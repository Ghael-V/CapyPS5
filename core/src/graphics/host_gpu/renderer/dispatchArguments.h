// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Idea from AnyPS5 (indirect dispatch arguments kernel, AnyPS5 contributors)
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHARGUMENTS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHARGUMENTS_H_

#include "common/abi.h"
#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>

namespace Libs::Graphics {

class CommandScheduler;
struct GraphicContext;

// Guest DISPATCH_INDIRECT group counts are only known on the GPU, and a count past
// maxComputeWorkGroupCount (65535 on the Adreno) is undefined behaviour in vkCmdDispatchIndirect.
// A one-invocation compute pass copies the counts into a scratch buffer, or zeros when an axis is
// past the device limit, and the dispatch reads that buffer instead.
class DispatchArgumentSanitizer {
public:
	DispatchArgumentSanitizer(GraphicContext& graphics, CommandScheduler& scheduler);
	~DispatchArgumentSanitizer();
	KYTY_CLASS_NO_COPY(DispatchArgumentSanitizer);

	// Records the pass reading the 12-byte arguments at `offset` of `source` (ordered after
	// earlier shader and transfer writes and after earlier indirect reads of the scratch buffer).
	// Returns the buffer, at offset 0, for vkCmdDispatchIndirect. The caller must still make the
	// compute write visible to the indirect read (eComputeShader/eShaderWrite to
	// eDrawIndirect/eIndirectCommandRead) before the dispatch.
	[[nodiscard]] const Buffer& Record(vk::CommandBuffer command, const Buffer& source,
	                                   uint64_t offset);

private:
	GraphicContext&         m_graphics;
	CommandScheduler&       m_scheduler;
	Buffer                  m_arguments;
	vk::DescriptorSetLayout m_descriptor_layout = nullptr;
	vk::PipelineLayout      m_pipeline_layout   = nullptr;
	vk::Pipeline            m_pipeline          = nullptr;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHARGUMENTS_H_
