// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Idea from AnyPS5 (indirect dispatch arguments kernel, AnyPS5 contributors)
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/host_gpu/renderer/dispatchArguments.h"

#include "common/assert.h"
#include "gpu_tiler_shaders/dispatch_arguments_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>

namespace Libs::Graphics {

namespace {

constexpr uint64_t ArgumentBytes = 3 * sizeof(uint32_t);

struct Parameters {
	uint32_t first;
	uint32_t max_x;
	uint32_t max_y;
	uint32_t max_z;
};

} // namespace

DispatchArgumentSanitizer::DispatchArgumentSanitizer(GraphicContext&   graphics,
                                                     CommandScheduler& scheduler)
    : m_graphics(graphics), m_scheduler(scheduler),
      m_arguments(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 4 * sizeof(uint32_t)) {
	SetVulkanObjectNameF(m_graphics.device, m_arguments.Handle(), "Dispatch Arguments");

	const vk::DescriptorSetLayoutBinding bindings[] {
	    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = m_graphics.push_descriptors_enabled
	                               ? vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR
	                               : vk::DescriptorSetLayoutCreateFlags {};
	layout_info.bindingCount = std::size(bindings);
	layout_info.pBindings    = bindings;
	RequireVulkanSuccess(
	    m_graphics.device.createDescriptorSetLayout(&layout_info, nullptr, &m_descriptor_layout),
	    "create dispatch-arguments descriptor layout");

	const vk::PushConstantRange push_range {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Parameters)};
	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount         = 1;
	pipeline_layout_info.pSetLayouts            = &m_descriptor_layout;
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_range;
	RequireVulkanSuccess(
	    m_graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr, &m_pipeline_layout),
	    "create dispatch-arguments pipeline layout");

	const auto module = CompileSPV(DISPATCH_ARGUMENTS_SPV, m_graphics.device);
	vk::PipelineShaderStageCreateInfo stage {};
	stage.stage  = vk::ShaderStageFlagBits::eCompute;
	stage.module = module;
	stage.pName  = "main";
	vk::ComputePipelineCreateInfo pipeline_info {};
	pipeline_info.stage  = stage;
	pipeline_info.layout = m_pipeline_layout;
	const auto result =
	    m_graphics.device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &m_pipeline);
	m_graphics.device.destroyShaderModule(module, nullptr);
	RequireVulkanSuccess(result, "create dispatch-arguments pipeline");
	SetVulkanObjectNameF(m_graphics.device, m_pipeline, "Dispatch Arguments");
}

DispatchArgumentSanitizer::~DispatchArgumentSanitizer() {
	m_graphics.device.destroyPipeline(m_pipeline, nullptr);
	m_graphics.device.destroyPipelineLayout(m_pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(m_descriptor_layout, nullptr);
}

const Buffer& DispatchArgumentSanitizer::Record(vk::CommandBuffer command, const Buffer& source,
                                                uint64_t offset) {
	const auto& limits = m_graphics.GetPhysicalDeviceProperties().limits;
	const auto  align  = std::max<uint64_t>(limits.minStorageBufferOffsetAlignment, 4u);
	const auto  bound  = offset / align * align;
	EXIT_IF((offset & 3u) != 0 || offset + ArgumentBytes > source.Size());

	// Guest arguments written by earlier shaders or copies, and the scratch buffer an earlier
	// indirect dispatch may still be reading.
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite;
	before.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllGraphics |
	                            vk::PipelineStageFlagBits::eComputeShader |
	                            vk::PipelineStageFlagBits::eTransfer |
	                            vk::PipelineStageFlagBits::eDrawIndirect,
	                        vk::PipelineStageFlagBits::eComputeShader, {}, 1, &before, 0, nullptr,
	                        0, nullptr);

	const vk::DescriptorBufferInfo infos[] {
	    {source.Handle(), bound, offset - bound + ArgumentBytes},
	    {m_arguments.Handle(), 0, ArgumentBytes},
	};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	for (uint32_t index = 0; index < writes.size(); ++index) {
		writes[index].dstBinding      = index;
		writes[index].descriptorCount = 1;
		writes[index].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[index].pBufferInfo     = &infos[index];
	}
	const Parameters parameters {static_cast<uint32_t>((offset - bound) / sizeof(uint32_t)),
	                             limits.maxComputeWorkGroupCount[0],
	                             limits.maxComputeWorkGroupCount[1],
	                             limits.maxComputeWorkGroupCount[2]};
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	BindDescriptorWrites(m_graphics.device, m_scheduler.Context().GetDescriptorHeap(), command,
	                     vk::PipelineBindPoint::eCompute, m_pipeline_layout, m_descriptor_layout,
	                     writes, m_graphics.push_descriptors_enabled);
	command.pushConstants(m_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
	                      sizeof(parameters), &parameters);
	command.dispatch(1, 1, 1);
	return m_arguments;
}

} // namespace Libs::Graphics
