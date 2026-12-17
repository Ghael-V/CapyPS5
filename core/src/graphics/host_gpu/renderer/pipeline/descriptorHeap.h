// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <deque>
#include <span>
#include <unordered_map>

namespace Libs::Graphics {

struct GraphicContext;
class MasterSemaphore;

class DescriptorHeap {
public:
	DescriptorHeap(GraphicContext& graphics, MasterSemaphore& master_semaphore);
	~DescriptorHeap();
	KYTY_CLASS_NO_COPY(DescriptorHeap);

	[[nodiscard]] vk::DescriptorSet Commit(vk::DescriptorSetLayout layout);

private:
	static constexpr uint32_t DescriptorSetBatch = 32;

	struct Batch {
		std::array<vk::DescriptorSet, DescriptorSetBatch> sets {};
		uint32_t                                          size = 0;
	};

	void CreateDescriptorPool();

	GraphicContext&                                     m_graphics;
	MasterSemaphore&                                    m_master_semaphore;
	vk::DescriptorPool                                  m_current_pool = nullptr;
	std::deque<std::pair<vk::DescriptorPool, uint64_t>> m_pending_pools;
	std::unordered_map<vk::DescriptorSetLayout, Batch>  m_sets;
};

// Binds `writes` at set 0 of `pipeline_layout`: pushed when the device has
// VK_KHR_push_descriptor (the layout was then created with ePushDescriptorKHR), otherwise
// committed from the heap as a traditional descriptor set (the layout has no push flag).
// The caller picks one form for a layout's whole lifetime, matching its create flag.
inline void BindDescriptorWrites(vk::Device device, DescriptorHeap& heap,
                                 vk::CommandBuffer           command, vk::PipelineBindPoint bind_point,
                                 vk::PipelineLayout pipeline_layout,
                                 vk::DescriptorSetLayout     set_layout,
                                 std::span<vk::WriteDescriptorSet> writes,
                                 bool                            use_push_descriptors) {
	if (use_push_descriptors) {
		command.pushDescriptorSetKHR(bind_point, pipeline_layout, 0,
		                             static_cast<uint32_t>(writes.size()), writes.data());
		return;
	}
	const auto set = heap.Commit(set_layout);
	for (auto& write: writes) {
		write.dstSet = set;
	}
	device.updateDescriptorSets(static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
	command.bindDescriptorSets(bind_point, pipeline_layout, 0, 1, &set, 0, nullptr);
}

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_
