// Correctness of the Vulkan (Intel Xe2 texture unit) BC5 expansion vs the CPU reference that implements the D3D10 BC4 rule (same as bc5.py / CUDA bench).
// usage: ./bc5_check <physical device index> <format: unorm|snorm> [blocks_w=256 blocks_h=256]. No timing here.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d vk error %d\n", __FILE__, __LINE__, r_); exit(1);} } while (0)
static float pal(int snorm, int e0, int e1, int k) {          // k = index 0..7
  float s = snorm ? 127.f : 255.f, a = e0 / s, b = e1 / s, lo = snorm ? -1.f : 0.f;
  if (k == 0) return a; if (k == 1) return b;
  if (e0 > e1) return ((8 - k) * a + (k - 1) * b) / 7.f;
  if (k < 6) return ((6 - k) * a + (k - 1) * b) / 5.f; return k == 6 ? lo : 1.f;
}
static float bc4(const uint8_t* blk, int t, int snorm) {
  uint64_t bits = 0; for (int j = 0; j < 6; j++) bits |= (uint64_t)blk[2 + j] << (8 * j);
  int e0 = blk[0], e1 = blk[1]; if (snorm) { e0 = (int8_t)blk[0]; e1 = (int8_t)blk[1]; if (e0 < -127) e0 = -127; if (e1 < -127) e1 = -127; }
  return pal(snorm, e0, e1, (bits >> (3 * t)) & 7);
}
static uint32_t* read_spv(const char* p, size_t* n) { FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET); uint32_t* b = malloc(*n); fread(b, 1, *n, f); fclose(f); return b; }
static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags want) { VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i; fprintf(stderr, "no mem type\n"); exit(1); }
int main(int argc, char** argv) {
  int devi = argc > 1 ? atoi(argv[1]) : 0; int snorm = argc > 2 && argv[2][0] == 's'; int BW = argc > 3 ? atoi(argv[3]) : 256, BH = argc > 4 ? atoi(argv[4]) : 256; int W = BW * 4, H = BH * 4;
  VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_1; VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &ai; VkInstance inst; CK(vkCreateInstance(&ici, 0, &inst));
  uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, 0); VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &nd, pds); VkPhysicalDevice pd = pds[devi];
  VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp); printf("device[%d] %s (BC5 %s)\n", devi, pp.deviceName, snorm ? "SNORM" : "UNORM");
  VkFormat fmt = snorm ? VK_FORMAT_BC5_SNORM_BLOCK : VK_FORMAT_BC5_UNORM_BLOCK; VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(pd, fmt, &fp);
  printf("format sampled-image: %d, linear-filter: %d\n", !!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT), !!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT));
  float prio = 1; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); VkQueueFamilyProperties qf[16]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
  uint32_t fam = 0; for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { fam = i; break; }
  qi.queueFamilyIndex = fam; qi.queueCount = 1; qi.pQueuePriorities = &prio; VkPhysicalDeviceFeatures feat = {0}; feat.textureCompressionBC = VK_TRUE;
  VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qi; dci.pEnabledFeatures = &feat; VkDevice dev; CK(vkCreateDevice(pd, &dci, 0, &dev)); VkQueue q; vkGetDeviceQueue(dev, fam, 0, &q);
  size_t nblk = (size_t)BW * BH, cbytes = nblk * 16; uint8_t* host = malloc(cbytes); srand(1); for (size_t i = 0; i < cbytes; i++) host[i] = rand() & 255;   // random bytes = valid BC5 blocks
  // staging buffer with the compressed blocks
  VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = cbytes; bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT; VkBuffer stg; CK(vkCreateBuffer(dev, &bi, 0, &stg));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, stg, &mr); VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  VkDeviceMemory sm; CK(vkAllocateMemory(dev, &mai, 0, &sm)); vkBindBufferMemory(dev, stg, sm, 0); void* mp; vkMapMemory(dev, sm, 0, VK_WHOLE_SIZE, 0, &mp); memcpy(mp, host, cbytes); vkUnmapMemory(dev, sm);
  // BC5 image
  VkImageCreateInfo ii = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; ii.imageType = VK_IMAGE_TYPE_2D; ii.format = fmt; ii.extent = (VkExtent3D){W, H, 1}; ii.mipLevels = 1; ii.arrayLayers = 1; ii.samples = VK_SAMPLE_COUNT_1_BIT; ii.tiling = VK_IMAGE_TILING_OPTIMAL;
  ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT; ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; VkImage img; CK(vkCreateImage(dev, &ii, 0, &img));
  vkGetImageMemoryRequirements(dev, img, &mr); mai.allocationSize = mr.size; mai.memoryTypeIndex = find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); VkDeviceMemory im; CK(vkAllocateMemory(dev, &mai, 0, &im)); vkBindImageMemory(dev, img, im, 0);
  VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; vi.image = img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = fmt; vi.subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}; VkImageView view; CK(vkCreateImageView(dev, &vi, 0, &view));
  VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO}; si.magFilter = si.minFilter = VK_FILTER_NEAREST; si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST; si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; VkSampler smp; CK(vkCreateSampler(dev, &si, 0, &smp));
  // outputs
  size_t ob = (size_t)W * H * 8; VkBuffer ob1, ob2; bi.size = ob; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; CK(vkCreateBuffer(dev, &bi, 0, &ob1)); CK(vkCreateBuffer(dev, &bi, 0, &ob2));
  vkGetBufferMemoryRequirements(dev, ob1, &mr); mai.allocationSize = mr.size; mai.memoryTypeIndex = find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  VkDeviceMemory om1, om2; CK(vkAllocateMemory(dev, &mai, 0, &om1)); CK(vkAllocateMemory(dev, &mai, 0, &om2)); vkBindBufferMemory(dev, ob1, om1, 0); vkBindBufferMemory(dev, ob2, om2, 0);
  // pipeline
  size_t sn; uint32_t* spv = read_spv("bc5_fetch.spv", &sn); VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = sn; smi.pCode = spv; VkShaderModule sh; CK(vkCreateShaderModule(dev, &smi, 0, &sh));
  VkDescriptorSetLayoutBinding b[3] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0}, {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0}};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dli.bindingCount = 3; dli.pBindings = b; VkDescriptorSetLayout dl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 8}; VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr; VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, 0, &pl));
  VkComputePipelineCreateInfo pci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; pci.stage = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sh, "main", 0}; pci.layout = pl; VkPipeline pipe; CK(vkCreateComputePipelines(dev, 0, 1, &pci, 0, &pipe));
  VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 1; dpi.poolSizeCount = 2; dpi.pPoolSizes = ps; VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = dp; dai.descriptorSetCount = 1; dai.pSetLayouts = &dl; VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dai, &ds));
  VkDescriptorImageInfo dii = {smp, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}; VkDescriptorBufferInfo db1 = {ob1, 0, VK_WHOLE_SIZE}, db2 = {ob2, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w[3] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, 0, 0}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &db1, 0}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &db2, 0}}; vkUpdateDescriptorSets(dev, 3, w, 0, 0);
  VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex = fam; VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpi, 0, &cp)); VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cai.commandPool = cp; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1; VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
  VkCommandBufferBeginInfo bgi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bgi));
  VkImageMemoryBarrier ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}; ib.image = img; ib.subresourceRange = vi.subresourceRange; ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0, 0, 0, 1, &ib);
  VkBufferImageCopy bic = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}}; vkCmdCopyBufferToImage(cb, stg, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
  ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, 0, 0, 0, 1, &ib);
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0); int pc[2] = {W, H}; vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
  vkCmdDispatch(cb, ((uint32_t)W * H + 63) / 64, 1, 1); CK(vkEndCommandBuffer(cb));
  VkSubmitInfo sub = {VK_STRUCTURE_TYPE_SUBMIT_INFO}; sub.commandBufferCount = 1; sub.pCommandBuffers = &cb; CK(vkQueueSubmit(q, 1, &sub, 0)); CK(vkQueueWaitIdle(q));
  float *o1, *o2; vkMapMemory(dev, om1, 0, VK_WHOLE_SIZE, 0, (void**)&o1); vkMapMemory(dev, om2, 0, VK_WHOLE_SIZE, 0, (void**)&o2);
  double me1 = 0, me2 = 0; size_t bad1 = 0, bad2 = 0, n = 0;
  for (int by = 0; by < BH; by++) for (int bx = 0; bx < BW; bx++) { const uint8_t* blk = host + ((size_t)by * BW + bx) * 16;
    for (int t = 0; t < 16; t++) { int x = bx * 4 + (t & 3), y = by * 4 + (t >> 2); size_t i = (size_t)y * W + x; float r = bc4(blk, t, snorm), g = bc4(blk + 8, t, snorm);
      double e1 = fmax(fabs(o1[2 * i] - r), fabs(o1[2 * i + 1] - g)), e2 = fmax(fabs(o2[2 * i] - r), fabs(o2[2 * i + 1] - g)); me1 = fmax(me1, e1); me2 = fmax(me2, e2); bad1 += e1 > 1e-3; bad2 += e2 > 1e-3; n++; } }
  printf("texels %zu: texelFetch max|err| %.3g (%zu > 1e-3); nearest-sampler texture() max|err| %.3g (%zu > 1e-3); 1/255 = %.3g\n", n, me1, bad1, me2, bad2, 1 / 255.);
  printf("sample texel 0: ref (%.5f, %.5f)  fetch (%.5f, %.5f)\n", bc4(host, 0, snorm), bc4(host + 8, 0, snorm), o1[0], o1[1]);
  return (bad1 || bad2) ? 2 : 0;
}
