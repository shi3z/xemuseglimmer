// Vulkan compute micro-benchmark on an Intel Xe2 GPU: FP16 load / INT4 sw decode / BC5 sw decode / BC5 texture-unit decode, contiguous vs random-block access, several working-set sizes.
// Reference values for ANOTHER HARDWARE (Intel texture unit), not a substitute for NVIDIA tex2D. usage: ./bench <physical device index> [reps=30]
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
static double now_ms(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec*1e-6;}
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d vk error %d\n", __FILE__, __LINE__, r_); exit(1);} } while (0)
static VkPhysicalDevice pd; static VkDevice dev; static VkQueue q; static uint32_t fam;
static uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want) { VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i; fprintf(stderr, "no mem type\n"); exit(1); }
static VkBuffer mkbuf(size_t sz, VkBufferUsageFlags u, VkMemoryPropertyFlags mf, VkDeviceMemory* mem) { VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = sz; bi.usage = u; VkBuffer b; CK(vkCreateBuffer(dev, &bi, 0, &b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr); VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ma.allocationSize = mr.size; ma.memoryTypeIndex = find_mem(mr.memoryTypeBits, mf); CK(vkAllocateMemory(dev, &ma, 0, mem)); vkBindBufferMemory(dev, b, *mem, 0); return b; }
static uint32_t* read_spv(const char* p, size_t* n) { FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET); uint32_t* b = malloc(*n); if (fread(b, 1, *n, f) != *n) exit(1); fclose(f); return b; }
static int cmpf(const void* a, const void* b) { float x = *(float*)a, y = *(float*)b; return (x > y) - (x < y); }
static void oneshot(VkCommandPool cp, void (*rec)(VkCommandBuffer, void*), void* ud) { VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = cp; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1; VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ca, &cb));
  VkCommandBufferBeginInfo bg = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bg)); rec(cb, ud); CK(vkEndCommandBuffer(cb)); VkSubmitInfo s = {VK_STRUCTURE_TYPE_SUBMIT_INFO}; s.commandBufferCount = 1; s.pCommandBuffers = &cb; CK(vkQueueSubmit(q, 1, &s, 0)); CK(vkQueueWaitIdle(q)); vkFreeCommandBuffers(dev, cp, 1, &cb); }
typedef struct { VkImage img; VkBuffer stg; int W, H; } UpCtx;
static void rec_upload(VkCommandBuffer cb, void* u) { UpCtx* c = u; VkImageMemoryBarrier ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}; ib.image = c->img; ib.subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}; ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0, 0, 0, 1, &ib);
  VkBufferImageCopy bic = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {c->W, c->H, 1}}; vkCmdCopyBufferToImage(cb, c->stg, c->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
  ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT; vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, 0, 0, 0, 1, &ib); }
int main(int argc, char** argv) {
  int reps_ = 0; int devi = argc > 1 ? atoi(argv[1]) : 0; int reps = argc > 2 ? atoi(argv[2]) : 30;
  VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_1; VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &ai; VkInstance inst; CK(vkCreateInstance(&ici, 0, &inst));
  uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, 0); VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &nd, pds); pd = pds[devi]; VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp);
  VkPhysicalDeviceSubgroupProperties sgp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES}; VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; p2.pNext = &sgp; vkGetPhysicalDeviceProperties2(pd, &p2);
  printf("# device[%d] %s, timestampPeriod %.3f ns, subgroup size %u, maxImageDimension2D %u\n", devi, pp.deviceName, pp.limits.timestampPeriod, sgp.subgroupSize, pp.limits.maxImageDimension2D);
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); VkQueueFamilyProperties qf[16]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf); fam = 0; for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { fam = i; break; }
  float prio = 1; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueFamilyIndex = fam; qi.queueCount = 1; qi.pQueuePriorities = &prio; VkPhysicalDeviceFeatures feat = {0}; feat.textureCompressionBC = VK_TRUE;
  VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qi; dci.pEnabledFeatures = &feat; CK(vkCreateDevice(pd, &dci, 0, &dev)); vkGetDeviceQueue(dev, fam, 0, &q);
  VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex = fam; VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpi, 0, &cp));
  VkDescriptorSetLayoutBinding bnd[3] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0}, {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0}};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dli.bindingCount = 3; dli.pBindings = bnd; VkDescriptorSetLayout dl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16}; VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr; VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, 0, &pl));
  VkPipeline pipes[5]; for (int m = 0; m < 5; m++) { char f[32]; snprintf(f, 32, "bench%d.spv", m); size_t sn; uint32_t* spv = read_spv(f, &sn); VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = sn; smi.pCode = spv; VkShaderModule sh; CK(vkCreateShaderModule(dev, &smi, 0, &sh));
    VkComputePipelineCreateInfo pci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; pci.stage = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sh, "main", 0}; pci.layout = pl; CK(vkCreateComputePipelines(dev, 0, 1, &pci, 0, &pipes[m])); }
  VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO}; si.magFilter = si.minFilter = VK_FILTER_NEAREST; si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; VkSampler smp; CK(vkCreateSampler(dev, &si, 0, &smp));
  VkQueryPoolCreateInfo qpi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2 * 64; VkQueryPool qp; CK(vkCreateQueryPool(dev, &qpi, 0, &qp));
  printf("mode,pattern,ws_mib_compressed,fp16_equiv_mib,stored_mib,median_ms,min_ms,max_ms,GBps_stored_bytes,Gvalues_per_s,gpu_timestamp_ms_per_dispatch_lastbatch\n");
  const char* mn[5] = {"fp16_load", "int4_sw", "bc5_sw", "bc5_hw_tex(texelFetch x16)", "bc5_hw_gather(x8)"}; double bpb[5] = {64, 16, 16, 16, 16};
  uint32_t sizes_mib[] = {1, 4, 16, 64, 256};
  for (int si_ = 0; si_ < 5; si_++) {
    size_t nblocks = (size_t)sizes_mib[si_] * 1024 * 1024 / 16; uint32_t wb = nblocks < 4096 ? (uint32_t)nblocks : 4096, hb = nblocks / wb; int W = wb * 4, H = hb * 4;
    if ((uint32_t)H > pp.limits.maxImageDimension2D) { printf("# skip %u MiB: image too tall\n", sizes_mib[si_]); continue; }
    size_t cbytes = nblocks * 16; uint8_t* host = malloc(cbytes); srand(3); for (size_t i = 0; i < cbytes; i++) host[i] = rand() & 255;
    VkDeviceMemory sm, dm4, dm16, om, im; VkBuffer stg = mkbuf(cbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &sm); void* mp; vkMapMemory(dev, sm, 0, VK_WHOLE_SIZE, 0, &mp); memcpy(mp, host, cbytes);
    VkBuffer b16 = mkbuf(cbytes * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dm16); VkBuffer b4 = mkbuf(cbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &dm4);
    VkBuffer bo = mkbuf(nblocks * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &om);
    // fill device buffers: BC5/INT4 data = random bytes; fp16 buffer = random bytes too (values irrelevant for a load benchmark; NaN/denormal arithmetic cost is a caveat noted in the README)
    { VkBufferCopy cc = {0, 0, cbytes}; struct { VkBuffer s, d; VkBufferCopy c; } u = {stg, b4, cc}; void rec(VkCommandBuffer cb, void* x) { __typeof__(u)* p = x; vkCmdCopyBuffer(cb, p->s, p->d, 1, &p->c); } oneshot(cp, rec, &u);
      for (int k = 0; k < 4; k++) { VkBufferCopy c4 = {0, (size_t)k * cbytes, cbytes}; struct { VkBuffer s, d; VkBufferCopy c; } u4 = {stg, b16, c4}; oneshot(cp, rec, &u4); } }
    VkImageCreateInfo ii = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; ii.imageType = VK_IMAGE_TYPE_2D; ii.format = VK_FORMAT_BC5_UNORM_BLOCK; ii.extent = (VkExtent3D){W, H, 1}; ii.mipLevels = 1; ii.arrayLayers = 1; ii.samples = VK_SAMPLE_COUNT_1_BIT; ii.tiling = VK_IMAGE_TILING_OPTIMAL; ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT; ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; VkImage img; CK(vkCreateImage(dev, &ii, 0, &img));
    VkMemoryRequirements mr; vkGetImageMemoryRequirements(dev, img, &mr); VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ma.allocationSize = mr.size; ma.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); CK(vkAllocateMemory(dev, &ma, 0, &im)); vkBindImageMemory(dev, img, im, 0);
    UpCtx uc = {img, stg, W, H}; oneshot(cp, rec_upload, &uc);
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; vi.image = img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = ii.format; vi.subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}; VkImageView view; CK(vkCreateImageView(dev, &vi, 0, &view));
    for (int rnd = 0; rnd < 2; rnd++) for (int m = 0; m < 5; m++) {
      VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 1; dpi.poolSizeCount = 2; dpi.pPoolSizes = ps; VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
      VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = dp; dai.descriptorSetCount = 1; dai.pSetLayouts = &dl; VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dai, &ds));
      VkDescriptorImageInfo dii = {smp, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}; VkDescriptorBufferInfo d1 = {m == 0 ? b16 : b4, 0, VK_WHOLE_SIZE}, d2 = {bo, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet w[3] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, 0, 0}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d1, 0}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d2, 0}}; vkUpdateDescriptorSets(dev, 3, w, 0, 0);
      // record: 3 warm-ups + reps timed dispatches (each with its own timestamp pair)
      VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = cp; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1; VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ca, &cb));
      VkCommandBufferBeginInfo bg = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bg)); vkCmdResetQueryPool(cb, qp, 0, 128); vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[m]); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
      uint32_t pc[4] = {(uint32_t)nblocks, wb, (uint32_t)rnd, 2654435761u | 1u}; vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc); uint32_t groups = (nblocks + 63) / 64;
      VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      for (int r = 0; r < 3; r++) { vkCmdDispatch(cb, groups, 1, 1); vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0); }
      if (reps > 60) reps = 60;
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, 0);
      for (int r = 0; r < reps; r++) { vkCmdDispatch(cb, groups, 1, 1); vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0); }
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, 1);
      CK(vkEndCommandBuffer(cb)); VkSubmitInfo s = {VK_STRUCTURE_TYPE_SUBMIT_INFO}; s.commandBufferCount = 1; s.pCommandBuffers = &cb;
      // timing = wall clock around a batch of `reps` back-to-back dispatches (submit..queue idle) / reps, median of 7 batches; the 3 warm-ups above ran inside the first batch only -> discard batch 0.
      float ms[8]; double ts_ms = -1;
      for (int bI = 0; bI < 8; bI++) { double t0 = now_ms(); CK(vkQueueSubmit(q, 1, &s, 0)); CK(vkQueueWaitIdle(q)); double w = now_ms() - t0; if (bI > 0) ms[bI - 1] = (float)(w / (reps + 3)); }
      { uint64_t ts[2]; CK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)); ts_ms = (double)(ts[1] - ts[0]) * pp.limits.timestampPeriod * 1e-6 / (reps + 3); }
      qsort(ms, 7, sizeof(float), cmpf); float med = ms[3]; reps_ = 7; double wall_per = ts_ms;
      double stored = nblocks * bpb[m] / 1048576.0; printf("%s,%s,%u,%u,%.1f,%.4f,%.4f,%.4f,%.1f,%.2f,%.4f\n", mn[m], rnd ? "random_block" : "contiguous", sizes_mib[si_], sizes_mib[si_] * 4, stored, med, ms[0], ms[6], nblocks * bpb[m] / (med * 1e-3) / 1e9, nblocks * 32.0 / (med * 1e-3) / 1e9, wall_per); fflush(stdout);
      vkFreeCommandBuffers(dev, cp, 1, &cb); vkDestroyDescriptorPool(dev, dp, 0);
    }
    vkDestroyImageView(dev, view, 0); vkDestroyImage(dev, img, 0); vkFreeMemory(dev, im, 0); vkDestroyBuffer(dev, stg, 0); vkDestroyBuffer(dev, b16, 0); vkDestroyBuffer(dev, b4, 0); vkDestroyBuffer(dev, bo, 0); vkFreeMemory(dev, sm, 0); vkFreeMemory(dev, dm16, 0); vkFreeMemory(dev, dm4, 0); vkFreeMemory(dev, om, 0); free(host);
  }
  return 0;
}
