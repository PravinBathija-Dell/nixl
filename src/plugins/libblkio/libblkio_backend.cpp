/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "libblkio_backend.h"
#include <absl/log/log.h>
#include <absl/strings/str_format.h>
#include "common/nixl_log.h"
#include <cstring>
#include <cerrno>
#include <cstdlib>
#include <sstream>

// -----------------------------------------------------------------------------
// Request Handle Implementation
// -----------------------------------------------------------------------------

nixlLibblkioBackendReqH::nixlLibblkioBackendReqH(const nixl_xfer_op_t &operation,
                                                 const nixl_meta_dlist_t &local,
                                                 const nixl_meta_dlist_t &remote,
                                                 std::vector<struct blkio *> blkio_handles)
    : operation_(operation),
      local_(local),
      remote_(remote),
      blkio_handles_(std::move(blkio_handles)),
      status_(NIXL_SUCCESS) {}

nixlLibblkioBackendReqH::~nixlLibblkioBackendReqH() {
    // Clean up any hugepage bounce buffers allocated for DRAM_SEG + vhost.
    for (auto &[handle, region] : bounce_regions_) {
        blkio_unmap_mem_region(handle, &region);
        blkio_free_mem_region(handle, &region);
    }
    bounce_regions_.clear();
}

nixl_status_t
nixlLibblkioBackendReqH::prepXfer() {
    if (blkio_handles_.empty()) {
        NIXL_ERROR << "libblkio: no blkio handles";
        return NIXL_ERR_INVALID_PARAM;
    }

    if (local_.descCount() != remote_.descCount()) {
        NIXL_ERROR << absl::StrFormat("libblkio: descriptor count mismatch - local: %d, remote: %d",
                                      local_.descCount(),
                                      remote_.descCount());
        return NIXL_ERR_INVALID_PARAM;
    }

    if (static_cast<int>(blkio_handles_.size()) != remote_.descCount()) {
        NIXL_ERROR << absl::StrFormat("libblkio: handle count (%zu) != descriptor count (%d)",
                                      blkio_handles_.size(),
                                      remote_.descCount());
        return NIXL_ERR_INVALID_PARAM;
    }

    for (size_t i = 0; i < blkio_handles_.size(); i++) {
        if (!blkio_handles_[i]) {
            NIXL_ERROR << absl::StrFormat("libblkio: null blkio handle at index %zu", i);
            return NIXL_ERR_INVALID_PARAM;
        }
    }

    status_ = NIXL_SUCCESS;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibblkioBackendReqH::registerBlkioBuf(struct blkio *handle, void *buf, size_t size) {
    struct blkio_mem_region region;
    region.addr = buf;
    region.len = size;
    region.fd = -1;
    region.fd_offset = 0;

    int ret = blkio_map_mem_region(handle, &region);
    if (ret < 0) {
        NIXL_ERROR << "libblkio: blkio_map_mem_region failed";
        return NIXL_ERR_BACKEND;
    }

    registered_regions_.push_back({handle, region});
    return NIXL_SUCCESS;
}

void
nixlLibblkioBackendReqH::unregisterBlkioBufs() {
    for (auto &[handle, region] : registered_regions_) {
        blkio_unmap_mem_region(handle, &region);
    }
    registered_regions_.clear();
}

nixl_status_t
nixlLibblkioBackendReqH::postXfer() {
    for (int i = 0; i < local_.descCount(); i++) {
        const auto &local_desc = local_[i];
        const auto &remote_desc = remote_[i];
        struct blkio *handle = blkio_handles_[i];

        struct blkioq *queue = blkio_get_queue(handle, 0);
        if (!queue) {
            NIXL_ERROR << absl::StrFormat("libblkio: failed to get queue for desc %d", i);
            unregisterBlkioBufs();
            return NIXL_ERR_BACKEND;
        }

        struct blkio_completion comp;
        int ret;

        // HUGE_SEG and bounce buffers are already mapped with the device;
        // only plain DRAM_SEG (io_uring) buffers need per-I/O mapping.
        if (local_.getType() != HUGE_SEG && bounce_regions_.empty()) {
            registerBlkioBuf(handle, (void *)(local_desc.addr), local_desc.len);
        }

        if (operation_ == NIXL_READ) {
            blkioq_read(queue, remote_desc.addr, (void *)local_desc.addr, local_desc.len, &comp, 0);
        } else {
            blkioq_write(
                queue, remote_desc.addr, (void *)local_desc.addr, local_desc.len, &comp, 0);
        }

        ret = blkioq_do_io(queue, &comp, 1, 1, nullptr);
        if (ret < 0) {
            NIXL_ERROR << absl::StrFormat("libblkio: completion failed: %s", strerror(-ret));
            status_ = NIXL_ERR_BACKEND;
            unregisterBlkioBufs();
            return NIXL_ERR_BACKEND;
        }

        if (comp.ret < 0) {
            NIXL_ERROR << absl::StrFormat("libblkio: I/O error: %s", strerror(-comp.ret));
            status_ = NIXL_ERR_BACKEND;
            unregisterBlkioBufs();
            return NIXL_ERR_BACKEND;
        }
    }

    unregisterBlkioBufs();
    status_ = NIXL_SUCCESS;
    return status_;
}

nixl_status_t
nixlLibblkioBackendReqH::checkXfer() {
    return status_;
}

// -----------------------------------------------------------------------------
// Backend Engine Implementation
// -----------------------------------------------------------------------------

nixlLibblkioEngine::nixlLibblkioEngine(const nixlBackendInitParams *init_params)
    : nixlBackendEngine(init_params),
      api_type_("io_uring"),
      num_queues_(1),
      queue_size_(128),
      direct_io_(false),
      io_polling_(false),
      next_blk_reg_idx_(0) {
    const nixl_b_params_t &params = getCustomParams();

    auto api_type_it = params.find("api_type");
    if (api_type_it != params.end()) {
        const std::string &val = api_type_it->second;
        if (val == "IO_URING") {
            api_type_ = "io_uring";
        } else if (val == "VHOST_USER") {
            api_type_ = "virtio-blk-vhost-user";
        } else if (val == "VHOST_VDPA") {
            api_type_ = "virtio-blk-vhost-vdpa";
        } else {
            NIXL_WARN << absl::StrFormat(
                "libblkio: unsupported api_type '%s', defaulting to io_uring", val);
            api_type_ = "io_uring";
        }
    }

    auto polling_it = params.find("io_polling");
    if (polling_it != params.end()) {
        io_polling_ = (polling_it->second == "true" || polling_it->second == "1");
    }

    auto direct_io_it = params.find("direct_io");
    if (direct_io_it != params.end()) {
        direct_io_ = (direct_io_it->second == "true" || direct_io_it->second == "1");
    }

    auto num_queues_it = params.find("num_queues");
    if (num_queues_it != params.end()) {
        try {
            int val = std::stoi(num_queues_it->second);
            if (val > 0) num_queues_ = val;
        }
        catch (const std::exception &) {
            NIXL_WARN << absl::StrFormat("libblkio: invalid num_queues '%s', using default",
                                         num_queues_it->second);
        }
    }

    auto queue_size_it = params.find("queue_size");
    if (queue_size_it != params.end()) {
        try {
            int val = std::stoi(queue_size_it->second);
            if (val > 0) queue_size_ = val;
        }
        catch (const std::exception &) {
            NIXL_WARN << absl::StrFormat("libblkio: invalid queue_size '%s', using default",
                                         queue_size_it->second);
        }
    }

    auto rawdev_it = params.find("device_list");
    if (rawdev_it != params.end()) {
        std::stringstream ss(rawdev_it->second);
        std::string entry;
        while (std::getline(ss, entry, ',')) {
            entry.erase(0, entry.find_first_not_of(" \t"));
            entry.erase(entry.find_last_not_of(" \t") + 1);
            if (!entry.empty()) {
                // Parse entry in format "id:type:path"
                std::stringstream entry_ss(entry);
                std::string id_str, type_str, path;
                if (std::getline(entry_ss, id_str, ':') && std::getline(entry_ss, type_str, ':') &&
                    std::getline(entry_ss, path)) {
                    try {
                        uint64_t dev_id = std::stoull(id_str);
                        rawdev_map_[dev_id] = path;
                        rawdevs_.push_back(entry); // Keep for backward compatibility
                    }
                    catch (const std::exception &e) {
                        NIXL_ERROR
                            << absl::StrFormat("libblkio: invalid device id '%s' in entry '%s'",
                                               id_str.c_str(),
                                               entry.c_str());
                    }
                } else {
                    NIXL_ERROR << absl::StrFormat(
                        "libblkio: invalid device entry format '%s', expected id:type:path",
                        entry.c_str());
                }
            }
        }
        NIXL_INFO << absl::StrFormat("libblkio: parsed %zu device(s) from device_list",
                                     rawdev_map_.size());
    }

    NIXL_INFO << absl::StrFormat(
        "libblkio: initialized with api_type=%s, direct_io=%d, io_polling=%d, "
        "num_queues=%d, queue_size=%d",
        api_type_,
        direct_io_,
        io_polling_,
        num_queues_,
        queue_size_);
}

nixlLibblkioEngine::~nixlLibblkioEngine() {
    // Clean up any remaining HUGE_SEG allocations before destroying devices
    for (auto &[key, md] : registered_mem_) {
        if (md && md->blkio_allocated) {
            struct blkio *dev = getBlkioHandle(md->devId);
            if (dev) {
                blkio_free_mem_region(dev, &md->blkio_region);
            }
        }
    }
    registered_mem_.clear();

    for (auto &device : devices_) {
        if (device.handle) {
            blkio_destroy(&device.handle);
        }
    }
    devices_.clear();
}

struct blkio *
nixlLibblkioEngine::getBlkioHandle(uint64_t devId) const {
    for (const auto &dev : devices_) {
        if (dev.devId == devId) {
            return dev.handle;
        }
    }
    return nullptr;
}

uint64_t
nixlLibblkioEngine::getMemRegionAlignment(uint64_t devId) const {
    for (const auto &dev : devices_) {
        if (dev.devId == devId) {
            return dev.mem_region_alignment;
        }
    }
    return 1;
}

nixl_status_t
nixlLibblkioEngine::createBlkioDevice(const std::string &path, uint64_t devId) {
    if (getBlkioHandle(devId)) {
        return NIXL_SUCCESS;
    }

    NIXL_INFO << absl::StrFormat(
        "libblkio: creating device path=%s, devId=0x%lx, api_type=%s", path, devId, api_type_);

    BlkioDevice dev;
    dev.devId = devId;
    dev.path = path;
    dev.handle = nullptr;

    int ret = blkio_create(api_type_.c_str(), &dev.handle);
    if (ret < 0) {
        NIXL_ERROR << absl::StrFormat("libblkio: blkio_create failed: %s", strerror(-ret));
        return NIXL_ERR_BACKEND;
    }

    ret = blkio_set_str(dev.handle, "path", path.c_str());
    if (ret < 0) {
        NIXL_ERROR << absl::StrFormat("libblkio: failed to set path: %s", strerror(-ret));
        blkio_destroy(&dev.handle);
        return NIXL_ERR_BACKEND;
    }

    if (api_type_ == "io_uring") {
        if (direct_io_) {
            ret = blkio_set_bool(dev.handle, "direct", true);
            if (ret < 0) {
                NIXL_ERROR << "libblkio: failed to enable direct I/O";
                blkio_destroy(&dev.handle);
                return NIXL_ERR_BACKEND;
            }
        }
    } else if (isVhostBackend()) {
        if (num_queues_ > 1) {
            ret = blkio_set_int(dev.handle, "num-queues", num_queues_);
            if (ret < 0) {
                NIXL_WARN << absl::StrFormat(
                    "libblkio: failed to set num-queues=%d: %s", num_queues_, strerror(-ret));
            }
        }
        if (queue_size_ != 128) {
            ret = blkio_set_int(dev.handle, "queue-size", queue_size_);
            if (ret < 0) {
                NIXL_WARN << absl::StrFormat(
                    "libblkio: failed to set queue-size=%d: %s", queue_size_, strerror(-ret));
            }
        }
    } else {
        NIXL_ERROR << absl::StrFormat("libblkio: api_type '%s' is not supported", api_type_);
        blkio_destroy(&dev.handle);
        return NIXL_ERR_NOT_FOUND;
    }

    ret = blkio_connect(dev.handle);
    if (ret < 0) {
        NIXL_ERROR << absl::StrFormat("libblkio: connect failed: %s", strerror(-ret));
        blkio_destroy(&dev.handle);
        return NIXL_ERR_BACKEND;
    }

    if (io_polling_) {
        ret = blkio_set_int(dev.handle, "io-polling", 1);
        if (ret < 0) {
            NIXL_WARN << "libblkio: failed to enable I/O polling";
        }
    }

    ret = blkio_start(dev.handle);
    if (ret < 0) {
        NIXL_ERROR << absl::StrFormat("libblkio: start failed: %s", strerror(-ret));
        blkio_destroy(&dev.handle);
        return NIXL_ERR_BACKEND;
    }

    uint64_t capacity = 0;
    ret = blkio_get_uint64(dev.handle, "capacity", &capacity);
    if (ret < 0) {
        NIXL_WARN << absl::StrFormat("libblkio: failed to get capacity: %s", strerror(-ret));
        capacity = 0;
    }
    dev.capacity = capacity;

    uint64_t mra = 1;
    ret = blkio_get_uint64(dev.handle, "mem-region-alignment", &mra);
    if (ret < 0) {
        NIXL_WARN << absl::StrFormat("libblkio: failed to get mem-region-alignment: %s",
                                     strerror(-ret));
        mra = 1;
    }
    dev.mem_region_alignment = mra;

    devices_.push_back(dev);

    NIXL_INFO << absl::StrFormat(
        "libblkio: device created successfully, capacity=%lu bytes, mem-region-alignment=%lu",
        capacity,
        mra);

    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibblkioEngine::registerMem(const nixlBlobDesc &mem,
                                const nixl_mem_t &nixl_mem,
                                nixlBackendMD *&out) {
    out = nullptr;

    if (nixl_mem != DRAM_SEG && nixl_mem != BLK_SEG && nixl_mem != HUGE_SEG) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    NIXL_DEBUG << absl::StrFormat("libblkio: registerMem devId=0x%lx, addr=0x%lx, len=0x%lx, "
                                  "type=%d, meta=%s",
                                  mem.devId,
                                  mem.addr,
                                  mem.len,
                                  nixl_mem,
                                  mem.metaInfo);

    if (nixl_mem == BLK_SEG) {
        std::string devpath;
        if (rawdev_map_.empty()) {
            // Try metaInfo fallback first
            if (!mem.metaInfo.empty()) {
                devpath = mem.metaInfo;
                NIXL_DEBUG << absl::StrFormat("libblkio: using metaInfo device path: %s", devpath);
            } else {
                // Try environment variable fallback
                const char *env_path = std::getenv("NIXL_LIBBLKIO_PATH");
                if (env_path && *env_path != '\0') {
                    devpath = env_path;
                    NIXL_DEBUG << absl::StrFormat("libblkio: using NIXL_LIBBLKIO_PATH: %s",
                                                  devpath);
                } else {
                    NIXL_ERROR << "libblkio: no devices in device_list, metaInfo empty, and "
                                  "NIXL_LIBBLKIO_PATH not set";
                    return NIXL_ERR_INVALID_PARAM;
                }
            }
        } else {
            // Use device_list resolution by devId
            auto it = rawdev_map_.find(mem.devId);
            if (it == rawdev_map_.end()) {
                NIXL_ERROR << absl::StrFormat("libblkio: device id 0x%lx not found in device_list",
                                              mem.devId);
                return NIXL_ERR_NOT_FOUND;
            }
            devpath = it->second;
            NIXL_DEBUG << absl::StrFormat("libblkio: devId=0x%lx -> %s", mem.devId, devpath);
        }

        nixl_status_t status = createBlkioDevice(devpath, mem.devId);
        if (status != NIXL_SUCCESS) {
            return status;
        }

        out = new nixlLibblkioBackendMD(nixl_mem, mem.addr, mem.len, mem.devId);
        return NIXL_SUCCESS;
    }

    if (nixl_mem == HUGE_SEG) {
        // HUGE_SEG requires a blkio device handle for blkio_alloc_mem_region.
        struct blkio *dev = getBlkioHandle(mem.devId);
        if (!dev) {
            NIXL_ERROR << absl::StrFormat(
                "libblkio: HUGE_SEG registration requires BLK_SEG device for devId=0x%lx "
                "to be registered first",
                mem.devId);
            return NIXL_ERR_NOT_FOUND;
        }

        // Round up to mem-region-alignment for the device.
        const uint64_t align = getMemRegionAlignment(mem.devId);
        uint64_t alloc_len = mem.len;
        if (align > 1) {
            alloc_len = (alloc_len + align - 1) & ~(align - 1);
        }

        struct blkio_mem_region region;
        int ret = blkio_alloc_mem_region(dev, &region, alloc_len);
        if (ret != 0) {
            NIXL_ERROR << absl::StrFormat("libblkio: blkio_alloc_mem_region failed: %s",
                                          strerror(-ret));
            return NIXL_ERR_BACKEND;
        }

        // Share the hugepage allocation with the vhost device so it can
        // translate guest physical addresses during I/O.
        ret = blkio_map_mem_region(dev, &region);
        if (ret != 0) {
            NIXL_ERROR << absl::StrFormat("libblkio: blkio_map_mem_region failed for HUGE_SEG: %s",
                                          strerror(-ret));
            blkio_free_mem_region(dev, &region);
            return NIXL_ERR_BACKEND;
        }

        // Copy data from the user buffer to the hugepage allocation if present
        if (mem.addr != 0) {
            memcpy(region.addr, reinterpret_cast<void *>(mem.addr), mem.len);
        }

        auto *md = new nixlLibblkioBackendMD(nixl_mem, mem.addr, mem.len, mem.devId);
        md->blkio_allocated = true;
        md->blkio_region = region;

        // Track the allocation so prepXfer can remap addresses
        registered_mem_[std::make_pair(mem.devId, mem.addr)] = md;

        NIXL_INFO << absl::StrFormat("libblkio: HUGE_SEG allocated %zu bytes at %p for devId=0x%lx",
                                     mem.len,
                                     region.addr,
                                     mem.devId);

        out = md;
        return NIXL_SUCCESS;
    }

    // DRAM_SEG - no special handling needed
    out = new nixlLibblkioBackendMD(nixl_mem, mem.addr, mem.len, mem.devId);
    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibblkioEngine::deregisterMem(nixlBackendMD *meta) {
    if (!meta) {
        return NIXL_SUCCESS;
    }

    auto *md = static_cast<nixlLibblkioBackendMD *>(meta);

    if (md->blkio_allocated && md->memType == HUGE_SEG) {
        // Remove from registered_mem_ tracking
        registered_mem_.erase(std::make_pair(md->devId, md->original_addr));

        struct blkio *dev = getBlkioHandle(md->devId);
        if (dev) {
            blkio_unmap_mem_region(dev, &md->blkio_region);
            blkio_free_mem_region(dev, &md->blkio_region);
        } else {
            NIXL_WARN << "libblkio: device gone before HUGE_SEG could be freed";
        }
    }

    delete md;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibblkioEngine::prepXfer(const nixl_xfer_op_t &operation,
                             const nixl_meta_dlist_t &local,
                             const nixl_meta_dlist_t &remote,
                             const std::string &remote_agent,
                             nixlBackendReqH *&handle,
                             const nixl_opt_b_args_t *opt_args) const {
    handle = nullptr;

    if (!remote_agent.empty() && remote_agent != localAgent) {
        NIXL_ERROR << absl::StrFormat(
            "libblkio: remote agent mismatch: expected %s or empty, got %s",
            localAgent,
            remote_agent);
        return NIXL_ERR_INVALID_PARAM;
    }

    if (local.getType() != DRAM_SEG && local.getType() != HUGE_SEG) {
        NIXL_ERROR << absl::StrFormat("libblkio: local must be DRAM_SEG or HUGE_SEG, got %d",
                                      local.getType());
        return NIXL_ERR_INVALID_PARAM;
    }

    if (remote.getType() != BLK_SEG) {
        NIXL_ERROR << absl::StrFormat("libblkio: remote must be BLK_SEG, got %d", remote.getType());
        return NIXL_ERR_INVALID_PARAM;
    }

    // For HUGE_SEG, remap user-supplied addresses to the hugepage allocations
    nixl_meta_dlist_t mapped_local = local;
    std::vector<std::pair<struct blkio *, blkio_mem_region>> bounce_regions;

    if (local.getType() == HUGE_SEG) {
        mapped_local = nixl_meta_dlist_t(HUGE_SEG, 0);
        for (int i = 0; i < local.descCount(); i++) {
            const auto &desc = local[i];
            auto key = std::make_pair(desc.devId, desc.addr);
            auto it = registered_mem_.find(key);
            if (it == registered_mem_.end()) {
                NIXL_ERROR << absl::StrFormat(
                    "libblkio: HUGE_SEG address 0x%lx not found for devId=0x%lx",
                    desc.addr,
                    desc.devId);
                return NIXL_ERR_NOT_FOUND;
            }
            nixlMetaDesc mapped;
            mapped.addr = reinterpret_cast<uintptr_t>(it->second->blkio_region.addr);
            mapped.len = desc.len;
            mapped.devId = desc.devId;
            mapped_local.addDesc(mapped);
        }
    } else if (local.getType() == DRAM_SEG && isVhostBackend()) {
        // Vhost backends cannot use arbitrary DRAM buffers for I/O.
        // Allocate hugepage bounce buffers and remap addresses so the
        // device can access the data through shared memory regions.
        mapped_local = nixl_meta_dlist_t(DRAM_SEG, 0);
        for (int i = 0; i < local.descCount(); i++) {
            const auto &desc = local[i];
            struct blkio *h = getBlkioHandle(remote[i].devId);
            if (!h) {
                // Clean up already-allocated bounce regions
                for (auto &[bh, br] : bounce_regions) {
                    blkio_unmap_mem_region(bh, &br);
                    blkio_free_mem_region(bh, &br);
                }
                NIXL_ERROR << absl::StrFormat(
                    "libblkio: no handle for devId=0x%lx for bounce alloc", remote[i].devId);
                return NIXL_ERR_NOT_FOUND;
            }

            // Round up to the device's mem-region-alignment so that
            // blkio_alloc_mem_region succeeds for vhost backends.
            const uint64_t align = getMemRegionAlignment(remote[i].devId);
            uint64_t alloc_len = desc.len;
            if (align > 1) {
                alloc_len = (alloc_len + align - 1) & ~(align - 1);
            }

            struct blkio_mem_region region;
            int ret = blkio_alloc_mem_region(h, &region, alloc_len);
            if (ret != 0) {
                for (auto &[bh, br] : bounce_regions) {
                    blkio_unmap_mem_region(bh, &br);
                    blkio_free_mem_region(bh, &br);
                }
                NIXL_ERROR << absl::StrFormat("libblkio: bounce blkio_alloc_mem_region failed: %s",
                                              strerror(-ret));
                return NIXL_ERR_BACKEND;
            }

            ret = blkio_map_mem_region(h, &region);
            if (ret != 0) {
                blkio_free_mem_region(h, &region);
                for (auto &[bh, br] : bounce_regions) {
                    blkio_unmap_mem_region(bh, &br);
                    blkio_free_mem_region(bh, &br);
                }
                NIXL_ERROR << absl::StrFormat("libblkio: bounce blkio_map_mem_region failed: %s",
                                              strerror(-ret));
                return NIXL_ERR_BACKEND;
            }

            bounce_regions.push_back({h, region});

            nixlMetaDesc mapped;
            mapped.addr = reinterpret_cast<uintptr_t>(region.addr);
            mapped.len = desc.len;
            mapped.devId = desc.devId;
            mapped_local.addDesc(mapped);
        }
    }

    std::vector<struct blkio *> handles;
    for (int i = 0; i < remote.descCount(); i++) {
        struct blkio *h = getBlkioHandle(remote[i].devId);
        if (!h) {
            NIXL_ERROR << absl::StrFormat(
                "libblkio: no handle for devId=0x%lx at index %d", remote[i].devId, i);
            return NIXL_ERR_NOT_FOUND;
        }
        handles.push_back(h);
    }

    try {
        auto req = std::make_unique<nixlLibblkioBackendReqH>(
            operation, mapped_local, remote, std::move(handles));
        if (!bounce_regions.empty()) {
            req->setBounceRegions(std::move(bounce_regions));
        }
        nixl_status_t status = req->prepXfer();
        if (status != NIXL_SUCCESS) {
            return status;
        }
        handle = req.release();
        return NIXL_SUCCESS;
    }
    catch (const std::exception &e) {
        // Clean up bounce regions on exception
        for (auto &[bh, br] : bounce_regions) {
            blkio_unmap_mem_region(bh, &br);
            blkio_free_mem_region(bh, &br);
        }
        NIXL_ERROR << absl::StrFormat("libblkio: exception in prepXfer: %s", e.what());
        return NIXL_ERR_BACKEND;
    }
}

nixl_status_t
nixlLibblkioEngine::postXfer(const nixl_xfer_op_t &operation,
                             const nixl_meta_dlist_t &local,
                             const nixl_meta_dlist_t &remote,
                             const std::string &remote_agent,
                             nixlBackendReqH *&handle,
                             const nixl_opt_b_args_t *opt_args) const {
    if (!handle) {
        return NIXL_ERR_INVALID_PARAM;
    }
    auto *req = static_cast<nixlLibblkioBackendReqH *>(handle);
    const auto &bounce = req->bounceRegions();
    bool using_bounce = !bounce.empty();

    // Copy user data into hugepage buffers before I/O for WRITE operations.
    if (operation == NIXL_WRITE) {
        if (local.getType() == HUGE_SEG) {
            for (int i = 0; i < local.descCount(); i++) {
                auto key = std::make_pair(local[i].devId, local[i].addr);
                auto it = registered_mem_.find(key);
                if (it != registered_mem_.end() && it->second->blkio_allocated) {
                    memcpy(it->second->blkio_region.addr,
                           reinterpret_cast<const void *>(local[i].addr),
                           local[i].len);
                }
            }
        } else if (using_bounce) {
            for (int i = 0; i < local.descCount(); i++) {
                memcpy(bounce[i].second.addr,
                       reinterpret_cast<const void *>(local[i].addr),
                       local[i].len);
            }
        }
    }

    nixl_status_t status = req->postXfer();

    // Copy data from hugepage buffers back to user buffers after READ.
    if (status == NIXL_SUCCESS && operation == NIXL_READ) {
        if (local.getType() == HUGE_SEG) {
            for (int i = 0; i < local.descCount(); i++) {
                auto key = std::make_pair(local[i].devId, local[i].addr);
                auto it = registered_mem_.find(key);
                if (it != registered_mem_.end() && it->second->blkio_allocated) {
                    memcpy(reinterpret_cast<void *>(local[i].addr),
                           it->second->blkio_region.addr,
                           local[i].len);
                }
            }
        } else if (using_bounce) {
            for (int i = 0; i < local.descCount(); i++) {
                memcpy(
                    reinterpret_cast<void *>(local[i].addr), bounce[i].second.addr, local[i].len);
            }
        }
    }

    return status;
}

nixl_status_t
nixlLibblkioEngine::checkXfer(nixlBackendReqH *handle) const {
    if (!handle) {
        return NIXL_ERR_INVALID_PARAM;
    }
    auto *req = static_cast<nixlLibblkioBackendReqH *>(handle);
    return req->checkXfer();
}

nixl_status_t
nixlLibblkioEngine::releaseReqH(nixlBackendReqH *handle) const {
    if (!handle) {
        return NIXL_ERR_INVALID_PARAM;
    }
    delete handle;
    return NIXL_SUCCESS;
}
