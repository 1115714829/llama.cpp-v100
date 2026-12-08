#pragma once

// ggml-backend internal header

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    #define GGML_BACKEND_API_VERSION 3

    //
    // Backend buffer type
    //

    struct ggml_backend_buffer_type_i {
        const char *          (*get_name)        (ggml_backend_buffer_type_t buft);
        // allocate a buffer of this type
        ggml_backend_buffer_t (*alloc_buffer)    (ggml_backend_buffer_type_t buft, size_t size);
        // (optional) allocate tensors from a list into a buffer of this type (defaults to alloc_buffer + linear allocator)
        ggml_backend_buffer_t (*alloc_buffer_n)  (ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
        // tensor alignment
        size_t                (*get_alignment)   (ggml_backend_buffer_type_t buft);
        // (optional) max buffer size that can be allocated (defaults to SIZE_MAX)
        size_t                (*get_max_size)    (ggml_backend_buffer_type_t buft);
        // (optional) data size needed to allocate the tensor, including padding (defaults to ggml_nbytes)
        size_t                (*get_alloc_size)  (ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
        // (optional) total data size needed to allocate the given tensors, including padding and splitting (defaults to per-tensor get_alloc_size)
        size_t                (*get_alloc_size_n)(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
        // (optional) check if tensor data is in host memory and uses standard ggml tensor layout (defaults to false)
        bool                  (*is_host)         (ggml_backend_buffer_type_t buft);
    };

    struct ggml_backend_buffer_type {
        struct ggml_backend_buffer_type_i  iface;
        ggml_backend_dev_t device;
        void * context;
    };

    // [TAG_ALLOC_SIZE_EXPAND]
    // returns true for ops that may require additional memory for fleeting data on some backends,
    // i.e. the backend buffer type's get_alloc_size may return more than ggml_nbytes for the output tensor
    GGML_API bool ggml_op_alloc_size_may_expand(enum ggml_op op);

    //
    // Backend buffer
    //

    struct ggml_backend_buffer_i {
        // (optional) free the buffer
        void         (*free_buffer)  (ggml_backend_buffer_t buffer);
        // base address of the buffer
        void *       (*get_base)     (ggml_backend_buffer_t buffer);
        // (optional) initialize a tensor in the buffer (eg. add tensor extras)
        enum ggml_status (*init_tensor)(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor);
        // tensor data access
        void         (*memset_tensor)(ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor,     uint8_t value, size_t offset, size_t size);
        void         (*set_tensor)   (ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
        void         (*get_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
        // (optional) 2d data copies
        void         (*set_tensor_2d)(ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        void         (*get_tensor_2d)(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

        // (optional) tensor copy: dst is in the buffer, src may be in any buffer, including buffers from a different backend (return false if not supported)
        bool         (*cpy_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst);
        // clear the entire buffer
        void         (*clear)        (ggml_backend_buffer_t buffer, uint8_t value);
        // (optional) reset any internal state due to tensor initialization, such as tensor extras
        void         (*reset)        (ggml_backend_buffer_t buffer);
    };

    struct ggml_backend_buffer {
        struct ggml_backend_buffer_i  iface;
        ggml_backend_buffer_type_t    buft;
        void * context;
        size_t size;
        enum ggml_backend_buffer_usage usage;
    };

    GGML_API ggml_backend_buffer_t ggml_backend_buffer_init(
                   ggml_backend_buffer_type_t buft,
            struct ggml_backend_buffer_i      iface,
                   void *                     context,
                   size_t                     size);

    // do not use directly, use ggml_backend_tensor_copy instead
    GGML_API bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst);

    typedef bool (*ggml_common_block)(void *, ggml_backend_buffer_type_t, size_t, ggml_backend_buffer_t *, bool);
    GGML_API void ggml_backend_set_allocator(ggml_common_block fn, void * user);
    GGML_API bool ggml_core_column(ggml_backend_buffer_type_t type, size_t size, ggml_backend_buffer_t * out);
    GGML_API bool ggml_open_field(ggml_backend_buffer_type_t type, size_t size, ggml_backend_buffer_t * out);
    GGML_API bool ggml_normal_item(void);
    GGML_API bool ggml_outer_cell(void);
    GGML_API void ggml_current_group(bool enabled);
    GGML_API void ggml_backend_meta_set_shared_backends(ggml_backend_t const * backends, size_t count);
    GGML_API void ggml_backend_meta_set_shared_mapped_tensors(const struct ggml_tensor * const * tensors, size_t count);
    GGML_API void ggml_backend_meta_reset_graphs(ggml_backend_t backend);

    // multi-buffer
    // buffer that contains a collection of buffers
    GGML_API ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers);
    GGML_API bool                  ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer);
    GGML_API void                  ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);
    GGML_API void                  ggml_backend_meta_buffer_set_usage (ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);

    //
    // Backend (meta)
    //

    GGML_API bool ggml_backend_is_meta       (ggml_backend_t backend);
    GGML_API bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf);
    GGML_API bool ggml_backend_buft_is_meta  (ggml_backend_buffer_type_t buft);

    void ggml_backend_meta_begin_submission(size_t bound, size_t * previous_bound, uint64_t * previous_epoch);
    void ggml_backend_meta_end_submission(size_t previous_bound, uint64_t previous_epoch);
    int ggml_backend_meta_set_descriptor_lane(int lane);

    GGML_API struct ggml_tensor * ggml_next_column(const struct ggml_tensor * tensor, size_t rank);
    typedef bool (*ggml_left_cell)(void *, int axis, size_t logical, size_t physical, size_t count);
    GGML_API bool ggml_single_pool(const struct ggml_tensor * tensor, size_t rank,
            ggml_left_cell emit, void * user);
    GGML_API size_t         ggml_backend_meta_n_backends    (ggml_backend_t meta_backend);
    GGML_API ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index);

    //
    // Backend (stream)
    //

    // passed to graph_optimize so the backend can add allocation dependencies:
    // if the backend executes parts of the graph out of order (e.g. on concurrent streams),
    // it must keep the affected tensors allocated until a node where execution is known to have joined
    struct ggml_backend_graph_optimize_params {
        // keep `tensor` allocated at least until `until` (a node of the same graph) has been computed
        // can be called multiple times for the same tensor: the longest lifetime applies
        void (*add_alloc_dep)(void * user_data, struct ggml_tensor * tensor, struct ggml_tensor * until);
        void * user_data;
    };

    typedef void (*ggml_backend_graph_optimize_fusion_deps_t)(struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params);

    struct ggml_backend_pipeline_peer_item {
        ggml_backend_t backend_dst;
        const struct ggml_tensor * src;
        struct ggml_tensor * dst;
        ggml_backend_event_t dst_slot;
    };

    typedef bool (*ggml_backend_pipeline_peer_transfer_t)(ggml_backend_t,
            const struct ggml_backend_pipeline_peer_item *, size_t, size_t, size_t, ggml_backend_event_t);

    struct ggml_backend_i {
        const char * (*get_name)(ggml_backend_t backend);

        void (*free)(ggml_backend_t backend);

        // (optional) asynchronous tensor data access
        void (*set_tensor_async)   (ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
        void (*get_tensor_async)   (ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
        void (*set_tensor_2d_async)(ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        void (*get_tensor_2d_async)(ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        bool (*cpy_tensor_async)(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst);

        // (optional) complete all pending operations (required if the backend supports async operations)
        void (*synchronize)(ggml_backend_t backend);

        // (optional) graph plans (not used currently)
        // compute graph with a plan
        ggml_backend_graph_plan_t (*graph_plan_create) (ggml_backend_t backend, const struct ggml_cgraph * cgraph);
        void                      (*graph_plan_free)   (ggml_backend_t backend, ggml_backend_graph_plan_t plan);
        // update the plan with a new graph - this should be faster than creating a new plan when the graph has the same topology
        void                      (*graph_plan_update) (ggml_backend_t backend, ggml_backend_graph_plan_t plan, const struct ggml_cgraph * cgraph);
        // compute the graph with the plan
        enum ggml_status          (*graph_plan_compute)(ggml_backend_t backend, ggml_backend_graph_plan_t plan);

        // compute graph (always async if supported by the backend)
        enum ggml_status          (*graph_compute)     (ggml_backend_t backend, struct ggml_cgraph * cgraph);

        // (optional) event synchronization
        // record an event on this stream
        void (*event_record)(ggml_backend_t backend, ggml_backend_event_t event);
        // wait for an event on on a different stream
        void (*event_wait)  (ggml_backend_t backend, ggml_backend_event_t event);

        // (optional) sort/optimize the nodes in the graph
        void                      (*graph_optimize)    (ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params);
    };

    struct ggml_backend {
        ggml_guid_t guid;
        struct ggml_backend_i iface;
        ggml_backend_dev_t device;
        void * context;
    };

    struct ggml_backend_event {
        struct ggml_backend_device * device;
        void * context;
    };

    //
    // Backend device
    //

    // Note: if additional properties are needed, we should add a struct with all of them
    //       the current functions to obtain the properties can remain, since they are more convenient for often used properties
    struct ggml_backend_device_i {
        // device name: short identifier for this device, such as "CPU" or "CUDA0"
        const char * (*get_name)(ggml_backend_dev_t dev);

        // device description: short informative description of the device, could be the model name
        const char * (*get_description)(ggml_backend_dev_t dev);

        // device memory in bytes: 0 bytes to indicate no memory to report
        void         (*get_memory)(ggml_backend_dev_t dev, size_t * free, size_t * total);

        // device type
        enum ggml_backend_dev_type (*get_type)(ggml_backend_dev_t dev);

        // device properties
        void (*get_props)(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props);

        // backend (stream) initialization
        ggml_backend_t (*init_backend)(ggml_backend_dev_t dev, const char * params);

        // preferred buffer type
        ggml_backend_buffer_type_t (*get_buffer_type)(ggml_backend_dev_t dev);

        // (optional) host buffer type (in system memory, typically this is a pinned memory buffer for faster transfers between host and device)
        ggml_backend_buffer_type_t (*get_host_buffer_type)(ggml_backend_dev_t dev);

        // (optional) buffer from pointer: create a buffer from a host pointer (useful for memory mapped models and importing data from other libraries)
        ggml_backend_buffer_t (*buffer_from_host_ptr)(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size);

        // check if the backend can compute an operation
        bool (*supports_op)(ggml_backend_dev_t dev, const struct ggml_tensor * op);

        // check if the backend can use tensors allocated in a buffer type
        bool (*supports_buft)(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft);

        // (optional) check if the backend wants to run an operation, even if the weights are allocated in an incompatible buffer
        // these should be expensive operations that may benefit from running on this backend instead of the CPU backend
        bool (*offload_op)(ggml_backend_dev_t dev, const struct ggml_tensor * op);

        // (optional) event synchronization
        ggml_backend_event_t (*event_new)         (ggml_backend_dev_t dev);
        void                 (*event_free)        (ggml_backend_dev_t dev, ggml_backend_event_t event);
        void                 (*event_synchronize) (ggml_backend_dev_t dev, ggml_backend_event_t event);
    };

    struct ggml_backend_device {
        struct ggml_backend_device_i iface;
        ggml_backend_reg_t reg;
        void * context;
    };

    //
    // Backend (reg)
    //

    struct ggml_backend_reg_i {
        const char * (*get_name)(ggml_backend_reg_t reg);

        // enumerate available devices
        size_t             (*get_device_count)(ggml_backend_reg_t reg);
        ggml_backend_dev_t (*get_device)(ggml_backend_reg_t reg, size_t index);

        // (optional) get a pointer to a function in the backend
        // backends can add custom functions that are not part of the standard ggml-backend interface
        void * (*get_proc_address)(ggml_backend_reg_t reg, const char * name);
    };

    struct ggml_backend_reg {
        int api_version; // initialize to GGML_BACKEND_API_VERSION
        struct ggml_backend_reg_i iface;
        void * context;
    };

    // Add backend dynamic loading support to the backend

    // Initialize the backend
    typedef ggml_backend_reg_t (*ggml_backend_init_t)(void);
    // Optional: obtain a score for the backend based on the system configuration
    // Higher scores are preferred, 0 means the backend is not supported in the current system
    typedef int                (*ggml_backend_score_t)(void);

#ifdef GGML_BACKEND_DL
#    ifdef __cplusplus
#        define GGML_BACKEND_DL_IMPL(reg_fn)                             \
            extern "C" {                                                 \
            GGML_BACKEND_API ggml_backend_reg_t ggml_backend_init(void); \
            }                                                            \
            ggml_backend_reg_t ggml_backend_init(void) {                 \
                return reg_fn();                                         \
            }
#        define GGML_BACKEND_DL_SCORE_IMPL(score_fn)       \
            extern "C" {                                   \
            GGML_BACKEND_API int ggml_backend_score(void); \
            }                                              \
            int ggml_backend_score(void) {                 \
                return score_fn();                         \
            }
#    else
#        define GGML_BACKEND_DL_IMPL(reg_fn)                              \
            GGML_BACKEND_API ggml_backend_reg_t ggml_backend_init(void);  \
            ggml_backend_reg_t                  ggml_backend_init(void) { \
                return reg_fn();                                          \
            }
#        define GGML_BACKEND_DL_SCORE_IMPL(score_fn)        \
            GGML_BACKEND_API int ggml_backend_score(void);  \
            int                  ggml_backend_score(void) { \
                return score_fn();                          \
            }
#    endif
#else
#    define GGML_BACKEND_DL_IMPL(reg_fn)
#    define GGML_BACKEND_DL_SCORE_IMPL(score_fn)
#endif

#ifdef  __cplusplus
}
#endif

#ifdef __cplusplus
std::function<void()> ggml_backend_meta_bind_output_read(ggml_backend_t backend, const ggml_tensor * tensor,
        int allocation_lane, void * dst, size_t offset, size_t size);

struct ggml_backend_meta_submission_scope {
    size_t previous_bound = 0;
    uint64_t previous_epoch = 0;
    bool enabled;
    ggml_backend_meta_submission_scope(bool enabled, size_t bound) : enabled(enabled) {
        if (enabled) { ggml_backend_meta_begin_submission(bound, &previous_bound, &previous_epoch); }
    }
    ~ggml_backend_meta_submission_scope() {
        if (enabled) { ggml_backend_meta_end_submission(previous_bound, previous_epoch); }
    }
    ggml_backend_meta_submission_scope(const ggml_backend_meta_submission_scope &) = delete;
};
#endif

#ifdef __cplusplus
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <map>
#include <queue>
#include <utility>

namespace ggml_rebind {

struct span {
    size_t tensor, logical, bytes, rank, offset;
};

GGML_API bool append_dense_slice(std::vector<span> & out, size_t tensor, size_t rank,
        size_t physical, size_t block_bytes, const size_t (&shape)[4],
        const size_t (&origin)[4], const size_t (&extent)[4]);

struct transfer {
    size_t src_rank, src_offset, dst_rank, dst_offset, bytes;
};

GGML_API bool normal_group(const std::vector<span> & from, const std::vector<span> & to,
        const std::vector<size_t> & rank_bytes, const std::vector<size_t> & rank_rows,
        std::vector<transfer> & result);

GGML_API bool current_pool(const std::vector<transfer> & copies, std::vector<transfer> & result);

struct full_range {
    transfer copy;
    bool read_scratch, write_scratch;
};

GGML_API bool local_record(std::vector<transfer> copies, size_t scratch_limit,
        std::vector<full_range> & result);

GGML_API bool next_point(const std::vector<transfer> & copies,
        const std::vector<size_t> & capacity,
        const std::vector<size_t> & rank_rows,
        size_t scratch_limit,
        std::vector<full_range> & result);

}  
#endif

#ifdef __cplusplus
#include <cstdint>

#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace ggml_rebind {

struct allocation {
    ggml_tensor * tensor;
    size_t offset;
    size_t bytes;
};

GGML_API bool pack(ggml_backend_buffer_type_t type, const std::vector<ggml_tensor *> & tensors,
        std::vector<allocation> & result, size_t & bytes);

struct free_buffer {
    void operator()(ggml_backend_buffer_t buffer) const { ggml_backend_buffer_free(buffer); }
};
using view_ptr = std::unique_ptr<ggml_backend_buffer, free_buffer>;
using make_view = ggml_backend_buffer_t (*)(ggml_backend_buffer_t, size_t, size_t);

GGML_API view_ptr bind(ggml_backend_buffer_t owner, make_view create, size_t bytes,
        const std::vector<allocation> & layout);

struct interval_layout {
    std::vector<allocation> tensors;
    size_t bytes = 0;
};

struct rank_arena {
    view_ptr owner;
    view_ptr stage_sets[2];
};

GGML_API bool make_rank_arena(ggml_backend_buffer_type_t type, make_view create,
        const interval_layout & first, const interval_layout & second, rank_arena & out);

GGML_API bool owner_offset(ggml_backend_buffer_t owner, ggml_backend_buffer_t view,
        const void * ptr, size_t bytes, size_t & offset);

GGML_API bool append_tensor_slice(std::vector<span> & out, size_t id, size_t rank,
        ggml_backend_buffer_t owner, const ggml_tensor & logical, const ggml_tensor & physical,
        const size_t (&element_origin)[4]);

GGML_API bool append_meta_tensor(std::vector<span> & out, size_t id, size_t rank,
        size_t lane, ggml_backend_buffer_t owner, const ggml_tensor & tensor);

GGML_API bool append_expert_slot(std::vector<span> & out, size_t tensor, size_t rank,
        ggml_backend_buffer_t owner, ggml_backend_buffer_t slab, size_t slot_offset,
        size_t expert_id, size_t payload);

struct first_point {
    struct entry {
        ggml_backend_buffer_type_t type;
        ggml_backend_buffer_t owner;
        make_view create;
        size_t used;
        size_t expert_used = 0;
    };
    std::vector<entry> entries;

    static bool allocate(void * opaque, ggml_backend_buffer_type_t type, size_t bytes, ggml_backend_buffer_t * out, bool expert) {
        auto & self = *static_cast<first_point *>(opaque);
        for (auto & e : self.entries) {
            if (e.type != type) continue;
            *out = nullptr;
            const auto alignment = ggml_backend_buft_get_alignment(type);
            if (!alignment || !e.owner || !e.create) return true;
            const auto capacity = ggml_backend_buffer_get_size(e.owner);
            if (!bytes) return true;  
            if (e.used > capacity || e.expert_used > capacity - e.used) return true;
            const size_t high = capacity - e.expert_used;
            if (expert) {
                if (bytes > high - e.used) return true;
                const size_t end = high - bytes;
                const size_t offset = end - end % alignment;
                if (offset < e.used) return true;
                *out = e.create(e.owner, offset, bytes);
                if (*out) e.expert_used = capacity - offset;
                return true;
            }
            const auto pad = (alignment - e.used % alignment) % alignment;
            if (pad > high - e.used || bytes > high - e.used - pad) return true;
            const auto offset = e.used + pad;
            *out = e.create(e.owner, offset, bytes);
            if (*out) e.used = offset + bytes;
            return true;
        }
        return false;
    }
};

class full_unit {
public:
    explicit full_unit(first_point & cursor, bool descriptor_only = false)
        : previous_(ggml_outer_cell()) {
        ggml_backend_set_allocator(first_point::allocate, &cursor);
        ggml_current_group(descriptor_only);
    }
    ~full_unit() {
        ggml_current_group(previous_);
        ggml_backend_set_allocator(nullptr, nullptr);
    }
    full_unit(const full_unit &) = delete;
    full_unit & operator=(const full_unit &) = delete;
private:
    bool previous_;
};

}  
#endif

#ifdef __cplusplus
namespace ggml_rebind {
using iv_map = std::map<size_t, size_t>;
struct inner_view { size_t end, prank, poff; bool pscr; };
struct outer_range { size_t end, orank, ooff; };
struct last_page { size_t olo, ohi, prank, poff; bool pscr; };
struct saved_item { size_t plo, phi, orank, ooff; };
void ggml_iv_insert(iv_map & m, size_t lo, size_t hi);
void ggml_iv_remove(iv_map & m, size_t lo, size_t hi);
void ggml_main_item(std::vector<iv_map> & first_cell, std::vector<iv_map> & next_index, std::vector<size_t> & free_bytes, size_t min_big_hole, size_t space, size_t lo, size_t hi);
void ggml_short_node(std::vector<iv_map> & first_cell, std::vector<iv_map> & next_index, std::vector<size_t> & free_bytes, size_t min_big_hole, size_t space, size_t lo, size_t hi);
bool ggml_dec_ref(std::vector<std::map<size_t, std::pair<size_t, size_t>>> & open_slot, size_t orank, size_t lo, size_t hi, size_t dec, std::vector<std::pair<size_t, size_t>> & freed);
void ggml_spare_section(std::vector<std::map<size_t, inner_view>> & open_column, size_t orank, size_t olo, size_t ohi, std::vector<last_page> & out_ext);
void ggml_first_unit(std::vector<std::map<size_t, outer_range>> & mixed_section, size_t space, size_t plo, size_t phi, std::vector<saved_item> & out_ext);
void ggml_spare_node(std::vector<std::map<size_t, inner_view>> & open_column, std::vector<std::map<size_t, outer_range>> & mixed_section, size_t orank, size_t olo, size_t ohi, size_t pr, size_t po, bool ps);
}
#endif
