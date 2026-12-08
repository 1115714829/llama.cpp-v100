#include "ggml-expert-store.h"
#include "ggml-impl.h"
#include "ggml-safe-io.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <unordered_map>

#if defined(__linux__)
#include <unistd.h>
#endif

bool ggml_expert_store_read_profile(const char * path, ggml_expert_store_profile & profile) {
    ggml_safe_io::reader reader;
    if (reader.open(path).code != ggml_safe_io::error::none) {
        return false;
    }

    int64_t n_layer  = 0;
    int64_t n_expert = 0;

    std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>> rows;
    bool any_launch = false;

    char line[256];
    char block[8192];
    size_t used = 0, pos = 0, available = 0;
    uint64_t offset = 0;
    while (pos < available || offset < reader.size()) {
        if (pos == available) {
            const auto result = reader.read(block, sizeof(block), offset);
            if (result.code != ggml_safe_io::error::none || result.written == 0) {
                return false;
            }
            available = (size_t) result.written;
            offset += available;
            pos = 0;
        }
        const char byte = block[pos++];
        line[used++] = byte;
        if (byte != '\n' && used < sizeof(line) - 1 && (pos < available || offset < reader.size())) {
            continue;
        }
        line[used] = '\0';
        used = 0;
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') {
            continue;
        }
        int64_t layer, expert, count, launches = -1;
        const int n = sscanf(line, "%" SCNd64 " %" SCNd64 " %" SCNd64 " %" SCNd64, &layer, &expert, &count, &launches);
        if (n < 3) {
            continue;
        }
        if (layer < 0 || expert < 0 || count < 0 || (n == 4 && launches < 0)) {
            continue;
        }
        if (n == 3) {
            launches = -1;
        }
        any_launch = any_launch || n == 4;
        n_layer  = std::max(n_layer,  layer + 1);
        n_expert = std::max(n_expert, expert + 1);
        rows.emplace_back(layer, expert, count, launches);
    }
    reader.close();

    profile.n_layer  = n_layer;
    profile.n_expert = n_expert;
    profile.count.assign((size_t) (n_layer * n_expert), 0);
    profile.launch.clear();
    if (any_launch) {
        profile.launch.assign((size_t) (n_layer * n_expert), 0);
    }
    for (const auto & row : rows) {
        const size_t i = (size_t) (std::get<0>(row) * n_expert + std::get<1>(row));
        profile.count[i] = std::get<2>(row);
        if (any_launch) {

            profile.launch[i] = std::max<int64_t>(std::get<3>(row), 0);
        }
    }
    return true;
}

static std::mutex g_profile_mutex;
static std::string g_profile_path;
static std::string g_dump_path;
static std::string g_trace_path;
static int         g_trace_size_mib = 4;
static std::atomic<bool> g_trace_enabled{false};
static std::atomic<bool> g_dump_enabled{false};

void ggml_expert_store_set_profile(const char * path) {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    g_profile_path = path != nullptr ? path : "";
}

static std::string ggml_expert_store_get_profile() {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    return g_profile_path;
}

int ggml_expert_kind_of_name(const char * name) {
    const char * p = name != nullptr ? strstr(name, "_exps") : nullptr;
    if (p == nullptr) {
        return -1;
    }
    const char * q = p;
    while (q > name && q[-1] != '.') {
        --q;
    }

    uint32_t h = 2166136261u;
    for (; q < p; ++q) {
        h = (h ^ (unsigned char) *q) * 16777619u;
    }
    return (int) (h & 0x7fffffffu);
}

static std::atomic<int> final_index{-1};
static std::atomic<int> normal_index{-1};
static std::atomic<int> final_node{0};
static std::atomic<int> saved_sample{0};

void ggml_expert_store_set_hot_limit(int k_domain0, int k_domain1, int local_part) {
    final_index.store(k_domain0, std::memory_order_relaxed);
    normal_index.store(k_domain1, std::memory_order_relaxed);
    final_node.store(local_part, std::memory_order_relaxed);
    saved_sample.store(0, std::memory_order_relaxed);
}

bool ggml_expert_store_hot_active(void) {
    return final_index.load(std::memory_order_relaxed) >= 0;
}

void ggml_expert_store_set_dump_path(const char * path) {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    g_dump_path = path != nullptr ? path : "";
    g_dump_enabled.store(!g_dump_path.empty(), std::memory_order_relaxed);
}

bool ggml_expert_store_dump_enabled() {
    return g_dump_enabled.load(std::memory_order_relaxed);
}

static std::string ggml_expert_store_get_dump_path() {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    return g_dump_path;
}

void ggml_expert_store_set_trace_path(const char * path, int size_mib) {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    g_trace_path     = path != nullptr ? path : "";
    g_trace_size_mib = size_mib > 0 ? size_mib : 4;
    g_trace_enabled.store(!g_trace_path.empty(), std::memory_order_relaxed);
}

bool ggml_expert_store_trace_enabled() {
    return g_trace_enabled.load(std::memory_order_relaxed);
}

static int64_t g_adaptive_window = 0;
static int64_t g_adaptive_min_host_per_pool = 0;

static int64_t g_host_budget = -1;
static int64_t g_disk_budget = -1;
static std::mutex g_budget_mutex;

void ggml_expert_store_set_budgets(int64_t host_budget, int64_t disk_budget) {
    std::lock_guard<std::mutex> lock(g_budget_mutex);
    g_host_budget = host_budget >= 0 ? host_budget : -1;
    g_disk_budget = disk_budget >= 0 ? disk_budget : -1;
}

int64_t ggml_expert_store_host_budget(void) {
    std::lock_guard<std::mutex> lock(g_budget_mutex);
    return g_host_budget;
}

int64_t ggml_expert_store_disk_budget(void) {
    std::lock_guard<std::mutex> lock(g_budget_mutex);
    return g_disk_budget;
}

static std::string g_disk_dir;
static std::string g_model_path;

static int64_t g_plan_disk_bytes = 0;

int64_t ggml_expert_store_disk_bytes(void) {
    std::lock_guard<std::mutex> lock(g_budget_mutex);
    return g_plan_disk_bytes;
}

void ggml_expert_store_set_disk_dir(const char * dir) {
    std::lock_guard<std::mutex> lock(g_budget_mutex);
    g_disk_dir = dir != nullptr ? dir : "";
}

void ggml_expert_store_set_model_path(const char * path) {
    std::lock_guard<std::mutex> lock(g_budget_mutex);
    g_model_path = path != nullptr ? path : "";
}

std::string ggml_expert_store_disk_dir(void) {
    std::lock_guard<std::mutex> lock(g_budget_mutex);
    return g_disk_dir;
}

std::string ggml_expert_store_model_path(void) {
    std::lock_guard<std::mutex> lock(g_budget_mutex);
    return g_model_path;
}

void ggml_expert_store_set_adaptive_window(int64_t window) {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    g_adaptive_window = window > 0 ? window : 0;
}

void ggml_expert_store_set_adaptive_min_host_per_pool(int64_t ratio) {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    g_adaptive_min_host_per_pool = ratio > 0 ? ratio : 0;
}

bool ggml_expert_store_adaptive_enabled() {
    return ggml_expert_store_adaptive_cfg{}.enabled;
}

ggml_expert_store_adaptive_cfg ggml_expert_store_get_adaptive() {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    ggml_expert_store_adaptive_cfg cfg;
    if (g_adaptive_window > 0) {
        cfg.window = g_adaptive_window;
    }
    if (g_adaptive_min_host_per_pool > 0) {
        cfg.min_host_per_pool = g_adaptive_min_host_per_pool;
    }
    return cfg;
}

std::string ggml_expert_store_get_trace_path() {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    return g_trace_path;
}

int ggml_expert_store_get_trace_size_mib() {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    return g_trace_size_mib;
}

void ggml_expert_store_dump_profile(ggml_expert_store * store, int n_device) {
    if (store == nullptr) {
        return;
    }
    std::string path = ggml_expert_store_get_dump_path();
    if (path.empty()) {
        return;
    }

    if (n_device > 1) {
        path += ".dev" + std::to_string(store->device);
    }

    int64_t n_layer = 0;
    for (const ggml_expert_store_tensor & t : store->tensors) {
        if (!t.stat_experts.empty() && t.layer >= 0) {
            n_layer = std::max(n_layer, (int64_t) t.layer + 1);
        }
    }
    if (n_layer == 0) {
        return;
    }

    std::vector<std::vector<int64_t>> counts((size_t) n_layer);
    std::vector<std::vector<int64_t>> launches((size_t) n_layer);
    bool any = false;
    for (const ggml_expert_store_tensor & t : store->tensors) {
        if (t.stat_experts.empty() || t.layer < 0) {
            continue;
        }
        if ((int64_t) t.global_of.size() != t.n_expert || t.stat_experts.size() > t.global_of.size()) {
            GGML_LOG_ERROR("%s: device %d: layer %d: experts [%" PRId64 ", %" PRId64 ") have no global numbering (the loader did not place this tensor), the counts of this tensor are not written\n",
                __func__, store->device, t.layer, t.expert_base, t.expert_base + t.n_expert);
            continue;
        }
        GGML_ASSERT(t.stat_launches.size() == t.stat_experts.size());
        std::vector<int64_t> & row  = counts[(size_t) t.layer];
        std::vector<int64_t> & lrow = launches[(size_t) t.layer];
        for (size_t e = 0; e < t.stat_experts.size(); ++e) {
            const int64_t g = t.global_of[e];
            GGML_ASSERT(g >= 0);
            row.resize(std::max<size_t>(row.size(), (size_t) g + 1), 0);
            lrow.resize(row.size(), 0);
            row [(size_t) g] += t.stat_experts[e];
            lrow[(size_t) g] += t.stat_launches[e];
            any = any || t.stat_experts[e] > 0;
        }
    }
    if (!any) {

        return;
    }

    std::string text =
        "# expert routing profile: layer expert count launches\n"
        "# count: routing entries, launches: mul_mat_id launches that routed the expert (see ggml_expert_store_profile)\n"
        "# generated from runtime routing statistics, one run can feed the next one\n";
    for (int64_t l = 0; l < n_layer; ++l) {
        const std::vector<int64_t> & row  = counts[(size_t) l];
        const std::vector<int64_t> & lrow = launches[(size_t) l];
        for (size_t e = 0; e < row.size(); ++e) {
            if (row[e] > 0) {
                char line[128];
                const int size = snprintf(line, sizeof(line), "%" PRId64 " %zu %" PRId64 " %" PRId64 "\n", l, e, row[e], lrow[e]);
                if (size < 0 || (size_t) size >= sizeof(line)) {
                    GGML_LOG_ERROR("%s: cannot format expert routing profile '%s'\n", __func__, path.c_str());
                    return;
                }
                text.append(line, (size_t) size);
            }
        }
    }
    const size_t slash = path.rfind('/');
    const std::string dir = slash == std::string::npos ? "." : path.substr(0, slash == 0 ? 1 : slash);
    const char * name = path.c_str() + (slash == std::string::npos ? 0 : slash + 1);
#if defined(__linux__)
    const long page = sysconf(_SC_PAGESIZE);
#else
    const long page = 0;
#endif
    ggml_safe_io::writer writer;
    auto result = writer.begin(dir.c_str(), name, text.size(), page > 0 ? (uint64_t) page : 0);
    if (result.code == ggml_safe_io::error::none) {
        result = writer.append(text.data(), text.size());
    }
    if (result.code == ggml_safe_io::error::none) {
        result = writer.finish();
    }
    if (result.code != ggml_safe_io::error::none || !result.durability_confirmed) {
        GGML_LOG_ERROR("%s: cannot durably write expert routing profile '%s': %s (stage %d, errno %d, published %d)\n",
            __func__, path.c_str(), ggml_safe_io::error_name(result.code), (int) result.where,
            result.sys_errno, (int) result.published);
        return;
    }
    GGML_LOG_DEBUG("%s: device %d: wrote expert routing profile '%s'\n", __func__, store->device, path.c_str());

    for (ggml_expert_store_tensor & t : store->tensors) {
        t.stat_experts.clear();
        t.stat_launches.clear();
    }
}

#include "ggml-backend-impl.h"

namespace ggml_rebind {

bool local_record(std::vector<transfer> copies, size_t scratch_limit,
        std::vector<full_range> & result) {

    if (!scratch_limit) return false;
    std::vector<transfer> chunks;
    for (const auto & c : copies) {
        if (!c.bytes || c.src_offset > size_t(-1) - c.bytes || c.dst_offset > size_t(-1) - c.bytes) return false;
        for (size_t off = 0; off < c.bytes;) {
            const size_t len = std::min(scratch_limit, c.bytes - off);
            chunks.push_back({c.src_rank, c.src_offset + off, c.dst_rank, c.dst_offset + off, len});
            off += len;
        }
    }
    copies.swap(chunks);
    const size_t n = copies.size();
    std::vector<unsigned char> done(n), staged(n);
    std::vector<size_t> incoming(n), ready;
    std::vector<std::vector<size_t>> edges(n);
    std::map<size_t, std::vector<size_t>> writers;
    using item = std::pair<size_t,size_t>;
    std::priority_queue<item, std::vector<item>, std::greater<item>> pending;
    for (size_t i = 0; i < n; ++i) {
        const auto & a = copies[i];
        writers[a.dst_rank].push_back(i);
        if (a.src_rank == a.dst_rank && a.src_offset == a.dst_offset) done[i] = 1;
        else pending.emplace(a.bytes,i);
    }
    for (auto & kv : writers) {
        auto & v = kv.second;
        std::sort(v.begin(),v.end(),[&](size_t a,size_t b) { return copies[a].dst_offset < copies[b].dst_offset; });
        for (size_t i = 1; i < v.size(); ++i) {
            const auto & a = copies[v[i-1]];
            if (a.dst_offset+a.bytes > copies[v[i]].dst_offset) return false;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (done[i]) continue;
        const auto & a = copies[i];
        const auto g = writers.find(a.src_rank);
        if (g == writers.end()) continue;
        const auto & v = g->second;
        auto it = std::lower_bound(v.begin(),v.end(),a.src_offset,[&](size_t j,size_t p) {
            return copies[j].dst_offset+copies[j].bytes <= p;
        });
        for (; it != v.end() && copies[*it].dst_offset < a.src_offset+a.bytes; ++it) {
            if (done[*it]) continue;
            edges[i].push_back(*it);
            ++incoming[*it];
        }
    }
    for (size_t i = 0; i < n; ++i) if (!done[i] && !incoming[i]) ready.push_back(i);
    auto release = [&](size_t i) {
        for (size_t j : edges[i]) if (--incoming[j] == 0) ready.push_back(j);
    };
    std::vector<full_range> out;
    std::map<size_t, std::map<size_t, size_t>> scratch;
    auto free_ranges = [&](size_t rank) -> std::map<size_t, size_t> & {
        return scratch.try_emplace(rank, std::map<size_t, size_t>{{0, scratch_limit}}).first->second;
    };
    auto give_back = [&](size_t rank, size_t start, size_t bytes) {
        auto & free = free_ranges(rank);
        size_t end = start + bytes;
        auto it = free.lower_bound(start);
        if (it != free.begin() && std::prev(it)->second == start) {
            --it;
            start = it->first;
            it = free.erase(it);
        }
        if (it != free.end() && it->first == end) {
            end = it->second;
            free.erase(it);
        }
        free.emplace(start, end);
    };
    size_t cursor = 0;
    size_t remaining = pending.size();
    while (remaining) {
        if (cursor < ready.size()) {
            const auto i = ready[cursor++];
            out.push_back({copies[i], staged[i] != 0, false});
            if (staged[i]) {
                const auto & c = copies[i];
                give_back(c.src_rank, c.src_offset, c.bytes);
            } else release(i);
            done[i] = 1;
            --remaining;
            continue;
        }
        while (!pending.empty() && done[pending.top().second]) pending.pop();
        if (pending.empty()) return false;
        std::vector<item> deferred;
        size_t i = n, scratch_offset = 0;
        while (!pending.empty()) {
            const auto x = pending.top();
            pending.pop();
            if (done[x.second] || staged[x.second]) continue;
            const auto & c = copies[x.second];
            auto & free = free_ranges(c.src_rank);
            const auto it = std::find_if(free.begin(), free.end(), [&](const auto & r) {
                return r.second - r.first >= c.bytes;
            });
            if (it != free.end()) {
                i = x.second;
                scratch_offset = it->first;
                const size_t end = it->second;
                free.erase(it);
                if (scratch_offset + c.bytes < end) free.emplace(scratch_offset + c.bytes, end);
                break;
            }
            deferred.push_back(x);
        }
        for (const auto & x : deferred) pending.push(x);
        if (i == n) return false;
        const auto save = copies[i];
        out.push_back({{save.src_rank,save.src_offset,save.src_rank,scratch_offset,save.bytes},false,true});
        copies[i].src_offset = scratch_offset;
        staged[i] = 1;
        release(i);
    }
    result.swap(out);
    return true;
}

}

ggml_expert_store * ggml_expert_store_init(const ggml_expert_store_backend * backend, int device, const char * profile_path) {
    GGML_ASSERT(backend != nullptr);

    ggml_expert_store * store = new ggml_expert_store();
    store->backend = backend;
    store->device  = device;

    if (profile_path != nullptr && profile_path[0] != '\0') {
        store->profile_path = profile_path;
    } else {
        store->profile_path = ggml_expert_store_get_profile();
    }

    if (!store->profile_path.empty()) {
        GGML_LOG_DEBUG("%s: device %d: routing profile '%s'\n", __func__, device, store->profile_path.c_str());
    } else {
        GGML_LOG_DEBUG("%s: device %d: no routing profile, experts are placed uniformly within the layer quota\n",
            __func__, device);
    }

    return store;
}

void ggml_expert_store_free(ggml_expert_store * store) {
    if (store == nullptr) {
        return;
    }

    for (ggml_expert_store_tensor & t : store->tensors) {
        if (t.slots_dev != nullptr) {
            store->backend->free_device(store->backend->user, t.slots_dev);
        }
        if (t.host_host != nullptr && !t.host_owner) {
            store->backend->free_host(store->backend->user, t.host_host);
        }
        delete[] t.table_host;
    }
    delete store;
}

struct ggml_expert_store_source_hashes {
    std::vector<uint64_t> hash;
    std::vector<uint8_t>  present;
    uint32_t              assignment = 0;
};

static std::mutex g_source_hash_mutex;
static std::map<std::string, ggml_expert_store_source_hashes> g_source_hash;

struct ggml_expert_store_assignment {
    std::string          profile_path;
    std::vector<int64_t> profile_count;
    bool     has_profile = false;
    int      n_dev       = 0;
    int      n_layer     = 0;
    int      n_expert    = 0;
    int      cap_max     = 0;
    std::vector<int>     layer_cap;  
    std::vector<int>     cap;
    std::vector<int64_t> cap_prefix;
    std::vector<int32_t> owner;
    std::vector<int16_t> local;
    std::vector<int32_t> rev;
    double   imbalance_contiguous = 0.0;
    double   imbalance_permuted    = 0.0;
    int      worst_layer           = -1;
    double   worst_layer_imbalance = 0.0;
};

static std::mutex g_assign_mutex;
static ggml_expert_store_assignment g_assign;
static bool g_assign_valid = false;
static int g_group_width[2] = {};
static int g_group_cut = 0;
void ggml_expert_store_set_group_widths(int first, int second, int cut) {
    GGML_ASSERT((first == 0 && second == 0) || (first > 0 && second > 0));
    std::lock_guard<std::mutex> lock(g_assign_mutex);
    if (g_group_width[0] != first || g_group_width[1] != second || g_group_cut != cut) {
        g_group_width[0] = first;
        g_group_width[1] = second;
        g_group_cut = cut;
        g_assign_valid = false;
    }
}

static std::mutex      g_devices_mutex;
static std::vector<int> g_devices;

void ggml_expert_store_set_devices(const int * devices, int n_devices) {
    std::vector<int> list;
    if (devices != nullptr && n_devices > 0) {
        list.assign(devices, devices + n_devices);
    }
    {
        std::lock_guard<std::mutex> lock(g_devices_mutex);
        if (list == g_devices) {
            return;
        }
        g_devices = std::move(list);
    }

    std::lock_guard<std::mutex> lock(g_assign_mutex);
    g_assign_valid = false;
}

int ggml_expert_store_n_devices(void) {
    std::lock_guard<std::mutex> lock(g_devices_mutex);
    return (int) g_devices.size();
}

int ggml_expert_store_device_id(int index) {
    std::lock_guard<std::mutex> lock(g_devices_mutex);
    if (index < 0 || index >= (int) g_devices.size()) {
        return -1;
    }
    return g_devices[(size_t) index];
}

int ggml_expert_store_device_index(int id) {
    std::lock_guard<std::mutex> lock(g_devices_mutex);
    for (size_t i = 0; i < g_devices.size(); ++i) {
        if (g_devices[i] == id) {
            return (int) i;
        }
    }
    return -1;
}

static int64_t g_assign_n_expert_seen = 0;

static bool ggml_expert_store_assignment_matches(
        const char * path, const ggml_expert_store_profile * profile,
        int n_dev, int n_layer, int n_expert) {
    if (g_assign.n_dev != n_dev || g_assign.n_layer != n_layer || g_assign.n_expert != n_expert) {
        return false;
    }
    const bool has = profile != nullptr && !profile->count.empty();
    if (g_assign.has_profile != has) {
        return false;
    }
    return !has || (g_assign.profile_count == profile->count &&
                    g_assign.profile_path == std::string(path != nullptr ? path : ""));
}

static double ggml_expert_store_imbalance(const std::vector<int64_t> & load, int n_dev) {
    int64_t total = 0;
    int64_t peak  = 0;
    for (const int64_t v : load) {
        total += v;
        peak = std::max(peak, v);
    }
    if (total <= 0 || n_dev <= 0) {
        return 0.0;
    }
    return (double) peak * n_dev / (double) total;
}

static void ggml_expert_store_assignment_init_caps(ggml_expert_store_assignment & a, int n_dev, int n_layer, int n_expert,
        const std::vector<int> & cap) {
    GGML_ASSERT(n_dev > 0 && n_layer > 0 && n_expert > 0 && (int) cap.size() == n_dev);
    a.n_dev    = n_dev;
    a.n_layer  = n_layer;
    a.n_expert = n_expert;
    a.cap_max  = 0;
    a.cap      = cap;
    a.cap_prefix.assign((size_t) n_dev + 1, 0);
    for (int j = 0; j < n_dev; ++j) {
        GGML_ASSERT(cap[(size_t) j] >= 0);
        a.cap_max = std::max(a.cap_max, cap[(size_t) j]);
        a.cap_prefix[(size_t) j + 1] = a.cap_prefix[(size_t) j] + cap[(size_t) j];
    }
    GGML_ASSERT(a.cap_prefix[(size_t) n_dev] == n_expert);
    const size_t n_pair = (size_t) n_layer * n_expert;
    a.owner.assign(n_pair, 0);
    a.local.assign(n_pair * (size_t) n_dev, -1);
    a.rev.assign((size_t) n_dev * (size_t) n_layer * (size_t) a.cap_max, -1);
}

static void ggml_expert_store_assignment_init(ggml_expert_store_assignment & a, int n_dev, int n_layer, int n_expert) {
    GGML_ASSERT(n_dev > 0);
    std::vector<int> cap((size_t) n_dev, 0);
    for (int j = 0; j < n_dev; ++j) {
        const int64_t hi = (int64_t) n_expert * (j + 1) / n_dev;
        const int64_t lo = (int64_t) n_expert * j         / n_dev;
        cap[(size_t) j] = (int) (hi - lo);
    }
    ggml_expert_store_assignment_init_caps(a, n_dev, n_layer, n_expert, cap);
}

static int expert_layer_capacity(const ggml_expert_store_assignment & a, int layer, int device) {
    return a.layer_cap.empty() ? a.cap[device] : a.layer_cap[(size_t) layer*a.n_dev+device];
}

static void ggml_expert_store_assignment_contiguous_layer(ggml_expert_store_assignment & a, int l) {
    int base = 0;
    for (int jj = 0; jj < a.n_dev; ++jj) {
        for (int e = 0; e < expert_layer_capacity(a,l,jj); ++e) {
            GGML_ASSERT(base + e < a.n_expert);
            a.owner[(size_t) l * a.n_expert + (size_t) (base + e)] = jj;
        }
        base += expert_layer_capacity(a,l,jj);
    }
}

static void ggml_expert_store_assignment_number_layer(ggml_expert_store_assignment & a, int l) {
    std::vector<int> nxt((size_t) a.n_dev, 0);
    for (int e = 0; e < a.n_expert; ++e) {
        const int j = a.owner[(size_t) l * a.n_expert + e];
        const int k = nxt[(size_t) j]++;
        GGML_ASSERT(k < expert_layer_capacity(a,l,j));
        a.local[((size_t) j * a.n_layer + l) * a.n_expert + e] = (int16_t) k;
        a.rev [((size_t) j * a.n_layer + l) * a.cap_max + k] = e;
    }
}

static uint64_t ggml_expert_store_hash_range(uint64_t h, const uint8_t * p, size_t n);

static uint64_t ggml_expert_store_assignment_fingerprint(const ggml_expert_store_assignment & a) {
    uint64_t h = 0x243F6A8885A308D3ULL ^ ((uint64_t) a.n_dev << 40) ^ ((uint64_t) a.n_layer << 20) ^ (uint64_t) a.n_expert;
    h = ggml_expert_store_hash_range(h, (const uint8_t *) a.owner.data(), a.owner.size() * sizeof(int32_t));
    h = ggml_expert_store_hash_range(h, (const uint8_t *) a.local.data(), a.local.size() * sizeof(int16_t));
    return h;
}

void ggml_expert_store_compute_assignment(
        const char * path, const ggml_expert_store_profile * profile,
        int n_dev, int n_layer, int n_expert) {
    GGML_ASSERT(n_dev > 0 && n_layer > 0 && n_expert > 0);

    std::lock_guard<std::mutex> lock(g_assign_mutex);

    const bool has_profile = profile != nullptr && !profile->count.empty();

    if (has_profile) {
        g_assign_n_expert_seen = n_expert;
    } else {
        g_assign_n_expert_seen = std::max(g_assign_n_expert_seen, (int64_t) n_expert);
        n_expert = (int) g_assign_n_expert_seen;
    }

    if (g_assign_valid &&
        ggml_expert_store_assignment_matches(path, profile, n_dev, n_layer, n_expert)) {
        return;
    }

    if ((int64_t) n_layer * n_expert > (int64_t) 1 << 22 || n_expert > INT16_MAX) {
        GGML_LOG_ERROR("%s: %d layers x %d experts is too large for an expert assignment\n",
            __func__, n_layer, n_expert);
        return;
    }

    ggml_expert_store_assignment a;
    ggml_expert_store_assignment_init(a, n_dev, n_layer, n_expert);
    if (g_group_width[0] > 0) {
        GGML_ASSERT(n_dev == g_group_width[0] + g_group_width[1]);
        a.layer_cap.assign((size_t)n_layer*n_dev, 0);
        const int min_width = std::min(g_group_width[0], g_group_width[1]);
        a.cap_max = (n_expert + min_width - 1)/min_width;
        a.rev.assign((size_t)n_dev*n_layer*a.cap_max, -1);
        for (int l = 0; l < n_layer; ++l) {
            const int group_index = l >= (g_group_cut > 0 ? g_group_cut : (n_layer + 1)/2);
            const int first = group_index ? g_group_width[0] : 0;
            const int width = g_group_width[group_index];
            for (int j = 0; j < width; ++j) {
                a.layer_cap[(size_t)l*n_dev + first + j] = int(int64_t(n_expert)*(j + 1)/width - int64_t(n_expert)*j/width);
            }
        }
    }
    a.has_profile   = has_profile;
    a.profile_path  = a.has_profile ? (path != nullptr ? path : "") : "";
    a.profile_count = a.has_profile ? profile->count : std::vector<int64_t>();

    const auto count_of = [&](int l, int e) -> int64_t {
        if (!a.has_profile || l >= profile->n_layer || e >= profile->n_expert) {
            return 0;
        }
        return profile->at(l, e);
    };

    std::vector<int>      order((size_t) n_expert);
    std::vector<int64_t>  load((size_t) n_dev, 0);
    std::vector<int>      used((size_t) n_dev, 0);
    std::vector<int64_t>  load_split((size_t) n_dev, 0);
    std::vector<int64_t>  load_perm ((size_t) n_dev, 0);

    double sum_split = 0.0;
    double sum_perm  = 0.0;
    double worst     = 0.0;

    for (int l = 0; l < n_layer; ++l) {
        if (a.has_profile) {

            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
                return count_of(l, x) > count_of(l, y);
            });
            std::fill(load.begin(), load.end(), 0);
            std::fill(used.begin(), used.end(), 0);
            for (const int e : order) {
                int best = -1;
                for (int j = 0; j < n_dev; ++j) {
                    if (used[(size_t) j] >= expert_layer_capacity(a,l,j)) {
                        continue;
                    }
                    if (best < 0 || load[(size_t) j] < load[(size_t) best]) {
                        best = j;
                    }
                }
                GGML_ASSERT(best >= 0);
                a.owner[(size_t) l * n_expert + e] = best;
                load  [(size_t) best] += count_of(l, e);
                used  [(size_t) best]++;
            }
        } else {
            ggml_expert_store_assignment_contiguous_layer(a, l);
        }
        ggml_expert_store_assignment_number_layer(a, l);

        std::fill(load_split.begin(), load_split.end(), 0);
        std::fill(load_perm.begin(),  load_perm.end(),  0);
        int base = 0;
        for (int jj = 0; jj < n_dev; ++jj) {
            for (int e = 0; e < expert_layer_capacity(a,l,jj); ++e) {
                load_split[(size_t) jj] += count_of(l, base + e);
            }
            base += expert_layer_capacity(a,l,jj);
        }
        for (int e = 0; e < n_expert; ++e) {
            load_perm[(size_t) a.owner[(size_t) l * n_expert + e]] += count_of(l, e);
        }

        const double imb_split = ggml_expert_store_imbalance(load_split, n_dev);
        const double imb_perm  = ggml_expert_store_imbalance(load_perm,  n_dev);
        sum_split += imb_split;
        sum_perm  += imb_perm;
        if (a.worst_layer < 0 || imb_perm > worst) {
            a.worst_layer           = l;
            a.worst_layer_imbalance = imb_perm;
            worst = imb_perm;
        }
        GGML_LOG_DEBUG("%s: expert assignment: layer %d: max/avg %.3f -> %.3f\n",
            __func__, l, imb_split, imb_perm);
    }

    a.imbalance_contiguous = sum_split / n_layer;
    a.imbalance_permuted    = sum_perm  / n_layer;

    g_assign      = std::move(a);
    g_assign_valid = true;

    GGML_LOG_DEBUG("%s: expert assignment: profile=%s layers=%d experts=%d devs=%d max/avg %.3f -> %.3f (worst layer %d: %.3f)\n",
        __func__, g_assign.has_profile ? g_assign.profile_path.c_str() : "none",
        g_assign.n_layer, g_assign.n_expert, g_assign.n_dev,
        g_assign.imbalance_contiguous, g_assign.imbalance_permuted,
        g_assign.worst_layer, worst);
}

static int ggml_expert_store_table_owner(const ggml_expert_store_assignment & a, int layer, int expert) {
    if (layer < 0 || layer >= a.n_layer || expert < 0 || expert >= a.n_expert) {
        return -1;
    }
    return a.owner[(size_t) layer * a.n_expert + expert];
}

static const int16_t * ggml_expert_store_table_local_of(const ggml_expert_store_assignment & a, int dev, int layer) {
    if (dev < 0 || dev >= a.n_dev || layer < 0 || layer >= a.n_layer) {
        return nullptr;
    }
    return a.local.data() + ((size_t) dev * a.n_layer + layer) * a.n_expert;
}

static int ggml_expert_store_table_global_of(const ggml_expert_store_assignment & a, int dev, int layer, int local) {
    if (dev < 0 || dev >= a.n_dev || layer < 0 || layer >= a.n_layer) {
        return -1;
    }
    if (local < 0 || local >= expert_layer_capacity(a,layer,dev)) {
        return -1;
    }
    return a.rev[((size_t) dev * a.n_layer + layer) * a.cap_max + local];
}

static int ggml_expert_store_table_slice_device(const ggml_expert_store_assignment & a, int64_t expert_base, int64_t n_expert) {
    if (expert_base == 0 && n_expert == a.n_expert) {
        return -1;
    }
    for (int j = 0; j < a.n_dev; ++j) {
        if (a.cap_prefix[(size_t) j] == expert_base && a.cap[(size_t) j] == n_expert) {
            return j;
        }
    }
    return -2;
}

int ggml_expert_store_owner(int layer, int expert) {
    std::lock_guard<std::mutex> lock(g_assign_mutex);
    return g_assign_valid ? ggml_expert_store_table_owner(g_assign, layer, expert) : -1;
}

const int16_t * ggml_expert_store_local_of(int dev, int layer) {
    std::lock_guard<std::mutex> lock(g_assign_mutex);
    return g_assign_valid ? ggml_expert_store_table_local_of(g_assign, dev, layer) : nullptr;
}

int ggml_expert_store_global_of(int dev, int layer, int local) {
    std::lock_guard<std::mutex> lock(g_assign_mutex);
    return g_assign_valid ? ggml_expert_store_table_global_of(g_assign, dev, layer, local) : -1;
}

int ggml_expert_store_slice_device(int64_t expert_base, int64_t n_expert) {
    std::lock_guard<std::mutex> lock(g_assign_mutex);
    return g_assign_valid ? ggml_expert_store_table_slice_device(g_assign, expert_base, n_expert) : -2;
}

bool ggml_expert_store_assignment_info_get(ggml_expert_store_assignment_info * info) {
    if (info == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_assign_mutex);
    if (!g_assign_valid) {
        return false;
    }
    info->n_dev       = g_assign.n_dev;
    info->n_layer     = g_assign.n_layer;
    info->n_expert    = g_assign.n_expert;
    info->cap_max     = g_assign.cap_max;
    info->has_profile = g_assign.has_profile;
    info->imbalance_contiguous = g_assign.imbalance_contiguous;
    info->imbalance_permuted    = g_assign.imbalance_permuted;
    info->worst_layer           = g_assign.worst_layer;
    info->worst_layer_imbalance = g_assign.worst_layer_imbalance;
    return true;
}

struct ggml_expert_assignment_table {
    uint32_t    id       = 0;
    bool        active   = false;
    std::string what;
    uint64_t    fingerprint = 0;
    ggml_expert_store_assignment a;
    std::vector<int> device_ids;
};

static std::mutex g_table_mutex;
static std::unordered_map<uint32_t, std::unique_ptr<ggml_expert_assignment_table>> g_tables;
static uint32_t g_table_next_id = 1;

static std::unordered_map<const ggml_tensor *, uint32_t> g_weight_tables;

static const ggml_tensor * ggml_expert_assignment_weight_base(const ggml_tensor * w) {
    int depth = 0;
    while (w != nullptr && w->view_src != nullptr && depth++ < 16) {
        w = w->view_src;
    }
    return w;
}

static void ggml_expert_assignment_validate(const ggml_expert_store_assignment & a) {
    std::vector<uint8_t> seen((size_t) std::max(a.cap_max, 1));
    for (int j = 0; j < a.n_dev; ++j) {
        for (int l = 0; l < a.n_layer; ++l) {
            const int16_t * row = a.local.data() + ((size_t) j * a.n_layer + l) * a.n_expert;
            std::fill(seen.begin(), seen.end(), 0);
            int n = 0;
            for (int e = 0; e < a.n_expert; ++e) {
                const int v = row[e];
                if (v < 0) {
                    continue;
                }
                if (v >= expert_layer_capacity(a,l,j) || seen[(size_t) v] != 0 ||
                        a.rev[((size_t) j * a.n_layer + l) * a.cap_max + v] != e ||
                        a.owner[(size_t) l * a.n_expert + e] != j) {
                    GGML_ABORT("%s: expert assignment row (device %d, layer %d) numbers expert %d as local %d inconsistently\n",
                        __func__, j, l, e, v);
                }
                seen[(size_t) v] = 1;
                n++;
            }
            if (n != expert_layer_capacity(a,l,j)) {
                GGML_ABORT("%s: expert assignment row (device %d, layer %d) holds %d experts, the quota of the device is %d\n",
                    __func__, j, l, n, a.cap[(size_t) j]);
            }
        }
    }
}

static uint32_t ggml_expert_assignment_add(ggml_expert_store_assignment && a, const char * what) {
    ggml_expert_assignment_validate(a);

    auto t = std::make_unique<ggml_expert_assignment_table>();
    t->what        = what;
    t->fingerprint = ggml_expert_store_assignment_fingerprint(a);
    t->a           = std::move(a);

    std::lock_guard<std::mutex> lock(g_table_mutex);

    GGML_ASSERT(g_table_next_id < (uint32_t) INT32_MAX);
    t->id = g_table_next_id++;
    const uint32_t id = t->id;
    GGML_LOG_DEBUG("%s: expert assignment %u: %s (devs=%d layers=%d experts=%d) table %016" PRIx64 "\n",
        __func__, id, t->what.c_str(), t->a.n_dev, t->a.n_layer, t->a.n_expert, t->fingerprint);
    g_tables.emplace(id, std::move(t));
    return id;
}

static const ggml_expert_assignment_table * ggml_expert_assignment_find(uint32_t id) {
    const auto it = g_tables.find(id);
    return it != g_tables.end() ? it->second.get() : nullptr;
}

uint32_t ggml_expert_assignment_from_proposal(int n_dev, int n_layer, int n_expert) {
    ggml_expert_store_assignment a;
    {
        std::lock_guard<std::mutex> lock(g_assign_mutex);
        if (!g_assign_valid || g_assign.n_dev != n_dev || g_assign.n_expert != n_expert || g_assign.n_layer < n_layer) {
            GGML_LOG_ERROR("%s: no expert assignment of %d devices, %d experts and at least %d layers was planned "
                "(the plan of the expert buffers has %s)\n", __func__, n_dev, n_expert, n_layer,
                g_assign_valid ? "other sizes" : "not run");
            if (g_assign_valid) {
                GGML_LOG_ERROR("%s: the planned assignment: devs=%d layers=%d experts=%d\n",
                    __func__, g_assign.n_dev, g_assign.n_layer, g_assign.n_expert);
            }
            return 0;
        }
        a = g_assign;
    }
    const char * what = a.has_profile ? "permuted by the routing profile" : "the proposal (contiguous, no profile)";
    return ggml_expert_assignment_add(std::move(a), what);
}

uint32_t ggml_expert_assignment_contiguous(int n_dev, int n_layer, int n_expert, const int64_t * caps) {
    if (n_dev <= 0 || n_layer <= 0 || n_expert <= 0 || n_expert > INT16_MAX ||
            (int64_t) n_layer * n_expert > (int64_t) 1 << 22 || caps == nullptr) {
        GGML_LOG_ERROR("%s: %d devices, %d layers x %d experts cannot be an expert assignment\n",
            __func__, n_dev, n_layer, n_expert);
        return 0;
    }
    std::vector<int> cap((size_t) n_dev, 0);
    int64_t sum = 0;
    for (int j = 0; j < n_dev; ++j) {
        if (caps[j] < 0) {
            GGML_LOG_ERROR("%s: device %d holds %" PRId64 " experts\n", __func__, j, caps[j]);
            return 0;
        }
        cap[(size_t) j] = (int) caps[j];
        sum += caps[j];
    }
    if (sum != n_expert) {
        GGML_LOG_ERROR("%s: the devices hold %" PRId64 " experts, the weight has %d\n", __func__, sum, n_expert);
        return 0;
    }
    ggml_expert_store_assignment a;
    ggml_expert_store_assignment_init_caps(a, n_dev, n_layer, n_expert, cap);
    for (int l = 0; l < n_layer; ++l) {
        ggml_expert_store_assignment_contiguous_layer(a, l);
        ggml_expert_store_assignment_number_layer(a, l);
    }
    return ggml_expert_assignment_add(std::move(a), "contiguous split");
}

bool ggml_expert_assignment_set_devices(uint32_t table, const int * devices, size_t count) {
    if (!devices || count == 0) return false;
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const auto it = g_tables.find(table);
    if (it == g_tables.end() || it->second->active || !it->second->device_ids.empty() ||
            count != size_t(it->second->a.n_dev)) return false;
    for (size_t i = 0; i < count; ++i) {
        if (devices[i] < 0 || std::find(devices, devices + i, devices[i]) != devices + i) return false;
    }
    it->second->device_ids.assign(devices, devices + count);
    return true;
}

bool ggml_expert_assignment_dims(uint32_t table, int * n_dev, int * n_layer, int * n_expert) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const ggml_expert_assignment_table * t = ggml_expert_assignment_find(table);
    if (t == nullptr) {
        return false;
    }
    if (n_dev    != nullptr) { *n_dev    = t->a.n_dev;    }
    if (n_layer  != nullptr) { *n_layer  = t->a.n_layer;  }
    if (n_expert != nullptr) { *n_expert = t->a.n_expert; }
    return true;
}

int ggml_expert_assignment_cap(uint32_t table, int dev) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const ggml_expert_assignment_table * t = ggml_expert_assignment_find(table);
    if (t == nullptr || dev < 0 || dev >= t->a.n_dev) {
        return -1;
    }
    return t->a.cap[(size_t) dev];
}

int ggml_expert_assignment_layer_cap(uint32_t table, int layer, int dev) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const auto * t = ggml_expert_assignment_find(table);
    if (!t || layer < 0 || layer >= t->a.n_layer || dev < 0 || dev >= t->a.n_dev) { return -1; }
    return expert_layer_capacity(t->a,layer,dev);
}

int64_t ggml_expert_assignment_load_position(uint32_t table, int layer, int expert) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const ggml_expert_assignment_table * t = ggml_expert_assignment_find(table);
    if (t == nullptr) {
        return -1;
    }
    const int dev = ggml_expert_store_table_owner(t->a, layer, expert);
    if (dev < 0) {
        return -1;
    }
    const int16_t local = t->a.local[((size_t) dev * t->a.n_layer + layer) * t->a.n_expert + expert];
    GGML_ASSERT(local >= 0);
    if (!t->a.layer_cap.empty()) {
        int64_t prefix = 0;
        for (int j=0; j<dev; ++j) { prefix += expert_layer_capacity(t->a,layer,j); }
        return prefix + local;
    }
    return t->a.cap_prefix[(size_t) dev] + local;
}

void ggml_expert_assignment_activate(uint32_t table, const ggml_tensor * const * weights, size_t n_weights) {
    std::vector<std::string> names;
    names.reserve(n_weights);
    {
        std::lock_guard<std::mutex> lock(g_table_mutex);
        const auto it = g_tables.find(table);
        if (it == g_tables.end()) {
            GGML_ABORT("%s: there is no expert assignment %u\n", __func__, table);
        }
        ggml_expert_assignment_table & t = *it->second;
        if (t.active) {
            GGML_ABORT("%s: expert assignment %u is active already\n", __func__, table);
        }
        for (size_t i = 0; i < n_weights; ++i) {
            const ggml_tensor * base = ggml_expert_assignment_weight_base(weights[i]);
            GGML_ASSERT(base != nullptr);
            const auto res = g_weight_tables.emplace(base, table);
            if (!res.second && res.first->second != table) {
                GGML_ABORT("%s: weight %s was laid out by expert assignment %u already\n",
                    __func__, base->name, res.first->second);
            }
            names.emplace_back(weights[i]->name);
        }
        t.active = true;
        GGML_LOG_DEBUG("%s: expert assignment version %u active: %s (profile=%s devs=%d layers=%d experts=%d) max/avg %.3f table %016" PRIx64 ", %zu weights\n",
            __func__, table, t.what.c_str(), t.a.has_profile ? t.a.profile_path.c_str() : "none",
            t.a.n_dev, t.a.n_layer, t.a.n_expert, t.a.imbalance_permuted, t.fingerprint, n_weights);
    }

    std::lock_guard<std::mutex> lock(g_source_hash_mutex);
    for (const std::string & name : names) {
        g_source_hash[name].assignment = table;
    }
}

void ggml_expert_assignment_release(uint32_t table) {
    if (table == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_table_mutex);
    for (auto it = g_weight_tables.begin(); it != g_weight_tables.end(); ) {
        if (it->second == table) {
            it = g_weight_tables.erase(it);
        } else {
            ++it;
        }
    }
    g_tables.erase(table);
}

int32_t ggml_expert_assignment_of_weight(const ggml_tensor * weight) {
    const ggml_tensor * base = ggml_expert_assignment_weight_base(weight);
    if (base == nullptr) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const auto it = g_weight_tables.find(base);
    return it != g_weight_tables.end() ? (int32_t) it->second : -1;
}

bool ggml_expert_assignment_is_active(uint32_t table) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const ggml_expert_assignment_table * t = ggml_expert_assignment_find(table);
    return t != nullptr && t->active;
}

int ggml_expert_assignment_owner(uint32_t table, int layer, int expert) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const ggml_expert_assignment_table * t = ggml_expert_assignment_find(table);
    return t != nullptr ? ggml_expert_store_table_owner(t->a, layer, expert) : -1;
}

const int16_t * ggml_expert_assignment_local_of(uint32_t table, int dev, int layer) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const ggml_expert_assignment_table * t = ggml_expert_assignment_find(table);
    return t != nullptr ? ggml_expert_store_table_local_of(t->a, dev, layer) : nullptr;
}

int ggml_expert_assignment_global_of(uint32_t table, int dev, int layer, int local) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const ggml_expert_assignment_table * t = ggml_expert_assignment_find(table);
    return t != nullptr ? ggml_expert_store_table_global_of(t->a, dev, layer, local) : -1;
}

int ggml_expert_assignment_slice_device(uint32_t table, int64_t expert_base, int64_t n_expert) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const ggml_expert_assignment_table * t = ggml_expert_assignment_find(table);
    return t != nullptr ? ggml_expert_store_table_slice_device(t->a, expert_base, n_expert) : -2;
}

uint64_t ggml_expert_assignment_fingerprint(uint32_t table) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    const ggml_expert_assignment_table * t = ggml_expert_assignment_find(table);
    return t != nullptr ? t->fingerprint : 0;
}

size_t ggml_expert_assignment_count(void) {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    return g_tables.size();
}

static std::mutex g_segment_mutex;
static std::unordered_map<uint64_t, std::vector<int16_t>> g_segment_rows;

static const int16_t * ggml_expert_segment_row(int expert_offset, int n_local, int n_total) {
    GGML_ASSERT(n_local > 0 && n_total >= n_local && n_total <= INT16_MAX);
    GGML_ASSERT(expert_offset >= 0 && expert_offset + n_local <= n_total);
    const uint64_t key = (uint64_t) expert_offset << 32 | (uint64_t) n_local << 16 | (uint64_t) n_total;
    std::lock_guard<std::mutex> lock(g_segment_mutex);
    auto it = g_segment_rows.find(key);
    if (it == g_segment_rows.end()) {
        std::vector<int16_t> row((size_t) n_total, (int16_t) -1);
        for (int e = 0; e < n_local; ++e) {
            row[(size_t) (expert_offset + e)] = (int16_t) e;
        }
        it = g_segment_rows.emplace(key, std::move(row)).first;
    }
    return it->second.data();
}

const int16_t * ggml_expert_store_node_lut(const ggml_tensor * node) {
    GGML_ASSERT(node != nullptr && node->op == GGML_OP_MUL_MAT_ID && node->src[0] != nullptr);
    const int n_local = (int) node->src[0]->ne[2];

    if (!ggml_mul_mat_id_is_expert_parallel(node)) {
        return ggml_expert_segment_row(0, n_local, n_local);
    }

    const int     n_total = ggml_mul_mat_id_get_n_expert_total(node);
    const int     offset  = ggml_mul_mat_id_get_expert_offset(node);
    const int32_t table   = ggml_mul_mat_id_get_assignment(node);
    if (n_local <= 0 || n_total < n_local || n_total > INT16_MAX || offset < 0 || offset + n_local > n_total) {
        GGML_ABORT("%s: node %s: expert state offset %d, local %d, total %d is inconsistent\n",
            __func__, node->name, offset, n_local, n_total);
    }
    if (table < 0) {
        GGML_ABORT("%s: node %s: the weight %s is split over the devices along the expert dim but was laid out by no "
            "expert assignment (its loader binds every such weight to the table of its model)\n",
            __func__, node->name, node->src[0]->name);
    }
    if (table == 0) {

        return ggml_expert_segment_row(offset, n_local, n_total);
    }

    const int physical = ggml_mul_mat_id_get_device(node);
    const int layer  = ggml_mul_mat_id_get_layer(node);

    std::lock_guard<std::mutex> lock(g_table_mutex);
    const ggml_expert_assignment_table * t = ggml_expert_assignment_find((uint32_t) table);
    if (t == nullptr) {
        GGML_ABORT("%s: node %s reads expert assignment %d, which does not exist (released with its model)\n",
            __func__, node->name, table);
    }
    if (!t->active) {
        GGML_ABORT("%s: node %s reads expert assignment %d before its loader activated it\n", __func__, node->name, table);
    }
    const ggml_expert_store_assignment & a = t->a;
    int device = physical;
    if (!t->device_ids.empty()) {
        const auto it = std::find(t->device_ids.begin(), t->device_ids.end(), physical);
        device = it == t->device_ids.end() ? -1 : int(it - t->device_ids.begin());
    }
    if (device < 0 || device >= a.n_dev || layer < 0 || layer >= a.n_layer || n_total != a.n_expert) {
        GGML_ABORT("%s: node %s (device %d, layer %d, %d of %d experts) has no row in expert assignment %d "
            "(devs=%d layers=%d experts=%d)\n", __func__, node->name, physical, layer, n_local, n_total,
            table, a.n_dev, a.n_layer, a.n_expert);
    }

    int64_t prefix = a.cap_prefix[device];
    if (!a.layer_cap.empty()) {
        prefix=0;
        for(int j=0;j<device;++j) { prefix+=expert_layer_capacity(a,layer,j); }
    }
    if (n_local != expert_layer_capacity(a,layer,device) || offset != prefix) {
        GGML_ABORT("%s: node %s: device %d holds experts [%d, %d) of the weight, expert assignment %d gives it the segment [%" PRId64 ", %" PRId64 ")\n",
            __func__, node->name, device, offset, offset + n_local, table,
            a.cap_prefix[(size_t) device], a.cap_prefix[(size_t) device] + a.cap[(size_t) device]);
    }
    return a.local.data() + ((size_t) device * a.n_layer + layer) * a.n_expert;
}

void ggml_expert_store_plan(
        const ggml_expert_store_plan_tensor * tensors, size_t n_tensors,
        const int * devices, int n_devices,
        int64_t slot_budget, int64_t prefill_reserve_bytes, const char * profile_path,
        ggml_expert_store_placement * placement) {
    GGML_ASSERT(placement != nullptr);

    if (n_devices > 0) {
        ggml_expert_store_set_devices(devices, n_devices);
    }
    const int n_device = n_devices > 0 ? n_devices : 0;

    placement->n_slot.assign(n_tensors, 0);
    placement->host_used.assign(n_tensors, 0);
    placement->slot_experts.assign(n_tensors, {});
    placement->slot_used  = 0;
    placement->host_bytes = 0;
    placement->host_peak  = 0;
    placement->disk_bytes = 0;
    placement->n_tail.assign(n_tensors, 0);
    placement->current_cell.assign(n_tensors, {});
    placement->next_rank.resize(n_tensors);
    placement->tail_bytes = 0;

    std::vector<size_t> stride(n_tensors, 0);
    std::vector<size_t> tensor_bytes(n_tensors, 0);
    size_t expert_bytes = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        stride[i] = ggml_expert_store_stride(tensors[i].blob_bytes, tensors[i].blob_pad, tensors[i].type_size);
        tensor_bytes[i] = (size_t) tensors[i].n_expert * stride[i];
        expert_bytes += tensor_bytes[i];
    }
    if (expert_bytes == 0) {
        return;
    }

    std::vector<size_t> order_redist(n_tensors);
    for (size_t i = 0; i < n_tensors; ++i) {
        order_redist[i] = i;
    }
    std::stable_sort(order_redist.begin(), order_redist.end(), [&](size_t a, size_t b) {
        if (tensors[a].layer     != tensors[b].layer)     return tensors[a].layer     < tensors[b].layer;
        if (tensors[a].n_expert  != tensors[b].n_expert)  return tensors[a].n_expert  < tensors[b].n_expert;
        if (stride[a]            != stride[b])            return stride[a]            < stride[b];
        return tensor_bytes[a]   < tensor_bytes[b];
    });

    std::vector<int64_t> n_slots(n_tensors, 0);
    size_t slot_used = 0;
    if (slot_budget < 0) {
        for (size_t i = 0; i < n_tensors; ++i) {
            n_slots[i] = tensors[i].n_expert;
            slot_used += (size_t) n_slots[i] * stride[i];
        }
    } else {

        for (size_t i = 0; i < n_tensors; ++i) {
            const uint64_t quota = ggml_expert_store_mul_div_floor(
                (uint64_t) slot_budget, (uint64_t) tensor_bytes[i], (uint64_t) expert_bytes);
            int64_t n = (int64_t) (quota / (uint64_t) stride[i]);
            if (n > tensors[i].n_expert) {
                n = tensors[i].n_expert;
            }

            while (n > 0 && slot_used + (size_t) n * stride[i] > (size_t) slot_budget) {
                --n;
            }
            n_slots[i] = n;
            slot_used += (size_t) n * stride[i];
        }

        while (true) {
            size_t  best = SIZE_MAX;
            int64_t best_gap = 0;
            for (const size_t i : order_redist) {
                if (n_slots[i] >= tensors[i].n_expert) {
                    continue;
                }
                if (slot_used + stride[i] > (size_t) slot_budget) {
                    continue;
                }

                const int64_t gap = (int64_t) ggml_expert_store_mul_div_floor(
                    (uint64_t) slot_budget, (uint64_t) tensor_bytes[i], (uint64_t) expert_bytes)
                    - (int64_t) ((size_t) n_slots[i] * stride[i]);
                if (best == SIZE_MAX || gap > best_gap) {
                    best     = i;
                    best_gap = gap;
                }
            }
            if (best == SIZE_MAX) {
                break;
            }
            n_slots[best]++;
            slot_used += stride[best];
        }
    }

    const std::string path = profile_path != nullptr ? profile_path : ggml_expert_store_get_profile();
    ggml_expert_store_profile profile;
    const bool have_profile = !path.empty() && ggml_expert_store_read_profile(path.c_str(), profile);
    if (!path.empty() && (!have_profile || profile.n_layer <= 0 || profile.n_expert <= 0)) {
        GGML_ABORT("%s: cannot read expert profile '%s' (missing file or no entry)\n",
            __func__, path.c_str());
    }

    if (n_device > 0) {
        int64_t n_expert_total = 0;
        int64_t n_layer_total  = 0;
        for (size_t i = 0; i < n_tensors; ++i) {
            n_expert_total = std::max(n_expert_total, tensors[i].expert_base + tensors[i].n_expert);
            n_layer_total  = std::max(n_layer_total, tensors[i].layer >= 0 ? (int64_t) tensors[i].layer + 1 : (int64_t) 0);
        }
        if (have_profile) {
            n_expert_total = std::max(n_expert_total, profile.n_expert);
            n_layer_total  = std::max(n_layer_total,  profile.n_layer);
        }
        if (final_index.load(std::memory_order_relaxed) >= 0) {
            const int64_t rg = (int64_t) saved_sample.load(std::memory_order_relaxed);
            if (rg > n_expert_total) {
                n_expert_total = rg;
            } else if (n_expert_total > rg) {
                saved_sample.store((int) n_expert_total, std::memory_order_relaxed);
            }
        }
        if (n_expert_total > 0 && n_layer_total > 0) {
            ggml_expert_store_compute_assignment(path.c_str(), have_profile ? &profile : nullptr,
                n_device, (int) n_layer_total, (int) n_expert_total);
        }
    }

    double routed_share_bytes = 0.0;
    double complement_bytes    = 0.0;
    bool   have_routed_share   = false;

    const int64_t host_budget = ggml_expert_store_host_budget();
    const int64_t disk_budget = ggml_expert_store_disk_budget();
    if ((host_budget >= 0 || disk_budget >= 0) && !have_profile) {
        GGML_ABORT("%s: a budget on the host or the disk tier needs the routing profile (the coldest "
            "experts are the ones that go to the disk), but no profile was read\n", __func__);
    }

    int64_t total_bytes = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        total_bytes += tensors[i].n_expert * (int64_t) stride[i];
    }
    placement->n_disk.assign(n_tensors, 0);
    placement->disk_experts.assign(n_tensors, {});

    placement->disk_stride.assign(n_tensors, 0);

    for (size_t i = 0; i < n_tensors; ++i) {
        const ggml_expert_store_plan_tensor & in = tensors[i];
        GGML_ASSERT(in.n_expert > 0 && in.blob_bytes > 0);

        const int64_t n_slot   = n_slots[i];
        const int64_t aligned  = (int64_t) stride[i];

        const int other_entry = final_index.load(std::memory_order_relaxed);
        if (other_entry >= 0) {
            const int other_column  = normal_index.load(std::memory_order_relaxed);
            const int current_range = final_node.load(std::memory_order_relaxed);
            int dev = -1;
            int64_t n_global = std::max<int64_t>(in.expert_base + in.n_expert,
                    (int64_t) saved_sample.load(std::memory_order_relaxed));
            if (have_profile && profile.n_expert > n_global) {
                n_global = profile.n_expert;
            }
            {
                std::lock_guard<std::mutex> lock(g_assign_mutex);
                if (g_assign_valid && in.layer >= 0 && in.layer < g_assign.n_layer && g_assign.n_expert >= n_global) {
                    n_global = g_assign.n_expert;
                    if (in.expert_base == 0 && in.n_expert == g_assign.n_expert) {
                        dev = -1;
                    } else {
                        std::vector<int> sizes(g_assign.n_dev, 0);
                        for (int e = 0; e < g_assign.n_expert; ++e) {
                            const int owner = ggml_expert_store_table_owner(g_assign, in.layer, e);
                            if (owner >= 0 && owner < g_assign.n_dev) {
                                ++sizes[owner];
                            }
                        }
                        int64_t prefix = 0;
                        for (int j = 0; j < g_assign.n_dev; ++j) {
                            if (sizes[j] && prefix == in.expert_base && sizes[j] == in.n_expert) {
                                dev = j;
                                break;
                            }
                            prefix += sizes[j];
                        }
                    }
                }
            }
            if (n_global > (int64_t) saved_sample.load(std::memory_order_relaxed)) {
                saved_sample.store((int) n_global, std::memory_order_relaxed);
            }
            const int k_want = in.layer < current_range ? other_entry : other_column;
            const int64_t k_clamped = std::max<int64_t>(0, std::min<int64_t>(n_global, (int64_t) k_want));
            std::vector<unsigned char> is_hot((size_t) n_global, 0);
            std::vector<int64_t> g_to_rank((size_t) n_global, n_global);
            if (have_profile && in.layer >= 0 && profile.n_layer > in.layer && profile.n_expert > 0) {
                std::vector<int64_t> gorder((size_t) n_global);
                for (int64_t g = 0; g < n_global; ++g) {
                    gorder[(size_t) g] = g;
                }
                auto gcount  = [&](int64_t g) { return g < profile.n_expert ? profile.at(in.layer, g) : 0; };
                auto glaunch = [&](int64_t g) { return g < profile.n_expert ? profile.launch_at(in.layer, g) : 0; };
                if (profile.has_launch()) {
                    std::stable_sort(gorder.begin(), gorder.end(), [&](int64_t a, int64_t b) {
                        const int64_t la = glaunch(a), lb = glaunch(b);
                        return la != lb ? la > lb : gcount(a) > gcount(b);
                    });
                } else {
                    std::stable_sort(gorder.begin(), gorder.end(), [&](int64_t a, int64_t b) {
                        return gcount(a) > gcount(b);
                    });
                }
                for (int64_t s = 0; s < k_clamped; ++s) {
                    is_hot[(size_t) gorder[(size_t) s]] = 1;
                }
                for (int64_t s = 0; s < n_global; ++s) {
                    g_to_rank[(size_t) gorder[(size_t) s]] = s;
                }
            } else {

                for (int64_t g = 0; g < n_global; ++g) {
                    if (((g + 1) * k_clamped) / n_global > (g * k_clamped) / n_global) {
                        is_hot[(size_t) g] = 1;
                    }
                    g_to_rank[(size_t) g] = g;
                }
            }
            std::vector<int64_t> local_hot;
            std::vector<std::pair<int64_t, int64_t>> ranked_cold;
            for (int64_t e = 0; e < in.n_expert; ++e) {
                const int64_t g = (dev == -1) ? (in.expert_base + e) : (int64_t) ggml_expert_store_global_of(dev, in.layer, (int) e);
                GGML_ASSERT(g >= 0 && g < n_global);
                if (is_hot[(size_t) g]) {
                    local_hot.push_back(e);
                } else {
                    ranked_cold.emplace_back(g_to_rank[(size_t) g], e);
                }
            }
            std::sort(ranked_cold.begin(), ranked_cold.end());
            std::vector<int64_t> local_cold;
            local_cold.reserve(ranked_cold.size());
            for (const auto & pr : ranked_cold) {
                local_cold.push_back(pr.second);
            }
            const int64_t n_slot_i = (int64_t) local_hot.size();
            const int64_t n_host_i = (int64_t) local_cold.size();
            placement->n_slot[i]       = n_slot_i;
            placement->host_used[i]    = n_host_i * aligned;
            placement->slot_experts[i] = std::move(local_hot);
            placement->n_disk[i]       = 0;
            placement->disk_experts[i].clear();
            placement->n_tail[i]       = 0;
            placement->current_cell[i].clear();
            placement->next_rank[i]    = std::move(local_cold);
            placement->slot_used      += n_slot_i * aligned;
            placement->host_bytes     += placement->host_used[i];
            continue;
        }

        std::vector<int64_t> order((size_t) in.n_expert);
        for (int64_t e = 0; e < in.n_expert; ++e) {
            order[(size_t) e] = e;
        }
        if (have_profile && in.layer >= 0 && profile.n_layer > in.layer && profile.n_expert > 0) {

            const bool rank_rows = g_group_width[0] > 0 && g_group_width[1] > 0;
            int dev = -2;
            if (!rank_rows) {
                dev = ggml_expert_store_slice_device(in.expert_base, in.n_expert);
            } else {
                std::lock_guard<std::mutex> lock(g_assign_mutex);
                if (g_assign_valid && in.layer < g_assign.n_layer) {
                    if (in.expert_base == 0 && in.n_expert == g_assign.n_expert) {
                        dev = -1;
                    } else {
                        std::vector<int> sizes(g_assign.n_dev, 0);
                        for (int e = 0; e < g_assign.n_expert; ++e) {
                            const int owner = ggml_expert_store_table_owner(g_assign, in.layer, e);
                            GGML_ASSERT(owner >= 0 && owner < g_assign.n_dev);
                            ++sizes[owner];
                        }
                        int64_t prefix = 0;
                        for (int j = 0; j < g_assign.n_dev; ++j) {
                            if (sizes[j] && prefix == in.expert_base && sizes[j] == in.n_expert) {
                                dev = j;
                                break;
                            }
                            prefix += sizes[j];
                        }
                    }
                }
            }
            if (dev == -2) {
                GGML_ABORT("%s: layer %d: experts [%" PRId64 ", %" PRId64 ") are no segment of the expert assignment\n",
                    __func__, in.layer, in.expert_base, in.expert_base + in.n_expert);
            }
            const auto global_of = [&](int64_t local) -> int64_t {
                if (dev == -1) {
                    return local;
                }
                const int g = ggml_expert_store_global_of(dev, in.layer, (int) local);
                GGML_ASSERT(g >= 0);
                return g;
            };
            const auto count_of = [&](int64_t local) -> int64_t {
                const int64_t g = global_of(local);
                return g < profile.n_expert ? profile.at(in.layer, g) : 0;
            };

            const auto launch_of = [&](int64_t local) -> int64_t {
                const int64_t g = global_of(local);
                return g < profile.n_expert ? profile.launch_at(in.layer, g) : 0;
            };
            if (profile.has_launch()) {
                std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
                    const int64_t la = launch_of(a);
                    const int64_t lb = launch_of(b);
                    if (la != lb) {
                        return la > lb;
                    }
                    return count_of(a) > count_of(b);
                });
            } else {
                std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
                    return count_of(a) > count_of(b);
                });
            }

            if (in.n_expert_used > 0) {
                int64_t traffic = 0;
                for (int64_t g = 0; g < profile.n_expert; ++g) {
                    traffic += profile.at(in.layer, g);
                }
                if (traffic > 0) {

                    std::vector<char> in_slot((size_t) in.n_expert, 0);
                    for (int64_t s = 0; s < n_slot; ++s) {
                        in_slot[(size_t) order[(size_t) s]] = 1;
                    }
                    double routed = 0.0;
                    for (int64_t e = 0; e < in.n_expert; ++e) {
                        if (in_slot[(size_t) e]) {
                            continue;
                        }
                        const int64_t c = count_of(e);
                        if (c <= 0) {
                            continue;
                        }
                        const double p = (double) c / (double) traffic;
                        routed += (1.0 - std::pow(1.0 - p, (double) (2048 * in.n_expert_used))) * (double) aligned;
                    }
                    routed_share_bytes += routed;
                    complement_bytes    += (double) (in.n_expert - n_slot) * (double) aligned;
                    have_routed_share    = true;
                }
            }
        }

        const int64_t total_i = in.n_expert * aligned;
        int64_t n_disk_forced = 0;
        if (disk_budget > 0 && total_bytes > 0) {
            const int64_t share = (int64_t) ((double) disk_budget * (double) total_i / (double) total_bytes);
            n_disk_forced = std::min<int64_t>(in.n_expert, share / aligned);
        }
        const int64_t n_slot_i = std::min<int64_t>(n_slot, in.n_expert - n_disk_forced);
        int64_t n_host_i       = in.n_expert - n_slot_i - n_disk_forced;
        if (host_budget >= 0) {
            int64_t room = 0;
            if (total_bytes > 0) {
                room = (int64_t) ((double) host_budget * (double) total_i / (double) total_bytes) / aligned;
            }
            n_host_i = std::min(n_host_i, room);
        }
        const int64_t n_disk_i = in.n_expert - n_slot_i - n_host_i;

        placement->n_slot[i]    = n_slot_i;
        placement->host_used[i] = n_host_i * aligned;
        placement->slot_experts[i].assign(order.begin(), order.begin() + (size_t) n_slot_i);
        placement->n_disk[i]    = n_disk_i;
        placement->disk_experts[i].assign(order.begin() + (size_t) (in.n_expert - n_disk_i), order.end());

        int64_t n_tail_i = 0;
        if (prefill_reserve_bytes > 0 && n_host_i > 0) {
            const uint64_t quota = ggml_expert_store_mul_div_floor(
                    (uint64_t) prefill_reserve_bytes, (uint64_t) tensor_bytes[i], (uint64_t) expert_bytes);
            n_tail_i = (int64_t) (quota / (uint64_t) aligned);
            if (n_tail_i > n_host_i) {
                n_tail_i = n_host_i;
            }
            while (n_tail_i > 0 && placement->tail_bytes + n_tail_i * aligned > prefill_reserve_bytes) {
                --n_tail_i;
            }
        }
        placement->n_tail[i] = n_tail_i;
        placement->current_cell[i].assign(order.begin() + (size_t) n_slot_i,
                                          order.begin() + (size_t) (n_slot_i + n_tail_i));
        placement->next_rank[i].assign(order.begin()+n_slot_i+placement->n_tail[i], order.begin()+n_slot_i+n_host_i);
        std::sort(placement->current_cell[i].begin(), placement->current_cell[i].end());
        placement->tail_bytes += n_tail_i * aligned;

        std::sort(placement->slot_experts[i].begin(), placement->slot_experts[i].end());
        placement->slot_used += n_slot_i * aligned;
        placement->host_bytes += placement->host_used[i];

        const int64_t pack_stride_i = (int64_t) ggml_expert_store_pack_stride((size_t) aligned);
        placement->disk_stride[i] = pack_stride_i;
        placement->disk_bytes += n_disk_i * pack_stride_i;
    }

    if (final_index.load(std::memory_order_relaxed) >= 0 && prefill_reserve_bytes > 0) {
        std::map<int, std::vector<size_t>> by_layer;
        for (size_t i = 0; i < n_tensors; ++i) {
            if (!placement->next_rank[i].empty()) {
                by_layer[tensors[i].layer].push_back(i);
            }
        }
        int64_t tail_used = 0;
        for (size_t r = 0; ; ++r) {
            bool any_more = false;
            bool any_added = false;
            for (const auto & kv : by_layer) {
                const auto & tids = kv.second;
                bool layer_has_r = true;
                int64_t pair_bytes = 0;
                for (size_t ti : tids) {
                    if (r >= placement->next_rank[ti].size()) {
                        layer_has_r = false;
                        break;
                    }
                    pair_bytes += (int64_t) stride[ti];
                }
                if (!layer_has_r) {
                    continue;
                }
                any_more = true;
                if (tail_used + pair_bytes <= prefill_reserve_bytes) {
                    for (size_t ti : tids) {
                        placement->current_cell[ti].push_back(placement->next_rank[ti][r]);
                        placement->n_tail[ti]++;
                    }
                    tail_used += pair_bytes;
                    any_added = true;
                }
            }
            if (!any_more || !any_added) {
                break;
            }
        }
        placement->tail_bytes = tail_used;
    }

    {
        std::map<int, int64_t> n_host_max;
        std::map<int, int64_t> stride_max;
        for (size_t i = 0; i < n_tensors; ++i) {

            const int64_t n_host = stride[i] > 0 ? placement->host_used[i] / (int64_t) stride[i] : 0;

            if (n_host == 0) { continue; }
            int64_t & nh = n_host_max[tensors[i].kind];
            nh = std::max(nh, n_host);
            int64_t & st = stride_max[tensors[i].kind];
            st = std::max(st, (int64_t) stride[i]);
        }
        placement->host_peak = 0;
        for (const auto & kv : n_host_max) {

            if (kv.second <= 0) {
                continue;
            }
            placement->host_peak += (kv.second + 1) * stride_max[kv.first];
        }
    }

    placement->has_routed_share = have_routed_share;
    placement->routed_share = have_routed_share && complement_bytes > 0.0
        ? routed_share_bytes / complement_bytes : 0.0;
    {
        std::lock_guard<std::mutex> lock(g_budget_mutex);
        g_plan_disk_bytes = placement->disk_bytes;
    }

    GGML_LOG_DEBUG("%s: %zu tensors, slot budget %.2f MiB: slots %.2f MiB, host %.2f MiB, scratch %.2f MiB, tail %.2f MiB\n",
        __func__, n_tensors, slot_budget / 1024.0 / 1024.0, placement->slot_used / 1024.0 / 1024.0,
        placement->host_bytes / 1024.0 / 1024.0, placement->host_peak / 1024.0 / 1024.0,
        placement->tail_bytes / 1024.0 / 1024.0);
}

static char * file_ptr(const ggml_expert_store * store, const ggml_expert_store_tensor & t, int64_t e) {
    if (store->backend == nullptr || store->backend->file_base == nullptr) {
        return nullptr;
    }
    char * base = (char *) store->backend->file_base(store->backend->user, store->device);
    if (base == nullptr) {
        return nullptr;
    }
    return base + t.file_offset[(size_t) e];
}

bool ggml_expert_store_refresh_disk_pointers(ggml_expert_store * store) {
    GGML_ASSERT(store != nullptr);
    bool changed = false;
    for (size_t i = 0; i < store->tensors.size(); ++i) {
        ggml_expert_store_tensor & t = store->tensors[i];
        if (t.n_disk <= 0 || t.table_host == nullptr) {
            continue;
        }
        for (int64_t e = 0; e < t.n_expert; ++e) {
            if (t.residency[(size_t) e] != GGML_EXPERT_STORE_DISK) {
                continue;
            }
            char * ptr = file_ptr(store, t, e);
            if (ptr != t.table_host[(size_t) e]) {
                t.table_host[(size_t) e] = ptr;
                changed = true;
            }
        }
    }
    return changed;
}

int ggml_expert_store_add_tensor(
        ggml_expert_store * store,
        int layer, int kind,
        int64_t expert_base, int64_t n_expert, size_t blob_bytes, size_t blob_pad, size_t type_size,
        const int64_t * slot_experts, int64_t n_slot,
        int64_t host_budget,
        const int64_t * disk_experts, int64_t n_disk,
        const int64_t * current_cell, int64_t n_tail, char * tail_dev) {
    GGML_ASSERT(store != nullptr);
    GGML_ASSERT(n_expert > 0);
    GGML_ASSERT(blob_bytes > 0);
    GGML_ASSERT(n_slot >= 0 && n_slot <= n_expert);
    GGML_ASSERT(n_disk >= 0 && n_slot + n_disk <= n_expert);
    GGML_ASSERT(n_tail >= 0 && n_slot + n_disk + n_tail <= n_expert);
    GGML_ASSERT(n_slot == 0 || slot_experts != nullptr);
    GGML_ASSERT(n_tail == 0 || (current_cell != nullptr && tail_dev != nullptr));

    if (store->tensors.size() >= (size_t) GGML_EXPERT_STORE_MAX_TENSORS) {
        GGML_LOG_ERROR("%s: too many expert tensors (%zu)\n", __func__, store->tensors.size());
        return -1;
    }

    const size_t stride = ggml_expert_store_stride(blob_bytes, blob_pad, type_size);
    const int64_t n_host = n_expert - n_slot - n_disk;

    if (host_budget >= 0 && n_host > 0 && host_budget < n_host * (int64_t) stride && n_disk == 0) {
        GGML_LOG_ERROR("%s: layer %d kind %d: %" PRId64 " host experts need %.2f MiB, budget is %.2f MiB\n",
            __func__, layer, kind, n_host, n_host * stride / 1024.0 / 1024.0, host_budget / 1024.0 / 1024.0);
        return -1;
    }

    ggml_expert_store_tensor t;
    t.layer      = layer;
    t.kind       = kind;
    t.expert_base = expert_base;
    t.n_expert   = n_expert;
    t.blob_bytes = blob_bytes;
    t.blob_pad   = blob_pad;
    t.type_size  = type_size;
    t.stride     = stride;
    t.n_slot     = n_slot;
    t.n_host     = n_host;
    t.n_disk     = n_disk;
    t.n_tail     = n_tail;
    t.tail_dev   = tail_dev;
    for (int64_t s = 0; s < n_tail; ++s) {
        const int64_t e = current_cell[s];
        GGML_ASSERT(e >= 0 && e < n_expert);
        t.current_cell.push_back(e);
    }

    t.residency.assign((size_t) n_expert, GGML_EXPERT_STORE_INVALID);
    t.host_offset.assign((size_t) n_expert, GGML_EXPERT_STORE_INVALID);
    t.file_offset.assign((size_t) n_expert, GGML_EXPERT_STORE_INVALID);
    t.write_hash.assign((size_t) n_expert, 0);
    t.write_hash_state.assign((size_t) n_expert, 0);

    const size_t pack_stride = ggml_expert_store_pack_stride(stride);
    for (int64_t d = 0; d < n_disk; ++d) {
        const int64_t e = disk_experts[d];
        GGML_ASSERT(e >= 0 && e < n_expert);
        t.residency[(size_t) e]  = GGML_EXPERT_STORE_DISK;
        t.file_offset[(size_t) e] = store->pack_offset + (int64_t) d * (int64_t) pack_stride;
    }
    store->pack_offset += n_disk * (int64_t) pack_stride;

    for (int64_t s = 0; s < n_slot; ++s) {
        const int64_t e = slot_experts[s];
        GGML_ASSERT(e >= 0 && e < n_expert);
        t.residency[(size_t) e] = (int32_t) s;
    }

    int64_t host_next = 0;
    for (int64_t e = 0; e < n_expert; ++e) {
        if (t.residency[(size_t) e] == GGML_EXPERT_STORE_INVALID) {
            t.host_offset[(size_t) e] = host_next;
            host_next += (int64_t) stride;
        }
    }
    GGML_ASSERT(host_next == n_host * (int64_t) stride);
    t.host_used = host_next;
#ifdef GGML_T204_LAYOUT_DIAGNOSTIC
    GGML_LOG_INFO("T204_EXPERT\t%d\t%d\t%d\t%lld\t%lld\t%zu\t%zu\n", store->device, layer, kind,
            (long long) expert_base, (long long) n_expert, blob_bytes, stride);
    for (int64_t e = 0; e < n_expert; ++e) {
        GGML_LOG_INFO("T204_SLOT\t%d\t%d\t%d\t%lld\t%d\t%lld\t%lld\n", store->device, layer, kind,
                (long long) (expert_base + e), (int)t.residency[e], (long long)t.host_offset[e], (long long)t.file_offset[e]);
    }
#endif

    GGML_LOG_DEBUG("%s: layer %d kind %d: %" PRId64 " experts, %.2f MiB data + %.2f MiB pad each, slots %" PRId64 ", host %" PRId64 "\n",
        __func__, layer, kind, n_expert, blob_bytes / 1024.0 / 1024.0, blob_pad / 1024.0 / 1024.0, n_slot, n_host);

    if (n_slot > 0) {
        const size_t slot_bytes = (size_t) n_slot * stride;
        t.slots_dev = (char *) store->backend->alloc_device(store->backend->user, slot_bytes);
        if (t.slots_dev == nullptr) {
            GGML_LOG_ERROR("%s: layer %d kind %d: cannot allocate %.2f MiB of slots\n",
                __func__, layer, kind, slot_bytes / 1024.0 / 1024.0);
            return -1;
        }
        store->slot_used += (int64_t) slot_bytes;
    }
    if (n_host > 0 && !store->backend->skip_host_arena) {
        t.host_host = (char *) store->backend->alloc_host(store->backend->user, (size_t) t.host_used, (void **) &t.host_dev);
        if (t.host_host == nullptr || t.host_dev == nullptr) {
            GGML_LOG_ERROR("%s: layer %d kind %d: cannot allocate %.2f MiB of host arena\n",
                __func__, layer, kind, t.host_used / 1024.0 / 1024.0);
            if (t.slots_dev != nullptr) {
                store->backend->free_device(store->backend->user, t.slots_dev);
            }
            return -1;
        }
        store->host_used += t.host_used;
    }

    t.slot_addr.resize((size_t) (n_slot + n_tail));
    for (int64_t s = 0; s < n_slot; ++s) {
        t.slot_addr[(size_t) s] = t.slots_dev + (size_t) s * stride;
    }

    for (int64_t s = 0; s < n_tail; ++s) {
        t.slot_addr[(size_t) (n_slot + s)] = tail_dev + (size_t) s * stride;
    }

    t.table_host = new char *[(size_t) n_expert];
    for (int64_t e = 0; e < n_expert; ++e) {
        if (t.residency[(size_t) e] >= 0) {
            t.table_host[(size_t) e] = t.slot_addr[(size_t) t.residency[(size_t) e]];
        } else if (t.residency[(size_t) e] == GGML_EXPERT_STORE_DISK) {
            t.table_host[(size_t) e] = file_ptr(store, t, e);
        } else {
            t.table_host[(size_t) e] = t.host_dev ? t.host_dev + t.host_offset[(size_t) e] : nullptr;
        }
    }

    for (int64_t e = 0; e < n_expert && t.sample_expert[0] < 0; ++e) {
        if (t.residency[(size_t) e] >= 0) {
            t.sample_expert[0] = e;
            t.sample_src[0].resize(blob_bytes);
        }
    }
    for (int64_t e = 0; e < n_expert && t.sample_expert[1] < 0; ++e) {
        if (t.residency[(size_t) e] == GGML_EXPERT_STORE_INVALID) {
            t.sample_expert[1] = e;
            t.sample_src[1].resize(blob_bytes);
        }
    }

    GGML_LOG_DEBUG("%s: layer %d kind %d: slots %" PRId64 " (%.2f MiB), host %" PRId64 " (%.2f MiB), disk %" PRId64 " (%.2f MiB), tail %" PRId64 " (%.2f MiB)\n",
        __func__, layer, kind,
        n_slot, n_slot * (double) stride / 1024.0 / 1024.0,
        n_host, host_next / 1024.0 / 1024.0,
        n_disk, n_disk * (double) stride / 1024.0 / 1024.0,
        n_tail, n_tail * (double) stride / 1024.0 / 1024.0);

    store->tensors.push_back(std::move(t));

    return (int) store->tensors.size() - 1;
}

static inline int64_t ggml_expert_store_expert_of(const ggml_expert_store_tensor & t, size_t offset) {
    return (int64_t) (offset / t.blob_bytes);
}

static void ggml_expert_store_write_impl(
        ggml_expert_store * store, int tensor_id,
        const void * data, size_t offset, size_t size, bool record_hash) {
    GGML_ASSERT(tensor_id >= 0 && tensor_id < (int) store->tensors.size());
    ggml_expert_store_tensor & t = store->tensors[(size_t) tensor_id];

    GGML_ASSERT(!store->backend->skip_host_arena && "shared expert weights are immutable");
    const uint8_t * src = (const uint8_t *) data;
    size_t written = 0;
    while (written < size) {
        const size_t cur = offset + written;
        const int64_t expert = ggml_expert_store_expert_of(t, cur);
        GGML_ASSERT(expert >= 0 && expert < t.n_expert);
        const size_t in_expert = cur - (size_t) expert * t.blob_bytes;
        const size_t n = std::min(size - written, t.blob_bytes - in_expert);

        if (t.residency[(size_t) expert] >= 0) {

            char * dst = t.slot_addr[(size_t) t.residency[(size_t) expert]] + in_expert;
            store->backend->copy_h2d(store->backend->user, dst, src + written, n);
        } else if (t.residency[(size_t) expert] == GGML_EXPERT_STORE_DISK) {

            if (store->backend->write_file == nullptr) {
                GGML_ABORT("%s: layer %d kind %d: the disk tier has no backend to write the pack file\n",
                    __func__, t.layer, t.kind);
            }
            store->backend->write_file(store->backend->user, store->device,
                t.file_offset[(size_t) expert] + (int64_t) in_expert, src + written, n);
        } else {
            char * dst = t.host_host + t.host_offset[(size_t) expert] + in_expert;
            memcpy(dst, src + written, n);
        }

        for (int s = 0; s < 2; ++s) {
            if (t.sample_expert[s] == expert && !t.sample_skip[s] && !t.sample_ready[s]) {
                if (in_expert == 0 && n == t.blob_bytes) {
                    memcpy(t.sample_src[s].data(), src + written, t.blob_bytes);
                    t.sample_ready[s] = true;
                } else {

                    t.sample_skip[s] = true;
                }
            }
        }

        if (record_hash) {
            if (in_expert == 0 && n == t.blob_bytes) {
                t.write_hash[(size_t) expert]       = ggml_expert_store_hash_expert(src + written, n);
                t.write_hash_state[(size_t) expert] = 1;
            } else {
                t.write_hash_state[(size_t) expert] = 2;
            }
        }
        t.load_bytes += (int64_t) n;
        written += n;
    }
}

void ggml_expert_store_write(
        ggml_expert_store * store, int tensor_id,
        const void * data, size_t offset, size_t size) {
    ggml_expert_store_write_impl(store, tensor_id, data, offset, size, true);
}

void ggml_expert_store_read(
        ggml_expert_store * store, int tensor_id,
        void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor_id >= 0 && tensor_id < (int) store->tensors.size());
    ggml_expert_store_tensor & t = store->tensors[(size_t) tensor_id];

    uint8_t * dst = (uint8_t *) data;
    size_t read = 0;
    while (read < size) {
        const size_t cur = offset + read;
        const int64_t expert = ggml_expert_store_expert_of(t, cur);
        GGML_ASSERT(expert >= 0 && expert < t.n_expert);
        const size_t in_expert = cur - (size_t) expert * t.blob_bytes;
        const size_t n = std::min(size - read, t.blob_bytes - in_expert);

        if (t.residency[(size_t) expert] >= 0) {
            const char * src = t.slot_addr[(size_t) t.residency[(size_t) expert]] + in_expert;
            store->backend->copy_d2h(store->backend->user, dst + read, src, n);
        } else if (t.residency[(size_t) expert] == GGML_EXPERT_STORE_DISK) {

            memcpy(dst + read, t.table_host[(size_t) expert] + in_expert, n);
        } else {
            GGML_ASSERT(t.host_host && t.host_offset[(size_t) expert] >= 0);
            memcpy(dst + read, t.host_host + t.host_offset[(size_t) expert] + in_expert, n);
        }
        read += n;
    }
}

void ggml_expert_store_memset(
        ggml_expert_store * store, int tensor_id,
        uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor_id >= 0 && tensor_id < (int) store->tensors.size());
    ggml_expert_store_tensor & t = store->tensors[(size_t) tensor_id];

    if (size == 0) {
        return;
    }

    const bool skip0  = t.sample_skip[0];
    const bool skip1  = t.sample_skip[1];
    const bool ready0 = t.sample_ready[0];
    const bool ready1 = t.sample_ready[1];

    std::vector<uint8_t> zeros(std::min(size, (size_t) (1 << 20)), value);
    size_t done = 0;
    while (done < size) {
        const size_t n = std::min(size - done, zeros.size());
        ggml_expert_store_write_impl(store, tensor_id, zeros.data(), offset + done, n, false);
        done += n;
    }

    t.sample_skip[0]  = skip0;
    t.sample_skip[1]  = skip1;
    t.sample_ready[0] = ready0;
    t.sample_ready[1] = ready1;
}

bool ggml_expert_store_verify(
        ggml_expert_store * store, int tensor_id) {
    GGML_ASSERT(tensor_id >= 0 && tensor_id < (int) store->tensors.size());
    ggml_expert_store_tensor & t = store->tensors[(size_t) tensor_id];

    std::vector<uint8_t> buf(t.blob_bytes);
    bool ok = true;

    for (int s = 0; s < 2; ++s) {
        const int64_t expert = t.sample_expert[s];
        if (expert < 0 || t.sample_skip[s] || !t.sample_ready[s]) {
            GGML_LOG_DEBUG("%s: layer %d kind %d: sample %d not available, skipped\n", __func__, t.layer, t.kind, s);
            continue;
        }

        const int32_t residency = t.residency[(size_t) expert];
        if (residency >= 0) {
            const char * dev = t.slot_addr[(size_t) residency];
            store->backend->copy_d2h(store->backend->user, buf.data(), dev, t.blob_bytes);
        } else if (residency == GGML_EXPERT_STORE_DISK) {
            memcpy(buf.data(), t.table_host[(size_t) expert], t.blob_bytes);
        } else {
            memcpy(buf.data(), t.host_host + t.host_offset[(size_t) expert], t.blob_bytes);
        }

        if (memcmp(buf.data(), t.sample_src[s].data(), t.blob_bytes) != 0) {
            GGML_LOG_ERROR("%s: layer %d kind %d expert %" PRId64 " (%s tier) does not match the source bytes\n",
                __func__, t.layer, t.kind, expert,
                residency >= 0 ? "slot" : (residency == GGML_EXPERT_STORE_DISK ? "disk" : "host"));
            ok = false;
        }
    }

    for (int s = 0; s < 2; ++s) {
        t.sample_src[s].clear();
        t.sample_src[s].shrink_to_fit();
    }

    if (ok) {
        GGML_LOG_DEBUG("%s: layer %d kind %d: byte check passed\n", __func__, t.layer, t.kind);
    }
    return ok;
}

static uint64_t ggml_expert_store_hash_range(uint64_t h, const uint8_t * p, size_t n) {
    while (n >= 8) {
        uint64_t w;
        memcpy(&w, p, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 32;
        p += 8;
        n -= 8;
    }
    if (n > 0) {
        uint64_t w = 0;
        memcpy(&w, p, n);
        h = (h ^ w) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 32;
    }
    return h;
}

uint64_t ggml_expert_store_hash_expert(const void * data, size_t size) {
    const size_t    W = GGML_EXPERT_STORE_HASH_WINDOW;
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 0x243F6A8885A308D3ULL ^ ((uint64_t) size * 0x9E3779B97F4A7C15ULL);
    if (size <= 3*W) {
        return ggml_expert_store_hash_range(h, p, size);
    }
    h = ggml_expert_store_hash_range(h, p, W);
    h = ggml_expert_store_hash_range(h, p + size/2 - W/2, W);
    h = ggml_expert_store_hash_range(h, p + size - W, W);
    return h;
}

void ggml_expert_store_set_source_hash(const char * tensor_name, int64_t expert, uint64_t hash) {
    GGML_ASSERT(tensor_name != nullptr && expert >= 0);
    std::lock_guard<std::mutex> lock(g_source_hash_mutex);
    ggml_expert_store_source_hashes & s = g_source_hash[tensor_name];
    if ((size_t) expert >= s.hash.size()) {
        s.hash.resize((size_t) expert + 1, 0);
        s.present.resize((size_t) expert + 1, 0);
    }
    s.hash[(size_t) expert]    = hash;
    s.present[(size_t) expert] = 1;
}

void ggml_expert_store_clear_source_hashes(void) {
    std::lock_guard<std::mutex> lock(g_source_hash_mutex);
    g_source_hash.clear();
}

bool ggml_expert_store_verify_placement(
        ggml_expert_store * store, int tensor_id, const char * tensor_name,
        int64_t * n_checked, int64_t * n_skipped) {
    GGML_ASSERT(tensor_id >= 0 && tensor_id < (int) store->tensors.size());
    ggml_expert_store_tensor & t = store->tensors[(size_t) tensor_id];

    int64_t checked = 0;
    int64_t skipped = 0;
    bool ok = true;

    ggml_expert_store_source_hashes src;
    bool have_src = false;
    if (tensor_name != nullptr) {
        std::lock_guard<std::mutex> lock(g_source_hash_mutex);
        const auto it = g_source_hash.find(tensor_name);
        if (it != g_source_hash.end()) {
            src      = it->second;
            have_src = true;
        }
    }

    if (!have_src) {

        skipped = t.n_expert;
    } else {

        std::vector<int64_t> global_of((size_t) t.n_expert, -1);
        int dev = -1;
        if (src.assignment != 0) {
            std::lock_guard<std::mutex> lock(g_table_mutex);
            const ggml_expert_assignment_table * tab = ggml_expert_assignment_find(src.assignment);
            if (tab == nullptr) {
                GGML_LOG_ERROR("%s: %s: the loader laid the tensor out by expert assignment %u, which does not exist\n",
                    __func__, tensor_name, src.assignment);
                ok = false;
            } else {
                if (tab->a.layer_cap.empty()) {
                    dev = ggml_expert_store_table_slice_device(tab->a, t.expert_base, t.n_expert);
                } else {
                    dev = -2;
                    if (t.layer >= 0 && t.layer < tab->a.n_layer) {
                        int64_t prefix = 0;
                        for (int j = 0; j < tab->a.n_dev; ++j) {
                            const int capacity = expert_layer_capacity(tab->a, t.layer, j);
                            if (capacity > 0 && prefix == t.expert_base && capacity == t.n_expert) {
                                dev = j;
                                break;
                            }
                            prefix += capacity;
                        }
                    }
                }
                if (dev == -2 || t.layer < 0 || t.layer >= tab->a.n_layer) {
                    GGML_LOG_ERROR("%s: %s: layer %d, experts [%" PRId64 ", %" PRId64 ") are no segment of expert assignment %u (devs=%d layers=%d experts=%d)\n",
                        __func__, tensor_name, t.layer, t.expert_base, t.expert_base + t.n_expert, src.assignment,
                        tab->a.n_dev, tab->a.n_layer, tab->a.n_expert);
                    ok = false;
                }
                for (int64_t k = 0; ok && k < t.n_expert; ++k) {
                    global_of[(size_t) k] = dev == -1 ? k : ggml_expert_store_table_global_of(tab->a, dev, t.layer, (int) k);
                    if (global_of[(size_t) k] < 0) {
                        GGML_LOG_ERROR("%s: %s: local expert %" PRId64 " of device segment %d has no global expert in expert assignment %u\n",
                            __func__, tensor_name, k, dev, src.assignment);
                        ok = false;
                    }
                }
            }
        } else if (t.expert_base != 0 || (int64_t) src.present.size() != t.n_expert) {
            GGML_LOG_ERROR("%s: %s: experts [%" PRId64 ", %" PRId64 ") of a tensor of %zu experts were written in file order, without an expert assignment\n",
                __func__, tensor_name, t.expert_base, t.expert_base + t.n_expert, src.present.size());
            ok = false;
        } else {
            for (int64_t k = 0; k < t.n_expert; ++k) {
                global_of[(size_t) k] = k;
            }
        }

        if (ok) {

            t.global_of  = global_of;
            t.assignment = src.assignment;
        }

        for (int64_t k = 0; ok && k < t.n_expert; ++k) {
            const int64_t g = global_of[(size_t) k];
            if (t.write_hash_state[(size_t) k] != 1) {

                skipped++;
                continue;
            }
            if ((size_t) g >= src.present.size() || !src.present[(size_t) g]) {
                GGML_LOG_ERROR("%s: %s: the loader registered no source hash for global expert %" PRId64 " (local %" PRId64 " of device segment %d)\n",
                    __func__, tensor_name, g, k, dev);
                ok = false;
                break;
            }
            if (src.hash[(size_t) g] != t.write_hash[(size_t) k]) {
                GGML_LOG_ERROR("%s: %s: local expert %" PRId64 " of device segment %d holds other bytes than global expert %" PRId64 " of the file (layer %d, %s tier)\n",
                    __func__, tensor_name, k, dev, g, t.layer,
                    t.residency[(size_t) k] >= 0 ? "slot" : (t.residency[(size_t) k] == GGML_EXPERT_STORE_DISK ? "disk" : "host"));
                ok = false;
                break;
            }
            checked++;
        }
    }

    if (n_checked != nullptr) {
        *n_checked = checked;
    }
    if (n_skipped != nullptr) {
        *n_skipped = skipped;
    }
    return ok;
}

void ggml_expert_store_log_stats(const ggml_expert_store * store, const char * tag) {
    int64_t hits_vram = 0;
    int64_t hits_host = 0;
    for (const ggml_expert_store_tensor & t : store->tensors) {
        hits_vram += t.stat_hits_vram;
        hits_host += t.stat_hits_host;
    }
    const int64_t total = hits_vram + hits_host;
    if (total == 0) {
        return;
    }
    GGML_LOG_DEBUG("%s: device %d: expert tier hits %" PRId64 "/%" PRId64 " (%.2f%% vram, %.2f%% host)\n",
        tag != nullptr ? tag : __func__, store->device,
        hits_vram, total, 100.0 * hits_vram / total, 100.0 * hits_host / total);
}

void ggml_expert_store_print_plan(const ggml_expert_store * store) {
    int64_t n_slot = 0;
    int64_t n_host = 0;
    int64_t n_disk = 0;
    for (const ggml_expert_store_tensor & t : store->tensors) {
        n_slot += t.n_slot;
        n_host += t.n_host;
        n_disk += t.n_disk;
    }
    GGML_LOG_DEBUG("%s: device %d: %d tensors, %" PRId64 " slots (%.2f MiB), %" PRId64 " host (%.2f MiB), %" PRId64 " disk (%.2f MiB)\n",
        __func__, store->device, (int) store->tensors.size(),
        n_slot, store->slot_used / 1024.0 / 1024.0,
        n_host, store->host_used / 1024.0 / 1024.0,
        n_disk, store->pack_offset / 1024.0 / 1024.0);
}

void ggml_expert_store_reset_stats(ggml_expert_store * store) {
    for (ggml_expert_store_tensor & t : store->tensors) {
        t.stat_hits_vram = 0;
        t.stat_hits_host = 0;
    }
}

const ggml_expert_store_tensor * ggml_expert_store_tensor_at(const ggml_expert_store * store, int tensor_id) {
    if (tensor_id < 0 || tensor_id >= (int) store->tensors.size()) {
        return nullptr;
    }
    return &store->tensors[(size_t) tensor_id];
}

bool ggml_expert_store_tensor_swap_to(ggml_expert_store_tensor * st, int64_t expert_in, int64_t expert_out,
        char * slot_dev, char ** slot_old) {
    GGML_ASSERT(st != nullptr);

    if (!st->host_dev || st->host_owner || expert_in < 0 || expert_in >= st->n_expert || expert_out < 0 || expert_out >= st->n_expert) {
        return false;
    }

    if (st->residency[(size_t) expert_in] >= 0 || st->host_offset[(size_t) expert_in] < 0) {
        return false;
    }
    if (st->residency[(size_t) expert_out] < 0) {
        return false;
    }

    if (slot_dev != nullptr && st->host_dev != nullptr &&
            slot_dev >= st->host_dev && slot_dev < st->host_dev + st->host_used) {
        return false;
    }

    const int32_t slot   = st->residency[(size_t) expert_out];
    const int64_t offset = st->host_offset[(size_t) expert_in];

    if (slot < 0 || (int64_t) slot >= st->n_slot || offset < 0 ||
            st->residency[(size_t) expert_in] != GGML_EXPERT_STORE_INVALID ||
            std::binary_search(st->current_cell.begin(), st->current_cell.end(), expert_in) ||
            std::binary_search(st->current_cell.begin(), st->current_cell.end(), expert_out)) {
        return false;
    }
    char * const  old    = st->slot_addr[(size_t) slot];

    if (slot_dev != nullptr) {
        st->slot_addr[(size_t) slot] = slot_dev;
    }

    st->residency [(size_t) expert_in] = slot;
    st->host_offset[(size_t) expert_in] = GGML_EXPERT_STORE_INVALID;
    st->residency [(size_t) expert_out] = GGML_EXPERT_STORE_INVALID;
    st->host_offset[(size_t) expert_out] = offset;

    st->table_host[(size_t) expert_in] = st->slot_addr[(size_t) slot];
    st->table_host[(size_t) expert_out] = st->host_dev + offset;

    st->swap_count += 1;
    st->swap_bytes += 2 * (int64_t) st->stride;

    if (slot_old != nullptr) {
        *slot_old = old;
    }

#ifndef NDEBUG
    GGML_ASSERT(ggml_expert_store_tensor_check(st));
#endif

    return true;
}

bool ggml_expert_store_tensor_swap(ggml_expert_store_tensor * st, int64_t expert_in, int64_t expert_out) {
    return ggml_expert_store_tensor_swap_to(st, expert_in, expert_out, nullptr, nullptr);
}

int64_t ggml_expert_store_swap_epoch(const ggml_expert_store * store) {
    if (store == nullptr) {
        return 0;
    }
    int64_t epoch = 0;
    for (const ggml_expert_store_tensor & t : store->tensors) {
        epoch += t.swap_count;
    }
    return epoch;
}

int32_t ggml_expert_store_tensor_residency(const ggml_expert_store_tensor * st, int64_t expert) {
    GGML_ASSERT(st != nullptr);
    if (expert < 0 || expert >= st->n_expert) {
        return GGML_EXPERT_STORE_INVALID;
    }
    return st->residency[(size_t) expert];
}

int64_t ggml_expert_store_tensor_host_offset(const ggml_expert_store_tensor * st, int64_t expert) {
    GGML_ASSERT(st != nullptr);
    if (expert < 0 || expert >= st->n_expert) {
        return GGML_EXPERT_STORE_INVALID;
    }
    return st->host_offset[(size_t) expert];
}

int64_t ggml_expert_store_tensor_n_slot(const ggml_expert_store_tensor * st) {
    GGML_ASSERT(st != nullptr);
    return st->n_slot;
}

int64_t ggml_expert_store_tensor_n_host(const ggml_expert_store_tensor * st) {
    GGML_ASSERT(st != nullptr);
    return st->n_host;
}

bool ggml_expert_store_tensor_check(const ggml_expert_store_tensor * st) {
    GGML_ASSERT(st != nullptr);

    if (st->n_expert <= 0 || st->stride == 0 || st->n_slot < 0 || st->n_host < 0 || st->n_disk < 0 ||
            st->n_slot + st->n_host + st->n_disk != st->n_expert ||
            (int64_t) st->residency.size() != st->n_expert ||
            (int64_t) st->host_offset.size() != st->n_expert ||
            (int64_t) st->file_offset.size() != st->n_expert ||
            (int64_t) st->slot_addr.size() != st->n_slot + st->n_tail ||
            st->table_host == nullptr ||
            st->host_used != st->n_host * (int64_t) st->stride) {
        GGML_LOG_ERROR("%s: layer %d kind %d: shape is inconsistent\n", __func__, st->layer, st->kind);
        return false;
    }

    {
        std::vector<char *> addr = st->slot_addr;
        std::sort(addr.begin(), addr.end());
        for (size_t i = 0; i < addr.size(); ++i) {
            const size_t extent = (size_t) (st->host_owner ? st->host_owner->host_used : st->host_used);
            const uintptr_t base = (uintptr_t) st->host_dev, item = (uintptr_t) addr[i];
            const bool in_arena = base != 0 && item >= base && item - base < extent;
            if (addr[i] == nullptr || in_arena || (i > 0 && addr[i] == addr[i - 1])) {
                GGML_LOG_ERROR("%s: layer %d kind %d: the slot addresses are not distinct device blocks\n",
                    __func__, st->layer, st->kind);
                return false;
            }
        }
    }

    std::vector<bool> slot_taken((size_t) (st->n_slot + st->n_tail), false);
    const int64_t host_extent = st->host_owner ? st->host_owner->host_used : st->host_used;
    std::vector<bool> host_taken((size_t) (host_extent > 0 ? host_extent / (int64_t) st->stride : 0), false);
    int64_t n_slot_seen = 0;
    int64_t n_host_seen = 0;
    int64_t n_disk_seen = 0;

    for (int64_t e = 0; e < st->n_expert; ++e) {
        const int32_t slot   = st->residency[(size_t) e];
        const int64_t offset = st->host_offset[(size_t) e];
        const char * expect  = nullptr;

        if (slot >= 0) {
            if (slot >= st->n_slot + st->n_tail || slot_taken[(size_t) slot]) {
                GGML_LOG_ERROR("%s: layer %d kind %d: expert %" PRId64 " has slot %" PRId32 "\n",
                    __func__, st->layer, st->kind, e, slot);
                return false;
            }
            slot_taken[(size_t) slot] = true;
            n_slot_seen++;
            if (offset != GGML_EXPERT_STORE_INVALID) {
                GGML_LOG_ERROR("%s: layer %d kind %d: expert %" PRId64 " is in a slot and on the host\n",
                    __func__, st->layer, st->kind, e);
                return false;
            }
            expect = st->slot_addr[(size_t) slot];
        } else if (slot == GGML_EXPERT_STORE_DISK) {

            if (st->file_offset[(size_t) e] < 0 || st->table_host[(size_t) e] == nullptr) {
                GGML_LOG_ERROR("%s: layer %d kind %d: disk expert %" PRId64 " has no pack offset\n",
                    __func__, st->layer, st->kind, e);
                return false;
            }
            if (offset != GGML_EXPERT_STORE_INVALID) {
                GGML_LOG_ERROR("%s: layer %d kind %d: disk expert %" PRId64 " is also on the host\n",
                    __func__, st->layer, st->kind, e);
                return false;
            }
            n_disk_seen++;
            expect = st->table_host[(size_t) e];
        } else if (offset >= 0) {
            if (offset % (int64_t) st->stride != 0 || offset >= host_extent ||
                    host_taken[(size_t) (offset / (int64_t) st->stride)]) {
                GGML_LOG_ERROR("%s: layer %d kind %d: expert %" PRId64 " has host offset %" PRId64 "\n",
                    __func__, st->layer, st->kind, e, offset);
                return false;
            }
            host_taken[(size_t) (offset / (int64_t) st->stride)] = true;
            n_host_seen++;
            if (st->host_dev == nullptr) {
                GGML_LOG_ERROR("%s: layer %d kind %d: expert %" PRId64 " is on the host without an arena\n",
                    __func__, st->layer, st->kind, e);
                return false;
            }
            expect = st->host_dev + offset;
        } else {
            GGML_LOG_ERROR("%s: layer %d kind %d: expert %" PRId64 " is stored nowhere\n",
                __func__, st->layer, st->kind, e);
            return false;
        }

        if (st->table_host[(size_t) e] != expect) {
            GGML_LOG_ERROR("%s: layer %d kind %d: the table entry of expert %" PRId64 " is wrong\n",
                __func__, st->layer, st->kind, e);
            return false;
        }
    }

    if (n_slot_seen != st->n_slot || n_host_seen != st->n_host || n_disk_seen != st->n_disk) {
        GGML_LOG_ERROR("%s: layer %d kind %d: %" PRId64 " slots / %" PRId64 " host / %" PRId64 " disk experts, expected %" PRId64 " / %" PRId64 " / %" PRId64 "\n",
            __func__, st->layer, st->kind, n_slot_seen, n_host_seen, n_disk_seen, st->n_slot, st->n_host, st->n_disk);
        return false;
    }

    return true;
}

int ggml_expert_store_tensor_id(const ggml_expert_store * store, const ggml_tensor * tensor) {
    for (const auto & kv : store->tensor_map) {
        if (kv.first == tensor) {
            return kv.second;
        }
    }
    return -1;
}

void ggml_expert_store_set_tensor_id(ggml_expert_store * store, const ggml_tensor * tensor, int tensor_id) {
    for (auto & kv : store->tensor_map) {
        if (kv.first == tensor) {
            kv.second = tensor_id;
            return;
        }
    }
    store->tensor_map.emplace_back(tensor, tensor_id);
}

void ggml_expert_store_set_tensor_stats(ggml_expert_store * store, int tensor_id,
        const uint32_t * counts, const uint32_t * launches, size_t n) {
    if (tensor_id < 0 || tensor_id >= (int) store->tensors.size()) {
        return;
    }
    ggml_expert_store_tensor & t = store->tensors[(size_t) tensor_id];
    t.stat_experts.assign(counts, counts + n);
    t.stat_launches.assign(launches, launches + n);
}
