# Distributed Global Dynamic Elastic GPU Memory Management

> **Status**: Proposal / Draft
>
> **Authors**: kvcached contributors
>
> **Target Version**: kvcached >= 0.x (TBD)

## 1. Motivation

### 1.1 Current Limitations

kvcached's CLI tools (`kvctl` / `kvtop`) operate exclusively through local
POSIX shared memory (`/dev/shm`). `MemInfoTracker` exposes three int64 fields
— `total_size`, `used_size`, `prealloc_size` — readable only from processes on
the same host. There is no cross-node discovery, aggregation, or coordinated
control.

In production multi-replica deployments this creates several operational pain
points:


| Pain Point                          | Impact                                                                                                              |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **No global view**                  | Operators must SSH into each machine and run `kvctl list` individually                                              |
| **No per-card aggregation**         | Multiple models share a single large GPU; there is no unified view of per-card KV cache distribution                |
| **No cluster-wide elastic control** | `kvctl limit` operates on one IPC segment at a time; there is no "rebalance all models on GPU 0" command            |
| **No alerting**                     | A replica at 95 % KV utilisation produces no warning                                                                |
| **No topology awareness**           | Scheduling decisions (e.g. where to place a new TP=2 model) require NVLink / PCIe topology that is nowhere recorded |


### 1.2 Target Deployment Scenario

The primary scenario is **large-GPU multi-model co-location**: one or more high-memory
GPUs (e.g. H100 80 GB, A100 80 GB) each hosting several small models whose KV
caches elastically share the card's memory.

```
┌─ GPU 0 (80 GB) ──────────────────────────────┐
│  kvcached_qwen2-7b    [###########------] 55% │
│  kvcached_llama3-8b   [#####-----------] 25%  │
│  kvcached_phi3-mini   [###-------------] 15%  │
│  GPU headroom                            5 %  │
└───────────────────────────────────────────────┘
```

Elastic memory management at the cluster level enables:

- **Same-card rebalance**: shift KV budget from idle models to busy ones
in real time.
- **Cross-node capacity planning**: identify which nodes/cards have headroom
for a new model.
- **Automated alerting and auto-scaling**: detect hot cards and trigger
proactive rebalancing or scale-out.

### 1.3 Why Ray (as an Optional Backend)

In most production vLLM deployments a Ray cluster already exists for
distributed inference (multi-node TP/PP). Reusing Ray for kvcached cluster
management avoids introducing new infrastructure. However, Ray **MUST NOT** be
a hard dependency — environments using standalone SGLang, Docker Compose, or
bare-metal deployments must continue to work. The design therefore treats Ray
as one pluggable transport backend alongside plain HTTP/gRPC.

---

## 2. Architecture Overview

### 2.1 Three-Layer Hierarchy

The system is organised into three layers, each with a distinct aggregation
granularity and set of responsibilities:

```
                    ┌──────────────────────────────────┐
                    │        ClusterManager            │
                    │   Global aggregation + routing   │
                    │   decisions + CLI/API backend    │
                    └──────────────┬───────────────────┘
                                   │
              ┌────────────────────┼─────────────────────┐
              ▼                    ▼                      ▼
     ┌────────────────┐  ┌────────────────┐     ┌────────────────┐
     │  NodeManager   │  │  NodeManager   │     │  NodeManager   │
     │  node-01       │  │  node-02       │ ... │  node-N        │
     │                │  │                │     │                │
     │ Node topology  │  │ Node topology  │     │ Node topology  │
     │ Node-level agg │  │ Node-level agg │     │ Node-level agg │
     │ Placement adv. │  │ Placement adv. │     │ Placement adv. │
     └───┬────┬───┬───┘  └───┬────┬───────┘     └───┬────┬───────┘
         │    │   │          │    │                   │    │
         ▼    ▼   ▼          ▼    ▼                   ▼    ▼
       GPU0 GPU1 ...       GPU0 GPU1               GPU0 GPU1
       Card  Card          Card  Card              Card  Card
       Actor Actor         Actor Actor             Actor Actor
```


| Layer            | Granularity      | Core Responsibilities                                                                                                   | Unique Information                                                                                                      |
| ---------------- | ---------------- | ----------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `GPUCardActor`   | Per GPU card     | Collect per-instance KV metrics on the card; execute same-card rebalance                                                | Card-level physical memory, per-instance KV breakdown                                                                   |
| `NodeManager`    | Per node         | Manage all CardActors on the node; expose GPU interconnect topology; node-level aggregation; model placement advisory   | **NVLink/PCIe topology matrix**, node-level resources (CPU, system memory, network bandwidth), inter-card relationships |
| `ClusterManager` | Global singleton | Cross-node aggregation; per-service summary; global scheduling decisions; hot/cold card identification; CLI/API backend | Cluster-wide view, per-service SLA metrics                                                                              |


### 2.2 Why NodeManager Is Indispensable

GPU cards on the same node are not isolated — they share NVLink/NVSwitch
fabric, PCIe root complexes, host memory, and network bandwidth. Skipping
the node layer and having `ClusterManager` directly manage hundreds of
`GPUCardActor` instances would:

1. Lose topology semantics needed for TP placement decisions.
2. Create an O(N_gpus) fan-out from a single actor.
3. Make per-node operational views (common in ops workflows) awkward to
  reconstruct.

---

## 3. Data Model

### 3.1 `MemInfoStruct` v2 (Backward-Compatible Extension)

The current shared-memory structure stores three int64 fields (24 bytes).
The v2 extension adds three more fields (48 bytes total) while remaining
backward-compatible.

**Current v1 layout (24 bytes):**

```
┌──────────────┬──────────────┬──────────────┐
│ total_size   │ used_size    │ prealloc_size│
│ (int64)      │ (int64)      │ (int64)      │
└──────────────┴──────────────┴──────────────┘
```

**Proposed v2 layout (48 bytes):**

```
┌──────────────┬──────────────┬──────────────┬──────────────┬──────────────┬──────────────┐
│ total_size   │ used_size    │ prealloc_size│ gpu_device_  │ model_name_  │ version      │
│ (int64)      │ (int64)      │ (int64)      │ index (int64)│ hash (int64) │ (int64)      │
└──────────────┴──────────────┴──────────────┴──────────────┴──────────────┴──────────────┘
```


| Field              | Type  | Description                                                     |
| ------------------ | ----- | --------------------------------------------------------------- |
| `total_size`       | int64 | Total KV cache limit in bytes (existing)                        |
| `used_size`        | int64 | Currently used KV cache in bytes (existing)                     |
| `prealloc_size`    | int64 | Pre-allocated (reserved) KV cache in bytes (existing)           |
| `gpu_device_index` | int64 | `CUDA_VISIBLE_DEVICES`-resolved GPU index this instance runs on |
| `model_name_hash`  | int64 | 64-bit hash of the served model name for reverse lookup         |
| `version`          | int64 | Struct version number (2 for this layout)                       |


**Backward compatibility strategy:**

The agent detects the version by checking the SHM file size:

```python
if st.st_size == 24:   # v1 — legacy instance
    # gpu_device_index unknown, set to -1
elif st.st_size == 48:  # v2 — new instance
    # read all six fields including gpu_device_index
```

v1 instances continue to work; the agent treats them as "unknown GPU"
and falls back to heuristic detection (e.g. matching `CUDA_VISIBLE_DEVICES`
from `/proc/<pid>/environ`).

**Implementation path:**

1. Extend `MemInfoStruct` in `kvcached/cli/utils.py` with v2 fields and
  dual `SHM_SIZE_V1` / `SHM_SIZE_V2` constants.
2. Update `MemInfoTracker.__init__` to write v2 format, populating
  `gpu_device_index` from the current CUDA device ordinal and
   `model_name_hash` from an environment variable or engine metadata.
3. Update `_detect_kvcache_ipc_names()` and `from_buffer()` to handle
  both sizes.

### 3.2 Metrics Data Structures

```python
@dataclass
class InstanceMetrics:
    """Per-kvcached-instance metrics (one instance = one model on one card)."""
    ipc_name: str
    model_name: str               # reverse-resolved from hash or env
    kv_total: int                 # bytes
    kv_used: int                  # bytes
    kv_prealloc: int              # bytes
    kv_utilization: float         # used / total
    gpu_device_index: int


@dataclass
class GPUCardMetrics:
    """Per-GPU-card aggregated metrics."""
    node_id: str
    gpu_index: int
    gpu_model: str                # e.g. "NVIDIA H100 80GB HBM3"
    gpu_total: int                # total physical VRAM (bytes)
    gpu_used: int                 # physical VRAM in use (bytes)
    gpu_free: int                 # physical VRAM free (bytes)
    kv_total: int                 # sum of all instances' kv_total
    kv_used: int                  # sum of all instances' kv_used
    kv_prealloc: int              # sum of all instances' kv_prealloc
    kv_utilization: float         # kv_used / kv_total
    gpu_headroom: int             # gpu_free — room for KV expansion
    instances: list[InstanceMetrics]
    num_instances: int
    timestamp: float


@dataclass
class NodeTopology:
    """Static topology information for a node (collected once at startup)."""
    node_id: str
    hostname: str
    ip: str
    num_gpus: int
    gpu_model: str
    gpu_interconnect: str         # "NVSwitch" / "NVLink" / "PCIe"
    nvlink_matrix: list[list[bool]]  # nvlink_matrix[i][j] = True if NVLink
    cpu_cores: int
    system_memory_total: int
    system_memory_available: int
    network_bandwidth_gbps: float
    deployed_models: list[str]


@dataclass
class NodeOverview:
    """Runtime overview for a single node."""
    node_id: str
    topology: NodeTopology
    cards: dict[int, GPUCardMetrics]   # gpu_index → metrics
    total_gpu_memory: int
    total_gpu_used: int
    total_kv_allocated: int
    total_kv_used: int
    models_on_node: dict[str, list]    # model_name → [{gpu, kv_used, ...}]
    cards_with_headroom: list[int]     # gpu indices with > threshold free
    hot_cards: list[int]               # gpu indices with utilisation > 85 %


@dataclass
class ClusterOverview:
    """Cluster-wide aggregated view."""
    nodes: dict[str, NodeOverview]
    by_service: dict[str, ServiceSummary]
    cluster_gpu_total: int
    cluster_kv_total: int
    cluster_kv_used: int
    total_gpus: int
    hot_cards: list[str]               # "node_id:gpuN" format
    cold_cards: list[str]
```

---

## 4. Layer 1 — GPUCardActor

### 4.1 Responsibilities

1. **Metrics collection**: periodically read `/dev/shm` for all kvcached
  instances whose `gpu_device_index` matches this card.
2. **GPU physical memory**: read via `pynvml` (NOT `torch.cuda` — see §4.2).
3. **Same-card rebalance**: write new `total_size` values to each instance's
  SHM segment to redistribute KV budget among co-located models.
4. **Per-instance limit control**: accept remote limit-set requests from
  `NodeManager` or `ClusterManager`.

### 4.2 Critical Constraint — No CUDA Context

A `GPUCardActor` runs as a separate process. If it calls
`torch.cuda.mem_get_info()` it will initialise a CUDA context on the target
GPU, consuming 300–800 MB of VRAM. This is unacceptable on memory-constrained
inference cards.

**Solution**: use `pynvml` exclusively for GPU queries. `pynvml` talks to the
NVIDIA driver via NVML (a C library) and does **not** create a CUDA context.

```python
import pynvml

pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
# mem.total, mem.used, mem.free — zero CUDA overhead
```

### 4.3 Instance-to-Card Mapping

When `MemInfoStruct` v2 is available, the `gpu_device_index` field directly
provides the mapping. For v1 instances the actor falls back to:

1. Scanning `/proc/<pid>/environ` for `CUDA_VISIBLE_DEVICES`.
2. Matching the PID encoded in the IPC name (`kvcached_<engine>_<PGID>`)
  against running processes.
3. If neither works, reporting the instance with `gpu_index = -1` (unknown).

### 4.4 Same-Card Rebalance

This is the core elastic scheduling operation for multi-model co-location.

**Mechanism**: the actor writes a new `total_size` into each instance's SHM
segment. The engine process detects the change on its next allocation via
`MemInfoTracker.check_and_get_resize_target()` and calls
`PageAllocator.resize()` to map or unmap virtual memory pages.

```
Rebalance trigger (e.g. qwen2 traffic spike):

  Before:                              After:
  qwen2   [###########------] 55%  →   qwen2   [################-] 80%
  llama3  [#####-----------] 25%   →   llama3  [##---------------] 10%
  phi3    [###-------------] 15%   →   phi3    [##---------------] 10%
```

**Implementation sketch:**

```python
def rebalance(self, target_ratios: dict[str, float]) -> dict[str, bool]:
    """Redistribute KV cache budget among instances on this card.

    Args:
        target_ratios: mapping of ipc_name → fraction of total KV budget.
                       Values must sum to <= 1.0.

    Returns:
        mapping of ipc_name → success boolean.
    """
    metrics = self.collect_metrics()
    allocatable = metrics.kv_total  # total KV budget across all instances

    results = {}
    for ipc_name, ratio in target_ratios.items():
        new_limit = int(allocatable * ratio)
        results[ipc_name] = self._set_instance_limit(ipc_name, new_limit)
    return results
```

**Safety constraints:**

- `new_limit` must be >= `used_size` of the target instance (cannot shrink
below what is actively in use).
- The sum of all new limits must not exceed the physical GPU headroom
reported by `pynvml`.
- A cooldown period (configurable, default 30 s) prevents thrashing from
rapid consecutive rebalances.

### 4.5 Ray Implementation

```python
@ray.remote(num_gpus=0)  # does NOT consume a GPU resource slot
class GPUCardActor:

    def __init__(self, gpu_index: int, node_id: str):
        self.gpu_index = gpu_index
        self.node_id = node_id

        pynvml.nvmlInit()
        self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        self.gpu_name = pynvml.nvmlDeviceGetName(self.gpu_handle)

    def collect_metrics(self) -> GPUCardMetrics:
        mem = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)

        instances = []
        for shm_name in _detect_kvcache_ipc_names():
            info = _read_mem_info_v2(shm_name)
            if info is None or info.gpu_device_index != self.gpu_index:
                continue
            instances.append(InstanceMetrics(
                ipc_name=shm_name,
                model_name=_resolve_model_name(info.model_name_hash),
                kv_total=info.total_size,
                kv_used=info.used_size,
                kv_prealloc=info.prealloc_size,
                kv_utilization=(info.used_size / info.total_size
                                if info.total_size else 0),
                gpu_device_index=self.gpu_index,
            ))

        kv_total = sum(i.kv_total for i in instances)
        kv_used = sum(i.kv_used for i in instances)
        kv_prealloc = sum(i.kv_prealloc for i in instances)

        return GPUCardMetrics(
            node_id=self.node_id,
            gpu_index=self.gpu_index,
            gpu_model=self.gpu_name,
            gpu_total=mem.total,
            gpu_used=mem.used,
            gpu_free=mem.free,
            kv_total=kv_total,
            kv_used=kv_used,
            kv_prealloc=kv_prealloc,
            kv_utilization=kv_used / kv_total if kv_total else 0,
            gpu_headroom=mem.free,
            instances=instances,
            num_instances=len(instances),
            timestamp=time.time(),
        )

    def set_instance_limit(self, ipc_name: str, new_limit: int) -> bool:
        return _update_kv_cache_limit(ipc_name, new_limit) is not None

    def rebalance(self, target_ratios: dict[str, float]) -> dict[str, bool]:
        # ... (see §4.4)
        ...
```

### 4.6 Non-Ray (HTTP) Implementation

For deployments without Ray, the same logic runs as a lightweight HTTP server
(one per node, handling all local GPUs, or one per GPU):

```
GET  /gpu/{index}/metrics          → GPUCardMetrics (JSON)
POST /gpu/{index}/rebalance        → {"target_ratios": {...}}
POST /gpu/{index}/instance/{ipc}/limit  → {"new_limit": <bytes>}
```

---

## 5. Layer 2 — NodeManager

### 5.1 Responsibilities

1. **Lifecycle management**: create and supervise all `GPUCardActor` instances
  on the node.
2. **Topology detection**: detect NVLink/NVSwitch/PCIe interconnect between
  local GPUs (one-time, at startup).
3. **Node-level aggregation**: aggregate card metrics into a per-node overview.
4. **Placement advisory**: given a model's memory requirement and TP size,
  recommend which GPU(s) on this node are the best fit, considering both
   headroom and interconnect topology.

### 5.2 Topology Detection

GPU interconnect topology is critical for placement decisions. A TP=2 model
should be placed on two GPUs connected by NVLink, not PCIe.

**Detection via `pynvml`:**

```python
def _detect_topology(self) -> NodeTopology:
    pynvml.nvmlInit()
    num_gpus = pynvml.nvmlDeviceGetCount()

    nvlink_matrix = [[False] * num_gpus for _ in range(num_gpus)]
    for i in range(num_gpus):
        handle_i = pynvml.nvmlDeviceGetHandleByIndex(i)
        for link_id in range(pynvml.NVML_NVLINK_MAX_LINKS):
            try:
                state = pynvml.nvmlDeviceGetNvLinkState(handle_i, link_id)
                if state != pynvml.NVML_FEATURE_ENABLED:
                    continue
                remote_pci = pynvml.nvmlDeviceGetNvLinkRemotePciInfo_v2(
                    handle_i, link_id)
                for j in range(num_gpus):
                    if j == i:
                        continue
                    handle_j = pynvml.nvmlDeviceGetHandleByIndex(j)
                    pci_j = pynvml.nvmlDeviceGetPciInfo(handle_j)
                    if remote_pci.busId == pci_j.busId:
                        nvlink_matrix[i][j] = True
            except pynvml.NVMLError:
                continue

    interconnect = "NVSwitch" if all(
        nvlink_matrix[i][j]
        for i in range(num_gpus)
        for j in range(num_gpus)
        if i != j
    ) else "NVLink" if any(
        any(row) for row in nvlink_matrix
    ) else "PCIe"

    handle_0 = pynvml.nvmlDeviceGetHandleByIndex(0)
    return NodeTopology(
        node_id=self.node_id,
        hostname=socket.gethostname(),
        ip=self._get_node_ip(),
        num_gpus=num_gpus,
        gpu_model=pynvml.nvmlDeviceGetName(handle_0),
        gpu_interconnect=interconnect,
        nvlink_matrix=nvlink_matrix,
        cpu_cores=os.cpu_count() or 0,
        system_memory_total=os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'),
        system_memory_available=_get_available_memory(),
        network_bandwidth_gbps=_detect_network_bandwidth(),
        deployed_models=[],  # populated dynamically from card metrics
    )
```

### 5.3 Node-Level Aggregation

```python
def get_node_overview(self) -> NodeOverview:
    card_futures = {
        idx: actor.collect_metrics.remote()
        for idx, actor in self.card_actors.items()
    }
    card_metrics = {idx: ray.get(f) for idx, f in card_futures.items()}

    total_gpu_mem = sum(m.gpu_total for m in card_metrics.values())
    total_gpu_used = sum(m.gpu_used for m in card_metrics.values())
    total_kv = sum(m.kv_total for m in card_metrics.values())
    total_kv_used = sum(m.kv_used for m in card_metrics.values())

    # Per-model aggregation within this node
    models_on_node: dict[str, list] = {}
    for idx, m in card_metrics.items():
        for inst in m.instances:
            models_on_node.setdefault(inst.model_name, []).append({
                "gpu_index": idx,
                "kv_used": inst.kv_used,
                "kv_total": inst.kv_total,
                "kv_utilization": inst.kv_utilization,
            })

    return NodeOverview(
        node_id=self.node_id,
        topology=self.topology,
        cards=card_metrics,
        total_gpu_memory=total_gpu_mem,
        total_gpu_used=total_gpu_used,
        total_kv_allocated=total_kv,
        total_kv_used=total_kv_used,
        models_on_node=models_on_node,
        cards_with_headroom=[
            idx for idx, m in card_metrics.items()
            if m.gpu_headroom > 2 * 1024**3
        ],
        hot_cards=[
            idx for idx, m in card_metrics.items()
            if m.kv_utilization > 0.85
        ],
    )
```

### 5.4 Topology-Aware Placement Advisory

When the cluster needs to place a new model, `NodeManager` evaluates whether
this node can accommodate it, considering both memory headroom and GPU
interconnect:

```python
def find_placement_for_model(
    self,
    model_mem_requirement: int,
    tp_size: int = 1,
) -> list[int] | None:
    """Find the best GPU placement for a new model on this node.

    Returns:
        List of GPU indices if placement is feasible, None otherwise.
    """
    overview = self.get_node_overview()

    candidates = [
        idx for idx, m in overview.cards.items()
        if m.gpu_headroom >= model_mem_requirement
    ]

    if tp_size == 1:
        if not candidates:
            return None
        # Pick the card with lowest current KV utilisation
        return [min(candidates,
                    key=lambda i: overview.cards[i].kv_utilization)]

    # tp_size > 1: find NVLink-connected GPU groups
    for i in candidates:
        group = [i]
        for j in candidates:
            if j != i and self.topology.nvlink_matrix[i][j]:
                group.append(j)
                if len(group) == tp_size:
                    return group

    # Fallback: PCIe-connected group (slower but functional)
    if len(candidates) >= tp_size:
        sorted_by_util = sorted(
            candidates,
            key=lambda i: overview.cards[i].kv_utilization,
        )
        return sorted_by_util[:tp_size]

    return None
```

### 5.5 Ray Implementation

```python
@ray.remote(num_gpus=0)
class NodeManager:

    def __init__(self, node_id: str):
        self.node_id = node_id
        self.topology = self._detect_topology()
        self.card_actors: dict[int, ray.ActorHandle] = {}
        self._init_card_actors()

    def _init_card_actors(self):
        for gpu_idx in range(self.topology.num_gpus):
            actor_name = f"kvcached-card-{self.node_id}-gpu{gpu_idx}"
            self.card_actors[gpu_idx] = GPUCardActor.options(
                name=actor_name,
                num_gpus=0,
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=self.node_id, soft=False),
            ).remote(gpu_idx, self.node_id)

    # get_node_overview(), find_placement_for_model() — see above

    def rebalance_card(
        self, gpu_index: int, target_ratios: dict[str, float]
    ) -> dict[str, bool]:
        """Delegate rebalance to the specific GPUCardActor."""
        actor = self.card_actors[gpu_index]
        return ray.get(actor.rebalance.remote(target_ratios))
```

### 5.6 Non-Ray (HTTP) Implementation

Without Ray, `NodeManager` runs as a single HTTP daemon per node:

```
GET  /node/topology                → NodeTopology (JSON)
GET  /node/overview                → NodeOverview (JSON)
POST /node/placement               → {"mem_requirement": ..., "tp_size": ...}
POST /node/gpu/{index}/rebalance   → {"target_ratios": {...}}
GET  /node/gpu/{index}/metrics     → GPUCardMetrics (JSON)
```

---

## 6. Layer 3 — ClusterManager

### 6.1 Responsibilities

1. **Node discovery**: auto-discover `NodeManager` actors (via Ray) or
  registered HTTP endpoints.
2. **Cluster-level aggregation**: combine all `NodeOverview` data into a
  global `ClusterOverview`.
3. **Per-service aggregation**: roll up metrics by model name across all
  nodes and cards.
4. **Global scheduling**: find the best node + GPU(s) for a new model
  deployment.
5. **Hot/cold detection**: identify cards whose KV utilisation exceeds or
  falls below configurable thresholds.
6. **API backend**: serve the REST API consumed by `kvctl cluster` and
  external monitoring dashboards.

### 6.2 Node Discovery

**Ray backend**: iterate `ray.nodes()` and spawn a `NodeManager` per live
node.

```python
def _discover_nodes(self):
    for node in ray.nodes():
        if not node["Alive"]:
            continue
        node_id = node["NodeID"]
        if node_id in self.node_managers:
            continue
        num_gpus = int(node["Resources"].get("GPU", 0))
        if num_gpus == 0:
            continue  # skip CPU-only nodes
        nm = NodeManager.options(
            name=f"kvcached-node-{node_id}",
            num_gpus=0,
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=node_id, soft=False),
        ).remote(node_id)
        self.node_managers[node_id] = nm
```

**HTTP backend**: read a static config file or query a service registry
(e.g. Consul, K8s endpoints):

```yaml
# cluster-config.yaml
nodes:
  - id: node-01
    endpoint: http://10.0.1.1:9100
  - id: node-02
    endpoint: http://10.0.1.2:9100
```

### 6.3 Cluster-Level Aggregation

```python
def get_cluster_overview(self) -> ClusterOverview:
    node_futures = {
        nid: nm.get_node_overview.remote()
        for nid, nm in self.node_managers.items()
    }
    node_overviews = {nid: ray.get(f) for nid, f in node_futures.items()}

    # Per-service roll-up
    service_map: dict[str, ServiceSummary] = {}
    hot_cards, cold_cards = [], []
    for nid, overview in node_overviews.items():
        for model_name, placements in overview.models_on_node.items():
            svc = service_map.setdefault(model_name, ServiceSummary(
                model_name=model_name, replicas=[], total_kv=0,
                total_kv_used=0))
            for p in placements:
                svc.replicas.append({"node": nid, **p})
                svc.total_kv += p["kv_total"]
                svc.total_kv_used += p["kv_used"]

        for idx in overview.hot_cards:
            hot_cards.append(f"{nid}:gpu{idx}")
        cold_idxs = [
            idx for idx, m in overview.cards.items()
            if m.kv_utilization < 0.2
        ]
        for idx in cold_idxs:
            cold_cards.append(f"{nid}:gpu{idx}")

    return ClusterOverview(
        nodes=node_overviews,
        by_service=service_map,
        cluster_gpu_total=sum(n.total_gpu_memory for n in node_overviews.values()),
        cluster_kv_total=sum(n.total_kv_allocated for n in node_overviews.values()),
        cluster_kv_used=sum(n.total_kv_used for n in node_overviews.values()),
        total_gpus=sum(n.topology.num_gpus for n in node_overviews.values()),
        hot_cards=hot_cards,
        cold_cards=cold_cards,
    )
```

### 6.4 Global Model Placement

```python
def find_best_node_for_model(
    self,
    model_mem_requirement: int,
    tp_size: int = 1,
) -> tuple[str, list[int]] | None:
    """Find the best (node, gpu_indices) for a new model.

    Strategy: prefer the node with the lowest overall KV utilisation
    among those that have a feasible placement.
    """
    candidates = {}
    for nid, nm in self.node_managers.items():
        placement = ray.get(
            nm.find_placement_for_model.remote(model_mem_requirement, tp_size))
        if placement is not None:
            overview = ray.get(nm.get_node_overview.remote())
            util = (overview.total_kv_used / overview.total_kv_allocated
                    if overview.total_kv_allocated else 0)
            candidates[nid] = (placement, util)

    if not candidates:
        return None

    best_node = min(candidates, key=lambda nid: candidates[nid][1])
    return (best_node, candidates[best_node][0])
```

### 6.5 REST API

The `ClusterManager` exposes an HTTP API (whether running as a Ray actor
with an embedded HTTP server, or as a standalone process):

```
# Cluster-wide
GET  /api/v1/cluster/overview                  → ClusterOverview
GET  /api/v1/cluster/services                  → {service_name: ServiceSummary}
GET  /api/v1/cluster/hot-cards                  → [card identifiers]

# Node-level
GET  /api/v1/nodes                              → [node_id, ...]
GET  /api/v1/nodes/{node_id}/overview           → NodeOverview
GET  /api/v1/nodes/{node_id}/topology           → NodeTopology

# Card-level
GET  /api/v1/nodes/{node_id}/gpu/{index}/metrics → GPUCardMetrics

# Actions
POST /api/v1/nodes/{node_id}/gpu/{index}/rebalance
     Body: {"target_ratios": {"ipc_name": 0.5, ...}}

POST /api/v1/nodes/{node_id}/gpu/{index}/instance/{ipc}/limit
     Body: {"new_limit": <bytes>}

POST /api/v1/cluster/placement
     Body: {"model_mem_requirement": <bytes>, "tp_size": 1}
     Response: {"node_id": "...", "gpu_indices": [0, 1]}
```

---

## 7. CLI Enhancement — `kvctl cluster`

### 7.1 New Subcommands

```
kvctl cluster overview       Cluster-wide KV cache overview (default)
kvctl cluster nodes          List all nodes with summary
kvctl cluster node <id>      Detailed view for a single node
kvctl cluster gpu <node:idx> Detailed view for a single GPU card
kvctl cluster services       Per-service aggregated view
kvctl cluster rebalance <node:gpu> --ratios '{"model": 0.5, ...}'
kvctl cluster limit <node:gpu:ipc> <size>
kvctl cluster top            Live TUI (curses) with cluster-wide view
kvctl cluster placement      Find best placement for a new model
```

### 7.2 Cluster TUI Layout

```
$ kvctl cluster top

╔══════════════════════════════════════════════════════════════════════════╗
║                      kvcached Cluster Overview                          ║
║   3 nodes │ 12 GPUs │ 960 GB total │ KV used: 580/840 GB (69.0%)       ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                         ║
║  ▶ Node: gpu-node-01 (H100 x4, NVSwitch) ── KV: 280/320 GB (87.5%)    ║
║  │                                                                      ║
║  │  GPU 0 ── KV 68.5/76.0 GB (90.1%) ⚠                                ║
║  │  │  qwen2-7b     [###############---]  35.2G (46.3%)                 ║
║  │  │  llama3-8b    [############------]  25.8G (33.9%)                 ║
║  │  │  phi3-mini    [#####-------------]   7.5G  (9.9%)                 ║
║  │  │  headroom: 3.5 GB                                                 ║
║  │  │                                                                   ║
║  │  GPU 1 ── KV 72.0/76.0 GB (94.7%) 🔴                                ║
║  │  │  qwen2-7b     [################--]  40.0G (52.6%)                 ║
║  │  │  mistral-7b   [#############-----]  32.0G (42.1%)                 ║
║  │  │  headroom: 0.5 GB                                                 ║
║  │  ...                                                                 ║
║                                                                         ║
║  ▶ Node: gpu-node-02 (H100 x4, NVLink pairs) ── KV: 180/320 GB (56%)  ║
║  │  GPU 0 ── KV 50.0/76.0 GB (65.8%)                                   ║
║  │  ...                                                                 ║
║                                                                         ║
╠══════════════════════════════════════════════════════════════════════════╣
║  Service Summary:                                                       ║
║    qwen2-7b:    3 replicas on 2 nodes │ KV: 105.2G │ Avg: 78.5%        ║
║    llama3-8b:   1 replica  on 1 node  │ KV:  25.8G │ Avg: 33.9%        ║
║    mistral-7b:  2 replicas on 2 nodes │ KV:  54.0G │ Avg: 55.2%        ║
╠══════════════════════════════════════════════════════════════════════════╣
║  [n] node detail  [g] gpu detail  [r] rebalance  [d] deploy  [q] quit  ║
╚══════════════════════════════════════════════════════════════════════════╝
```

### 7.3 Node Detail View (press `n`)

```
Node: gpu-node-01 (H100 x4)

GPU Topology (NVSwitch — full mesh):
       GPU0  GPU1  GPU2  GPU3
GPU0    -    NVL   NVL   NVL
GPU1   NVL    -    NVL   NVL
GPU2   NVL   NVL    -    NVL
GPU3   NVL   NVL   NVL    -

Resources: 128 CPU cores │ 512 GB RAM │ 400 Gbps IB

Deployed Models:
  qwen2-7b:   GPU 0, GPU 1 (TP=1 × 2 replicas)
  llama3-8b:  GPU 0
  mistral-7b: GPU 1
  phi3-mini:  GPU 0, GPU 2
```

---

## 8. Transport Abstraction (Pluggable Backend)

To avoid hard-coupling to Ray, all inter-layer communication goes through
an abstract interface:

```python
from abc import ABC, abstractmethod


class CardActorInterface(ABC):
    @abstractmethod
    def collect_metrics(self) -> GPUCardMetrics: ...
    @abstractmethod
    def set_instance_limit(self, ipc_name: str, new_limit: int) -> bool: ...
    @abstractmethod
    def rebalance(self, target_ratios: dict[str, float]) -> dict[str, bool]: ...


class NodeManagerInterface(ABC):
    @abstractmethod
    def get_node_overview(self) -> NodeOverview: ...
    @abstractmethod
    def find_placement_for_model(self, mem_req: int, tp: int) -> list[int] | None: ...
    @abstractmethod
    def rebalance_card(self, gpu_idx: int, ratios: dict[str, float]) -> dict[str, bool]: ...


class ClusterManagerInterface(ABC):
    @abstractmethod
    def get_cluster_overview(self) -> ClusterOverview: ...
    @abstractmethod
    def find_best_node_for_model(self, mem_req: int, tp: int) -> tuple[str, list[int]] | None: ...
```

**Backend implementations:**


| Backend        | Transport                                 | Service Discovery                  | Deployment                 |
| -------------- | ----------------------------------------- | ---------------------------------- | -------------------------- |
| `RayBackend`   | Ray actor calls (`actor.method.remote()`) | `ray.nodes()` + Named Actors       | Ray cluster (vLLM native)  |
| `HttpBackend`  | HTTP/gRPC                                 | Static config or K8s Endpoints API | DaemonSet + central server |
| `LocalBackend` | Direct function calls                     | Local `/dev/shm` scan              | Single-node dev / testing  |


---

## 9. Observability Integration

### 9.1 Prometheus Metrics

An optional Prometheus exporter runs alongside (or inside) the
`ClusterManager`, scraping all layers:

```
# Card-level gauges
kvcached_kv_cache_total_bytes{node="node-01",gpu="0",model="qwen2-7b"} 42949672960
kvcached_kv_cache_used_bytes{node="node-01",gpu="0",model="qwen2-7b"}  34359738368
kvcached_kv_cache_prealloc_bytes{node="node-01",gpu="0",model="qwen2-7b"} 4294967296
kvcached_kv_cache_utilization_ratio{node="node-01",gpu="0",model="qwen2-7b"} 0.80
kvcached_gpu_memory_total_bytes{node="node-01",gpu="0"} 85899345920
kvcached_gpu_memory_used_bytes{node="node-01",gpu="0"}  68719476736

# Node-level gauges
kvcached_node_kv_total_bytes{node="node-01"} 309237645312
kvcached_node_hot_cards{node="node-01"} 2

# Cluster-level gauges
kvcached_cluster_kv_total_bytes 960000000000
kvcached_cluster_kv_used_bytes  580000000000

# Operational counters
kvcached_rebalance_ops_total{node="node-01",gpu="0"} 42
kvcached_page_map_ops_total{node="node-01",gpu="0",model="qwen2-7b"} 15234
```

### 9.2 Alerting Rules (Example)

```yaml
groups:
  - name: kvcached
    rules:
      - alert: KVCacheHighUtilization
        expr: kvcached_kv_cache_utilization_ratio > 0.90
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "KV cache utilisation > 90 % on {{ $labels.node }}:GPU{{ $labels.gpu }} ({{ $labels.model }})"

      - alert: GPUHeadroomLow
        expr: kvcached_gpu_memory_total_bytes - kvcached_gpu_memory_used_bytes < 2147483648
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "GPU headroom < 2 GB on {{ $labels.node }}:GPU{{ $labels.gpu }}"
```

---

## 10. Implementation Roadmap


| Phase       | Scope                              | Deliverables                                                                                                                        | Effort   |
| ----------- | ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | -------- |
| **Phase 1** | `MemInfoStruct` v2                 | Extend SHM struct with `gpu_device_index`, `model_name_hash`, `version`; backward-compatible reader; update `MemInfoTracker` writer | ~2 days  |
| **Phase 2** | `GPUCardActor` + local aggregation | Card-level metrics collection via `pynvml`; same-card rebalance; HTTP endpoint for non-Ray mode                                     | ~1 week  |
| **Phase 3** | `NodeManager` + topology           | NVLink topology detection; node-level aggregation; placement advisory; `kvctl cluster node` command                                 | ~1 week  |
| **Phase 4** | `ClusterManager` + CLI             | Cluster-level aggregation; `kvctl cluster` TUI; REST API; service-level roll-up                                                     | ~1 week  |
| **Phase 5** | Ray backend                        | Ray actor implementations for all three layers; Named Actor discovery; integration testing with multi-node vLLM                     | ~1 week  |
| **Phase 6** | Observability                      | Prometheus exporter; Grafana dashboard JSON; alerting rule templates                                                                | ~3 days  |
| **Phase 7** | Automated rebalance                | Policy-driven auto-rebalance based on traffic patterns and KV utilisation thresholds                                                | ~2 weeks |


---

## 11. Configuration

### 11.1 Cluster Configuration File

```yaml
# kvcached-cluster.yaml

cluster:
  name: "production-llm-cluster"
  backend: "ray"           # "ray" | "http" | "local"

  # Ray backend settings (ignored for other backends)
  ray:
    address: "auto"        # or "ray://<head-node>:10001"

  # HTTP backend settings (ignored for other backends)
  http:
    nodes:
      - id: node-01
        endpoint: http://10.0.1.1:9100
      - id: node-02
        endpoint: http://10.0.1.2:9100

  # Metrics collection
  metrics:
    collection_interval_seconds: 5
    prometheus_export: true
    prometheus_port: 9090

  # Rebalance policy
  rebalance:
    enabled: false                  # Phase 7 — auto-rebalance
    high_threshold: 0.85            # trigger rebalance above this
    low_threshold: 0.20             # consider shrinking below this
    cooldown_seconds: 30
    strategy: "proportional"        # "proportional" | "equal" | "priority"

  # Alerting thresholds
  alerts:
    kv_utilization_warning: 0.85
    kv_utilization_critical: 0.95
    gpu_headroom_critical_bytes: 2147483648  # 2 GB
```

### 11.2 Environment Variables


| Variable                    | Default   | Description                           |
| --------------------------- | --------- | ------------------------------------- |
| `KVCACHED_CLUSTER_BACKEND`  | `"local"` | Override backend selection            |
| `KVCACHED_CLUSTER_CONFIG`   | `""`      | Path to cluster config YAML           |
| `KVCACHED_METRICS_INTERVAL` | `5`       | Metrics collection interval (seconds) |
| `KVCACHED_PROMETHEUS_PORT`  | `9090`    | Prometheus exporter port              |


---

## 12. Security Considerations

- **SHM access**: `/dev/shm` files are created with mode `0o666` (current
behaviour). In production, restrict to the kvcached group or use POSIX
ACLs.
- **API authentication**: the cluster REST API should support token-based
auth (e.g. Bearer token) in production. Phase 1–4 can omit this for
internal-only clusters.
- **Ray security**: when using Ray, enable Ray's TLS and authentication
features for multi-tenant clusters.
- **Rebalance authorization**: auto-rebalance (Phase 7) should be gated
behind an explicit opt-in flag to prevent unintended limit changes.

---

## Appendix A: Interaction with Existing kvcached Components

### A.1 Resize Control Flow (Unchanged)

The distributed management system **does not bypass** the existing resize
mechanism. The control flow remains:

```
kvctl / GPUCardActor / ClusterManager
         │
         │  writes new total_size to /dev/shm
         ▼
   MemInfoTracker.check_and_get_resize_target()
         │  (called during PageAllocator.alloc_page)
         │  detects total_size change
         ▼
   PageAllocator.resize(new_mem_size)
         │
         │  maps / unmaps virtual memory pages
         ▼
   CUDA VMM (cuMemMap / cuMemUnmap)
```

The engine process remains the sole entity that executes CUDA VMM operations.
External agents only communicate intent by modifying the SHM segment.

### A.2 Compatibility with Controller

The existing `controller/frontend.py` (multi-model router) continues to
operate independently. Future integration (Phase 7+) may feed KV utilisation
data into the router's load-balancing decisions, preferring replicas with
more KV headroom.

### A.3 Compatibility with TP/PP IPC

The Unix domain socket mechanism in `tp_ipc_util.py` for tensor-parallel
worker coordination is orthogonal to the cluster management layer. They
operate at different scopes:

- **TP IPC**: intra-instance, same-node, between workers of a single model
- **Cluster management**: inter-instance, potentially cross-node, between
the management plane and the data plane

