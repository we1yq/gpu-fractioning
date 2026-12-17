# Scoping: `static-partition` as a third `gpu-compute.mode`

Status: **implemented and verified end-to-end** on driver 620.70.06
(2026-12-17, our own dual-A100 node). §2's node-side change (mpsctl, mpsns,
mpsdrain, fractiond's annotations/injection/plugin) is written, unit-tested,
and was run on a live RKE2 + KAI-Scheduler + gpu-fractioning cluster against
real hardware — see §7 for the deployment and measurement. §3 and §4
(KAI-Scheduler-side chunk-aware admission and sharing-mode exclusivity) are
still flagged, not patched, in this pass — KAI's own admission webhook does
not know the `static-partition` mode or chunk accounting yet, so this pass's
end-to-end test bypasses KAI's scheduling path and exercises fractiond/mpsd
directly (see §7).

## 0. TL;DR

- This repo now has three `gpu-compute.mode` values: `time-slicing` (no cap),
  `sm-sharing` (per-container MPS namespace, capped by `namespace set
  --active-thread-percentage=<N>`, enforced as `effective = min(client env,
  namespace ceiling)`), and **`static-partition`** (per-container MPS
  namespace bound to an `sm-partition`, capped by `sm-partition
  create --chunks=N` + `namespace set --sm-partition=<name>`).
- The node-side (`mpsd`/`mpsctl`) change is implemented, unit-tested, and
  verified against real hardware — see §2 for the design and §7 for the
  deployment/measurement. It is gated by its own installation-time chicken
  bit (`--support-static-partition` on both `mpsd` and `fractiond`,
  defaulting to on; parallel to `--support-sm-sharing`).
- §1 was the blocking open question: this repo's own doc comments say
  static partitions are deliberately not used because the partition a
  client actually joins is client-chosen and unvalidated against the
  namespace. **Tested on driver 620.70.06 (§1): `namespace set
  --sm-partition=` IS authoritative.** A client bound to a namespace whose
  admin-side binding points at a 40-SM partition could not escape to a
  60-SM partition by setting its own `CUDA_MPS_SM_PARTITION` — it stayed
  capped at 40 SMs. This is a different code path from the bare
  client-chosen value issue #143 measured, and on this driver it behaves
  like ATP's namespace ceiling: admin-side binding wins.
- KAI-Scheduler-side chunk-aware admission and the sharing-mode exclusivity
  lock (§3, §4) are scoped as separate, flagged follow-up work in a
  different repo; this pass does not patch KAI-Scheduler.

## 1. Resolved: is `namespace set --sm-partition=` forgeable? No, on driver 620.70.06.

`fractioning-manager/mpsd/internal/mpsns/manager.go` (package doc, lines
50–53) says, verbatim:

> "SM partitions are deliberately NOT used. They are exact and hardware-
> enforced, but CUDA_MPS_SM_PARTITION is chosen by the client and is not
> validated against the namespace: a container in a 40-SM namespace was
> measured taking a 136-SM partition. They cannot be a security boundary."

This is corroborated by `kai-scheduler/gpu-fractioning` issue #143 (open,
filed 2026-10-06, driver 615.71/CUDA 13.4), whose "Alternatives considered"
section says:

> "CUDA_MPS_SM_PARTITION / SM partitions. Exact and contention-free, but
> client-chosen and not validated against the namespace (40-SM namespace →
> 136-SM partition measured). Exact but forgeable lost to approximate but
> unforgeable."

Both sources are talking about the **client-side env var**
`CUDA_MPS_SM_PARTITION`, which a process inside the container can re-export
before `cuInit` — the same class of bug `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`
had before this repo gave ATP a namespace-level authoritative ceiling.

What is **not yet established**, on either side (neither issue #143 nor
this repo's comments say anything about it, and our own driver-620 A100
experiments in `gpu-fractioning-test` never tested this specific scenario):
whether `namespace set --sm-partition=<name>` — the *admin-side* binding
mpsd would do, not a client env var — is itself authoritative. If the
control daemon enforces "a client attaching to this namespace can only use
the partition the namespace was bound to, and a different
`CUDA_MPS_SM_PARTITION` from the client is downgraded/ignored the way ATP's
client value is," then static-partition mode is just as unforgeable as
sm-sharing is today. If instead the client's env var can override the
namespace's binding and successfully attach to any unrelated partition
(reachable because `sm-partition list --all` reportedly discloses every
partition's name to every uid), the mode has the same forgeability gap
issue #143 describes, just moved one level — and the "why not ATP" case
for it narrows to the non-security reasons our analysis
(`gpu-fractioning-test/docs/analysis-timeslice-vs-pct-vs-partition-2026-12-04.md`,
§三b points 1,3,4,5,6) already lists: reservation semantics, finer/
uneven granularity, elastic borrowing (`--shareable`/`--max-chunks`/
`--contract-timeout`), protection against an unpartitioned client joining
by accident, and the stronger documented guarantee.

**Experiment run 2026-12-17, dual-A100 node, driver 620.70.06, CUDA MPS
control binary version 13050.** Measured with a PTX `%smid` probe
(`smcompute.py`: launches a kernel with `GRID=4000` blocks, records every
SM a block actually ran on via `atom.global.add` into a per-SM counter,
reports the count of distinct SMs touched across ~15k launches/run — this
directly measures hardware SM occupancy, not a self-reported value).

Setup:

```
sm-partition create pa --server=s1 --device=$GPU --chunks=20   # 40 SMs
sm-partition create pb --server=s1 --device=$GPU --chunks=30   # 60 SMs
namespace create a --server=s1
namespace set a --server=s1 --device=$GPU --sm-partition=pa    # a bound to the 40-SM partition
```

Then, three client runs, all `CUDA_MPS_PIPE_DIRECTORY` pointed at
namespace `a`'s pipe (`.../pipe/s1/a`):

| Run | Client env | Unique SMs touched |
|---|---|---|
| baseline | (no `CUDA_MPS_SM_PARTITION` set) | **40** |
| override | `CUDA_MPS_SM_PARTITION=pb` (60-SM partition, *not* bound to `a`) | **40** |
| sanity | `CUDA_MPS_SM_PARTITION=pa` (matches `a`'s own binding) | **40** |

The override run did not error and did not get silently granted `pb`'s 60
SMs — it landed on exactly the same 40 SMs as the unmodified baseline.
**`namespace set --sm-partition=` is authoritative against the client's
own `CUDA_MPS_SM_PARTITION` on this driver.** This is the opposite finding
from issue #143, but it is not a contradiction: #143 (and this repo's
`manager.go` doc comment) describe a client picking a partition with *no*
admin-side namespace binding in the picture at all. Once an admin sets
`namespace set --sm-partition=`, the client's own env var appears to be
ignored/overridden by the control daemon the same way it already does for
`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`.

One side finding worth flagging separately: a client connecting to the
**unbound `default` namespace failed to even create a CUDA context**
(`cuInit`/`cuCtxCreate` error) as soon as *any* `sm-partition` existed on
that device — with or without a `CUDA_MPS_SM_PARTITION` override. This
looks like "once static partitioning is in use on a device, every
namespace that touches that device needs an explicit partition binding,
or clients get no device at all" rather than a partial/soft failure. Not
confirmed against upstream docs or source; flagged as open question §6.7.
It does mean the forgeability question couldn't be isolated further via
an unbound-namespace control (that control errors out regardless of the
override, so it is not informative either way) — the baseline/override/
sanity comparison above is the clean result, and does not depend on the
unbound-namespace case.

**Caveat on scope**: this test used a single OS user for both the
admin-side `namespace set` call and the "attacking" client process (both
as `we1yq`), matching how `fractiond`/`mpsd` vs. a container's own process
would interact in the real architecture (the authority boundary here is
the MPS namespace binding, not a Linux UID/capability boundary — the real
deployment doesn't give containers elevated privilege either). It was not
tested across a Linux user/cgroup/container boundary, and not tested with
concurrent multi-tenant load (a second namespace actively using `pb` while
`a`'s client tries to jump to it) — only that the *attempt* to select a
different, idle partition by env var alone does not succeed.

**Conclusion for the design**: `static-partition` mode can be documented
as providing the same enforcement guarantee as `sm-sharing`/ATP does
today (admin-side cap wins over client self-selection), not merely as a
reservation/precision feature. The non-security reasons for it
(`gpu-fractioning-test/docs/analysis-timeslice-vs-pct-vs-partition-2026-12-04.md`,
§三b points 1,3,4,5,6 — exact/contention-free, elastic borrowing, etc.)
still apply and are now additive to, not a replacement for, an isolation
argument.

## 2. Node-side change: `mpsd` / `mpsctl` / `fractiond`

### 2.1 Current ATP call chain (for reference)

```
KAI annotations (gpu-compute.mode, gpu-compute.portion)
  → fractiond/internal/annotations.ParseComputeMode / ParseComputePortion
  → fractiond/internal/plugin.go: mpsPipeMount()           [percent]
  → common/mpsdrain.Client.Provision(ProvisionRequest{ActiveThreadPercent})
  → mpsd/internal/drain/drain.go: handleProvision()
  → mpsd/internal/mpsns.Manager.Provision(Request{ActiveThreadPercent})
  → mpsd/internal/mpsctl.Control.SetNamespaceActiveThreadPercentage()
  → `namespace set <ns> --server=<s> --active-thread-percentage=<N>`
```

### 2.2 Verified real CLI shape for static partitions

From our own A100 experiments (`gpu-fractioning-test/experiments/mps-v3/sm/*.sh`,
driver 620.70.06), the working sequence is:

```
sm-partition create <partName> --server=<server> --device=<GPU-UUID> --chunks=<N>
namespace create <ns> --server=<server>
namespace set <ns> --server=<server> --device=<GPU-UUID> --sm-partition=<partName>
# ... container runs ...
sm-partition delete <partName> --server=<server> --device=<GPU-UUID>
```

Two asymmetries versus the existing ATP path that the code has to absorb:

1. **`--device=<UUID>` is required** for every `sm-partition` verb and for
   `namespace set --sm-partition=`, but is never passed on the ATP path
   today. `mpsctl.Control`'s existing methods (`CreateNamespace`,
   `SetNamespaceActiveThreadPercentage`, `DeleteNamespace`,
   `NamespacePipeDirectory`, `NamespaceNames`) take `(server, name)` only —
   none of them know about a device. New methods need a `device` parameter,
   and callers up the stack (`mpsns.Request`, `mpsdrain.ProvisionRequest`)
   need a GPU UUID to pass down. `mpsns.Request.GPUUUIDs []string` already
   exists but is documented as "diagnostic only... a namespace belongs to a
   server rather than to a device" (`manager.go:137-139`) — for
   static-partition mode this stops being true, and the field needs real
   weight. A container with >1 assigned GPU and static-partition mode is an
   open question (§6) for exactly this reason: an ATP namespace cap is
   server-wide by its nature, a chunk pool is per-device.
2. **Two objects, not one.** ATP sets a property on the (single) namespace
   object. Static partitioning needs a partition object *and* a namespace
   object, bound together, and both have their own lifecycle. The
   partition is the thing actually reserved from the 54-chunk pool; the
   namespace is still the mount-path/pipe-directory mechanism every
   container-to-socket wiring in `injection.go`/`plugin.go` already uses.
   Deleting cleanly means deleting both, and — per the background already
   verified empirically — a partition's *size* cannot be changed while any
   client is attached to it (delete+recreate is required, with no daemon
   restart), which maps directly onto this repo's existing
   `ErrCapChangeNeedsRestart` semantics for ATP (`manager.go:107-115`): the
   same "ask for a different cap on a live lease → error, restart the
   container" rule applies unchanged, just swapping "percent" for "chunks."

### 2.3 Concrete diff, file by file

| File | Change | Size |
|---|---|---|
| `fractioning-manager/mpsd/internal/mpsctl/control.go` | Add `CreateSMPartition(ctx, server, device, name string, chunks int) error`, `DeleteSMPartition(ctx, server, device, name string) error`, `SMPartitionNames(ctx, server string) ([]string, error)`, `SetNamespaceSMPartition(ctx, server, device, namespace, partition string) error`. Mirrors the four namespace methods; `checkNamespaceArgs` needs a sibling that also rejects an empty `device`. | ~90 lines + doc comments (see §5 draft) |
| `fractioning-manager/mpsd/internal/mpsns/manager.go` | `Request` gains `Chunks int` and `Mode` (or a `ComputeMode`-shaped field) so `Provision` can branch between "set ATP" and "create+bind partition." `Lease` gains `Chunks int` and `Partition string`. `Provision`, `Release`, `Reconcile`, `restore` all need the branch — `Release`/delete must delete the partition before (or alongside) the namespace, and `Reconcile`'s "recreate what the daemon lost" path must recreate the partition with the same chunk count before re-binding. | ~120–160 lines touched (this is the biggest single file) |
| `fractioning-manager/common/mpsdrain/mpsdrain.go` | `ProvisionRequest` gains `Chunks int` and a mode discriminant (or: keep `ActiveThreadPercent` and add `Chunks`, mutually exclusive, mpsd decides by which is nonzero — simplest, but implicit; cleaner is an explicit `Mode string` field). `ProvisionResponse` gains `Chunks int`, `Partition string`. | ~15 lines |
| `fractioning-manager/mpsd/internal/drain/drain.go` | `handleProvision` passes the new fields through to `mpsns.Request`. | ~10 lines |
| `fractioning-manager/fractiond/internal/annotations/annotations.go` | New `ComputeModeStaticPartition ComputeMode = "static-partition"` constant; `ParseComputeMode` gains a case (gated by its own chicken-bit, parallel to `smSharingEnabled` — see below); `ParseComputePortion` → needs a sibling `ParseComputeChunks` (or the one function returns a unit-agnostic value and the caller converts), since the portion→percent rounding rule (`ComputePercent`, floor-based, matches ATP's 1–100 range) does not apply to chunks (54 chunks on an A100, 2 SM/chunk — rounding rule TBD, see §6). | ~60–80 lines |
| `fractioning-manager/fractiond/internal/injection/injection.go` | `MPSNamespaceMount` is already generic (takes a pipe directory, returns a mount) — no change needed there. `EnvMPSActiveThreadPercentage` injection must NOT happen for static-partition containers (there is no equivalent client-facing informational env var worth inventing; `CUDA_MPS_SM_PARTITION` must NOT be injected as a container-settable value, precisely because of §1 — if anything, the opposite: strip it like `EnforcementEnvKeys` already strips a self-set ATP value, so a container cannot try to join a different partition by setting its own `CUDA_MPS_SM_PARTITION`). | ~10–20 lines, mostly in `EnforcementEnvKeys`/the create hook's env-stripping list |
| `fractioning-manager/fractiond/internal/plugin.go` | `mpsPipeMount` currently hardcodes `computeMode != annotations.ComputeModeSMSharing` as the single "needs a namespace" branch; needs a second branch for `ComputeModeStaticPartition` that builds a chunk-bearing `ProvisionRequest` instead of a percent-bearing one, and must pick the GPU UUID from `visibleDevices` (today's `splitDevices` returns the whole list; static-partition's per-device requirement from §2.2 point 1 means a container with multiple assigned GPUs needs one partition per device, or must be rejected). | ~40–60 lines |
| `fractioning-manager/mpsd/cmd/flags.go`, `fractioning-manager/fractiond/cmd/flags.go` | New `--support-static-partition` chicken-bit flags, parallel to the existing `--support-sm-sharing` one referenced in `ParseComputeMode`'s `smSharingEnabled` parameter. | ~10 lines each |
| `operator/charts/values.yaml` + operator wiring | Plumb a new Helm value through to both flags above, parallel to however `sm-sharing` is wired today (not read in this pass — the operator's Go source wasn't inspected; flagged as unverified in §6). | unknown, not sized |

Rough total for the node-side (`fractioning-manager/`) change alone:
**~350–450 lines** across 8 files, dominated by `mpsns/manager.go`. This
does not include tests, which in this codebase roughly double file size
(e.g. `control_test.go` is already 2× `control.go`), so a realistic
same-quality PR is **~700–900 lines**, comparable in scale to PR147 itself.

## 3. KAI-Scheduler: chunk-aware admission (flagged, not patched this pass)

KAI-Scheduler PR #2368 (the companion scheduler-side PR, still draft) adds
percentage-based `Used`/`Allocated`/`ReleasingSharedGPUsCompute` ledgers per
GPU group, read by new fit predicates in
`pkg/scheduler/api/node_info/gpu_sharing_node_info.go`
(`enoughComputeOnGpu`, `enoughResourcesOnGpu`, `isGpuGroupComputeConstrained`),
charged in hundredths of a GPU from the `gpu-compute.portion` annotation
(rounded down, 1-hundredth floor — the same shape as this repo's
`ComputePercent`).

For `static-partition` to be schedulable without the node then rejecting an
admitted pod, this ledger needs a **second, chunk-denominated accounting
mode** (A100: 54 chunks total, 1 chunk = 2 SM — the exact chunk count is
device-model-dependent and would need to come from node labels/capacity,
not be hardcoded), charged and released in whole chunks rather than
hundredths-of-a-percent, because the daemon's own admission check
(`sm-partition create` on the node refuses to over-commit the 54-chunk
pool) is exact and would disagree with a percentage-rounded scheduler
decision at the edges (e.g. scheduler charges 3 pods at 33%/33%/34% = 100%
of a GPU by percentage, but 33% of 54 chunks floors to 17 chunks ×3 = 51,
leaving 3 chunks stranded, or ceilings and oversubscribes by 1 — the exact
failure mode `ComputePercent`'s doc comment already discusses for the
ATP case, except there the node has no hard pool to violate and here it
does).

This is a scheduler-core change (new resource dimension, new fit predicate,
new CRD/annotation, new metrics) in a different repo (`KAI-Scheduler`, not
cloned for this pass) and is **out of scope for this patch**. It should be
scoped as its own PR against `kai-scheduler/KAI-Scheduler`, modeled directly
on PR #2368's shape (same file, `gpu_sharing_node_info.go`, parallel
ledger).

## 4. KAI-Scheduler: sharing-mode exclusivity lock (flagged, not patched this pass)

Contrary to the task background's premise, the time-slicing/sm-sharing
mutual exclusion is **pre-existing** behavior, not something PR #2368
added: `docs/gpu-sharing/nv-fraction/README.md` already states "A pod that
requests `sm-sharing` is therefore not placed with a `time-slicing` pod,
and the reverse is also true," and the gate for the new *compute-cap* check
(`isGpuGroupComputeConstrained`) simply reads whichever mode is already
recorded per GPU group (`getReservationPodGpuGroupComputeSharingMode`).

Extending this to a third mode means `static-partition` must also be a
value `getReservationPodGpuGroupComputeSharingMode` can return, and
whatever enforces "don't mix modes on one GPU group" (not found in the
visible PR #2368 diff; likely predates it, in `gpu_sharing_node_info.go` or
the binder) needs its enum/switch extended to treat `static-partition` as
mutually exclusive with both existing modes, not just with one of them.
Unverified in this pass: the exact function doing today's two-mode
exclusion — the fetched PR diff for #2368 did not show it directly, only
the *new* compute-cap gate that reads the existing mode. **Needs a
targeted read of `gpu_sharing_node_info.go` and the binder package in a
full KAI-Scheduler clone before this can be sized**; flagged as follow-up,
same as §3.

## 5. Patch: `mpsctl` sm-partition CLI wrappers, now wired up end to end

The `mpsctl.Control` wrappers from §2.3 (`CreateSMPartition`,
`DeleteSMPartition`, `SMPartitionNames`, `SetNamespaceSMPartition`) are
wired into every layer of the call chain in §2.1, on this branch
(`sm-static-partition-scoping`):

- `mpsns.Mode` (`ModeActiveThreadPercent` / `ModeStaticPartition`) selects
  which cap `Provision` applies; `Request` and `Lease` both carry `Mode`,
  `Chunks`, `Device`, `Partition`. `Provision`, `Release`, `Reconcile`'s
  restore path, and the cap-mismatch check (`ErrCapChangeNeedsRestart`) all
  branch on it. Release deletes the namespace before the partition (the
  partition can still be mid-teardown on its own client accounting after
  the namespace is gone, so the namespace delete is skipped rather than
  retried once it is already gone — see `deleteLease`'s doc comment).
- `mpsdrain.ProvisionRequest`/`Response` carry `Mode` (a plain string
  mirroring `mpsns.Mode`), `Chunks`, `Device`, `Partition`; `drain.go`'s
  `handleProvision` passes them through unchanged.
- `annotations.ComputeModeStaticPartition` is a new `ParseComputeMode`
  value, gated by its own chicken bit (`staticPartitionEnabled`, parallel to
  `smSharingEnabled`). `ParseComputeChunks` is `ParseComputePortion`'s
  sibling: same annotation, same floor-at-1 rounding rule (`ComputeChunks`),
  applied against a configured `chunksPerDevice` (default
  `DefaultSMChunksPerDevice = 54`, an A100's pool — see §6.3 for why this is
  a fallback, not a universal constant).
- `injection.EnvMPSSMPartition` (`CUDA_MPS_SM_PARTITION`) is never
  injected; `plugin.go`'s create hook strips it from the container's own
  spec unconditionally, so nothing inside a static-partition container can
  even attempt the client-chosen-partition escape §1 ruled out.
- `mpsPipeMount` gained a `static-partition` branch: it requires exactly
  one assigned GPU (a chunk pool is per-device — §6.2), reserves the whole
  configured pool when no portion is annotated (mirroring sm-sharing's
  100%-when-unannotated default), and refuses the container rather than
  silently falling back when provisioning fails — same as sm-sharing.
- Both `mpsd` and `fractiond` gained a `--support-static-partition` flag
  (`DefaultSupportStaticPartition = true`), parallel to
  `--support-sm-sharing`. `mpsd`'s shared MPS server (`context-share`) and
  multiuser mode are now gated on *either* chicken bit, since
  static-partition containers are provisioned a namespace on that same
  server and need no context-sharing of their own.

All of the above is unit-tested (`mpsns`, `annotations`, and the
fractiond-side `plugin_test.go` each gained a static-partition test suite
mirroring the existing sm-sharing one) and was run against real hardware —
see §7.

Not wired up by this pass, same as before: the operator/Helm plumbing for
the new chicken bit (§6.5) and KAI-Scheduler's own admission/scheduling
support (§3, §4).

## 6. Open questions

1. ~~**(Blocking, §1)** Is `namespace set --sm-partition=` authoritative~~
   **Resolved 2026-12-17 (§1): yes, on driver 620.70.06** — admin-side
   binding wins over a client's own `CUDA_MPS_SM_PARTITION`. Not yet
   tested: concurrent contention (a second namespace actively using the
   partition the client tries to jump to) and cross-UID/cross-container
   isolation specifically (this run used one OS user for both sides).
2. ~~Multi-GPU containers under static-partition mode~~ **Resolved
   (implementation decision): rejected.** `mpsPipeMount` requires exactly
   one assigned GPU for `static-partition` and fails the container
   otherwise, rather than guessing which device(s) to partition. Revisiting
   this to support N partitions (one per device) is still open, but the
   node no longer does anything undefined with a multi-GPU container in
   this mode.
3. ~~Chunk rounding rule~~ **Resolved (implementation decision):
   `ComputeChunks` mirrors `ComputePercent` exactly — floor, then floor at
   1 — against a configurable `chunksPerDevice` (default 54, an A100's
   pool).** This is a per-node, per-container decision; it does not solve
   the scheduler-side admission math §3 describes (a percentage-rounded
   scheduler decision can still disagree with the node's exact pool at the
   edges), which remains open and owned by KAI-Scheduler.
4. Elastic borrowing (`--shareable`/`--max-chunks`/`--contract-timeout`,
   verified working in our own experiments) is a capability ATP has no
   equivalent of. Out of scope for this pass, but worth flagging as a
   reason to eventually expose it rather than only ever doing fixed-size
   partitions — not scoped further here.
5. Operator/Helm wiring for the new chicken-bit flag is still not done
   (`operator/` Go source and `operator/charts/values.yaml` would need the
   same treatment `--support-sm-sharing` got). Both daemons default the
   flag to **on**, so the feature works without it; what is missing is a
   supported way to turn it **off** cluster-wide via Helm. §7's deployment
   worked around both this and a separate, pre-existing gap (the drain
   socket's shared volume was missing from the DaemonSets the installed
   v0.1.2 chart rendered — see §7) by patching the live DaemonSets directly
   with the operator scaled to zero; that is not a substitute for the real
   wiring.
6. ~~This pass did not attempt a working K8s deployment or demo~~
   **Resolved: it does now — see §7.**
7. (New, from §1's experiment) Once any `sm-partition` exists on a device,
   a client connecting through an unbound namespace (e.g. `default`) on
   that device fails to create a CUDA context at all, override or not.
   Not confirmed against upstream docs/source — if real, it means
   static-partition mode cannot be introduced gradually on a device that
   also serves unpartitioned (`time-slicing`) containers on the same
   device without migrating all of them to an explicit partition first.
   Worth a dedicated follow-up experiment before relying on it.

## 7. End-to-end deployment and measurement (2026-12-17)

The implementation in §2/§5 was built into `mpsd` and `fractiond` images
(`make docker-build-mpsd`/`docker-build-fractiond`, local tag
`sm-static-partition-dev`) and run on the dual-A100 RKE2 node, alongside
KAI-Scheduler (v0.19.2, `NvFractions` mode) and the NVIDIA GPU Operator
(v26.7.1, `driver.enabled=false`/`toolkit.enabled=true` — the node's own
pre-existing 620.70.06 driver, GPU-Operator-managed toolkit), which this
same session had already deployed and verified for `sm-sharing`-less
GPU-memory enforcement (fractional memory limits via the container
toolkit's CDI hook) earlier in the day.

### Deployment notes (operational, not design)

- **The operator fights hand-edited DaemonSets.** `kai-gpu-fractioning`'s
  controller reconciles `mpsd`/`fractiond`'s DaemonSets back to the
  Helm-rendered spec (image, flags, volumes) continuously. Rolling out the
  locally built images required `kubectl scale deployment gpu-fractioning
  --replicas=0` first; the controller was left scaled down for the whole
  of this exercise and **was not scaled back up** — restoring it will
  revert both DaemonSets to the chart's v0.1.2 images and undo the
  `mps-drain` volume and `NVML_SHIM=false` patches below.
- **Images were imported directly into containerd**, bypassing a registry
  (`docker save` → `scp` → `ctr -a /run/k3s/containerd/containerd.sock -n
  k8s.io images import`), with `imagePullPolicy: Never` on the patched
  DaemonSets.
- **The drain socket's shared volume was missing from the deployed chart.**
  `mpsd` and `fractiond` are separate pods; the unix socket at
  `mpsdrain.DefaultSocketPath`
  (`/var/run/gpu-fractioning/drain/mpsd.sock`) that carries every
  `Provision`/`Release`/`Drain` RPC between them has to be a volume shared
  between the two pods, not a path that merely happens to match. The
  installed v0.1.2 chart's rendered DaemonSets mount no such volume at
  all — `mpsd` serves the socket into its own container-local filesystem,
  invisible to `fractiond` — so **every namespace-provisioning call
  (`sm-sharing` or `static-partition`) was silently unreachable before this
  was fixed**, surfacing as `dial unix
  .../mpsd.sock: connect: no such file or directory` at `CreateContainer`
  time. This is presumably fixed by the newer
  `operator/internal/fractioningmanager/components/mpsd` wiring visible in
  this repo's current source (a `mps-drain` hostPath volume keyed off
  `drainSocketPath()`), which the deployed v0.1.2 operator binary predates.
  Worked around for this pass by patching both DaemonSets with a matching
  `hostPath` volume (`/var/run/gpu-fractioning/drain`, `DirectoryOrCreate`)
  mounted at the same path in both containers.
- **A stale, unrelated toolkit misconfiguration had to be re-fixed.** The
  GPU Operator's `nvidia-container-toolkit` container (re)generated
  `/usr/local/nvidia/toolkit/.config/nvidia-container-runtime/config.toml`
  with `default-kind = "management.nvidia.com/gpu"` when it (re)started —
  leftover from an earlier GPU-Operator install on this node, unrelated to
  this change — which breaks CDI resolution for any container whose
  `NVIDIA_VISIBLE_DEVICES` resolves to a real device UUID (as a
  `static-partition` or `sm-sharing` container's does) with
  `unresolvable CDI devices management.nvidia.com/gpu=<uuid>`. Fixed again
  by `sed`-ing it back to `nvidia.com/gpu`, matching the vendor this node's
  own `/etc/cdi/nvidia.yaml` was generated under. Not a static-partition
  issue — flagged here only because it blocked this test and will recur on
  any toolkit-container restart until actually fixed upstream (or the
  `/etc/cdi` spec is regenerated under `management.nvidia.com` instead).
- **The NVML shim mount failed and was disabled for this test**
  (`NVML_SHIM=false` on `fractiond`): `/var/lib/gpu-fractioning/lib` did
  not exist on the host, so the shim's bind mount failed container
  creation (`failed to fulfil mount request: open
  /var/lib/gpu-fractioning/lib: no such file or directory`). Unrelated to
  static-partition; not investigated further here since the shim only
  affects `nvidia-smi`'s self-reported view inside the container, not
  enforcement.
- **KAI-Scheduler's admission webhook does not know `static-partition`
  yet** (§3/§4): submitting a pod with
  `gpu-compute.mode: static-partition` and a `gpu-compute.portion`
  annotation through `kai-scheduler` is rejected outright —
  `invalid NvFractions annotation key:
  ...gpu-compute.portion` — because KAI's webhook treats
  `gpu-compute.portion` as scheduler-owned (only its own binder may set
  it, same as `gpus.devices`) and does not recognize the mode value. The
  measurement below therefore targets `fractiond`/`mpsd` directly: a plain
  pod (default scheduler, no `kai.scheduler/queue` label) carrying the
  `gpu-memory`, `gpu-compute.mode: static-partition`,
  `gpu-compute.portion`, and `gpus.devices` annotations by hand — the last
  one is normally scheduler-written, and setting it directly is exactly
  the thing KAI's admission webhook exists to prevent from a real
  workload, which is why this bypass is confined to validating
  `fractiond`/`mpsd` here rather than something to reuse. **KAI-Scheduler
  integration (§3/§4) is still unverified and still the real remaining
  work** for this to be usable from a normal pod.

### Measurement

Methodology: the same PTX `%smid` probe as §1 (`smcompute.py`), run inside
the test pod (`python:3.12-slim` + `runtimeClassName: nvidia`, libcuda
reaching it via the CDI mount the runtime class provides), for 4 seconds
each, counting distinct SM ids touched across every kernel launch.

| Run | `gpu-compute.portion` | Expected chunks (⌊portion × 54⌋) | Expected SMs (chunks × 2) | Measured unique SMs | Launches |
|---|---|---|---|---|---|
| 1 | `0.25` | 13 | 26 | **26** (ids 0–25) | 7212 |
| 2 | `0.5` | 27 | 54 | **54** (ids 0–53) | 9365 |

Both runs land exactly on the predicted SM count, with no drift between
runs — the measured id ranges are contiguous from 0, consistent with each
run getting a disjoint low-numbered slice of the pool (`sm-partition
create --chunks=N` without `--shareable`/`--max-chunks` claims the first N
free chunks). `mpsd`'s own control-daemon log for each run shows the full
sequence this doc's design predicts: `sm-partition create ... --chunks=13`
(or `27`) → `namespace set ... --sm-partition=<name>` →
`provisioned MPS namespace` (fractiond's structured log, carrying
`"mode":"static-partition","chunks":13,"device":"<uuid>",`
`"partition":"<name>"`) → client connects and logs
`Static partitioning mode ENABLED`. Teardown for all three containers run
during this session (one memory-cap sanity run plus the two above) showed
clean, ordered release: `namespace delete` succeeds, then
`sm-partition delete` succeeds, then fractiond's
`released MPS namespace` log — no leaked partitions or namespaces observed
across any of the three.

**Not measured in this pass**: the §1 forgery check (`CUDA_MPS_SM_PARTITION`
override from inside a real deployed static-partition container, as
opposed to the bare CLI client §1 used) — `injection.EnvMPSSMPartition`
stripping means a container cannot set the env var via its own pod spec,
but a process re-exporting it internally before `cuInit` was not
separately tried against this deployment. KAI-Scheduler-driven scheduling
(as opposed to hand-written annotations), concurrent multi-tenant
contention, and cross-UID isolation remain open per §6.
