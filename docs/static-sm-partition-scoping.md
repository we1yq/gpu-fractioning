# Scoping: `static-partition` as a third `gpu-compute.mode`

Status: scoping only, no working deployment. Repo pinned at PR147 commit
`af0544e4dbd1d8e03ca14fc1e06d6265fabed99b`. Written against driver 615
semantics documented in this codebase; **the §1 blocking question has now
been tested on driver 620.70.06 (2026-12-17, our own dual-A100 node) — see
§1 for the result.**

## 0. TL;DR

- Today this repo has two `gpu-compute.mode` values: `time-slicing` (no cap)
  and `sm-sharing` (per-container MPS namespace, capped by
  `namespace set --active-thread-percentage=<N>`, enforced as
  `effective = min(client env, namespace ceiling)`).
- Adding `static-partition` means: same per-container-namespace lifecycle,
  but the cap is `sm-partition create --chunks=N` + `namespace set
  --sm-partition=<name>` instead of `--active-thread-percentage=<N>`.
- The node-side (`mpsd`/`mpsctl`) change is small and mechanical — see §2.
  A first-draft patch for it is attached (§5).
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

## 5. First-draft patch: `mpsctl` sm-partition CLI wrappers

The lowest-risk, most self-contained piece of §2.3 — new functions, no
behavior change to anything existing — is drafted as a commit on this
branch (`sm-static-partition-scoping`). It adds `CreateSMPartition`,
`DeleteSMPartition`, `SMPartitionNames`, and `SetNamespaceSMPartition` to
`mpsctl.Control`, matching the verified CLI shapes from §2.2, with tests
mirroring `TestNamespaceCommandArgs`/`TestNamespaceCommandsRejectInvalidNames`.
It is **not wired up** anywhere yet (no caller in `mpsns`, `drain`, or
`fractiond`) — per §1, wiring it up is exactly the part that should wait
on the driver-620 forgeability check.

## 6. Open questions

1. ~~**(Blocking, §1)** Is `namespace set --sm-partition=` authoritative~~
   **Resolved 2026-12-17 (§1): yes, on driver 620.70.06** — admin-side
   binding wins over a client's own `CUDA_MPS_SM_PARTITION`. Not yet
   tested: concurrent contention (a second namespace actively using the
   partition the client tries to jump to) and cross-UID/cross-container
   isolation specifically (this run used one OS user for both sides).
2. Multi-GPU containers under static-partition mode: a chunk pool is
   per-device, so "one container, N GPUs, one compute-portion annotation"
   (today's shape for sm-sharing, which is server-wide) needs either one
   partition per device with the same chunk count, or an explicit decision
   to reject multi-GPU containers in this mode. Not resolved here.
3. Chunk rounding rule: `ComputePercent`'s floor-to-at-least-1 rule doesn't
   directly transfer to "floor-to-at-least-1 chunk out of 54," and the
   failure mode (stranded chunks vs. oversubscription) differs because the
   node enforces an exact pool. Needs its own design, likely owned by
   whichever repo ends up owning the portion→chunk conversion (fractiond,
   mirroring where portion→percent lives today).
4. Elastic borrowing (`--shareable`/`--max-chunks`/`--contract-timeout`,
   verified working in our own experiments) is a capability ATP has no
   equivalent of. Out of scope for this pass, but worth flagging as a
   reason to eventually expose it rather than only ever doing fixed-size
   partitions — not scoped further here.
5. Operator/Helm wiring for a new chicken-bit flag was not inspected
   (`operator/` Go source and `operator/charts/values.yaml` structure for
   the existing `--support-sm-sharing` toggle weren't read in this pass).
6. This pass did not attempt a working K8s deployment or demo, per the
   task's own instruction — everything above is read-and-reason-about-the-
   source, not measured against a running cluster.
7. (New, from §1's experiment) Once any `sm-partition` exists on a device,
   a client connecting through an unbound namespace (e.g. `default`) on
   that device fails to create a CUDA context at all, override or not.
   Not confirmed against upstream docs/source — if real, it means
   static-partition mode cannot be introduced gradually on a device that
   also serves unpartitioned (`time-slicing`) containers on the same
   device without migrating all of them to an explicit partition first.
   Worth a dedicated follow-up experiment before relying on it.
