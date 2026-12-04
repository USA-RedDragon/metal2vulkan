# Design: Metal visible functions as Vulkan ray-tracing stages

Status: proposal, nothing built. Fork only (the upstream rules ray tracing out of scope, see
`docs/REFUSALS.md`, `RayTracing` and `IntersectionFunctionTable`).

## What the corpus has

Control's 18 ray-tracing libraries hold only `[[visible]]` functions (`!air.visible`), from a
DXR-to-Metal converter: `*RayGeneration` (18), `*ClosestHit` (36), `*Miss` (36),
`*AlphaTestAnyHit` (36). The CLI refuses all of them ("is a Visible function; the tool compiles
kernels and render pipelines"). Metal has no stage kind for them: the role is the caller's.

The any-hit shape, from `reflectionAlphaTestAnyHit`: 21 parameters, `{i1, i1}` result.
Parameters: five address-space-2 argument-buffer pointers (global/local binding tables, resource and
sampler heaps, dispatch-rays argument), object and world ray origin/direction, `t_min`,
`t_current`, geometry/primitive/instance/user-instance ids, both transforms, ray flags, hit kind,
hit attributes (`<2 x float>`, barycentrics) and the fat payload (`ptr addrspace(5)`). The result
is plausibly `(accept, continue_search)`; the corpus body is `ret {true, true}`. I have not
confirmed the order against Metal; it is the first thing to measure or find in the converter's
documentation before building.

## Findings from the Mac and the corpus (2026-12-04): the premise of A is wrong for Control

Read from `rt_reflection.0001` (raygen, closest-hit, miss and any-hit of one pipeline) and from the
Metal 3.1 headers on the Mac (macOS 26.4.1, Metal toolchain 32023.883):

1. **Raygen traces with the native intersector.** `reflectionRayGeneration` calls
   `air.intersect.instancing.triangle_data.world_space_data` with an acceleration structure and an
   `intersection_function_table`, then reaches closest-hit and miss through
   `air.get_function_pointer_visible_function_table(VFT, handle)` and an indirect call (the
   `IRDispatchRaysArgument` struct holds the VFT and the IFT). So raygen, closest-hit and miss are
   plain visible functions linked into the caller, and traversal is the ray-query lowering that
   already exists. They need no Vulkan ray-tracing stage and no SBT. Only the any-hit function is
   called from inside traversal.
2. **Native Metal cannot define the any-hit result.** A native triangle intersection function
   returns one `bool` (the header has no `{accept, continue}` pair for triangles), so `{i1, i1}`
   is the converter's own ABI, called by a shim intersection function that is not in the corpus
   (it ships with the converter's runtime). Compiling sources with the Metal toolchain therefore
   cannot settle the order, and a raw-AIR override of a native function cannot take a `{i1, i1}`
   return. The order has to come from the converter's runtime or from running a game pipeline.
   Rerun the check with `python3 docs/ray-tracing/check-any-hits.py DIR` over a directory of the
   metallibs (Control's are the `rt_*` ones): it prints each distinct set of `ret` instructions of
   the `*AnyHit` functions and how many functions have it; all 36 print
   `ret { i1, i1 } { i1 true, i1 true }`.
3. **The payload layout is not needed for linking.** The fat payload is `ptr addrspace(5)`: thread
   memory the caller and callee both address, so a linked call passes the pointer and each side's
   own loads and stores fix the layout. A layout only matters across a Vulkan stage boundary,
   which route C below avoids.

**Route C (recommended, replaces A for the corpus).** Compile the raygen as a kernel-role entry
(`RayStage::Raygen` only picks the entry, no `RayGenerationKHR`), link closest-hit and miss as
visible functions through the existing function-table mechanism, keep `air.intersect` on ray
query, and lower the any-hit as the candidate handler in the traversal loop (route B): call it for
each non-opaque triangle candidate, `OpRayQueryConfirmIntersectionKHR` where it accepts, end
traversal (`OpRayQueryTerminateKHR`) where it says stop. Runtime: a per-geometry intersection
table offset (the doc above), the dispatch kernel the converter provides replaced by the
consumer's own raygen dispatch, and no SBT. A (a real pipeline) stays open for programs that
Metal itself cannot run as one kernel; none is in the corpus.

The any-hit order remains unknown. Candidates: `(accept, continue)` (the corpus bodies return
`{true, true}`, the only combination that changes nothing, which fits either order) or
`(continue, accept)`. The `{true, true}` bodies mean 36 of 36 any-hit functions in Control are
insensitive to the order, so route C can translate them correctly under either reading; the order
matters for other titles and needs the converter's runtime to settle.

## Probe: the raygen as a kernel today (raw-AIR edit, 2026-12-04)

`reflectionRayGeneration` of `rt_reflection.0001`, with its `!air.visible` entry rewritten to an
`!air.kernel` entry (five `air.buffer` arguments in address space 2 at slots 0 to 4, a
`thread_position_in_grid` for the last) and the module-level `!air.function_groups` named
metadata dropped, translates as far as block 7, instruction 764, and stops at
`unsupported: RayTracing (NotImplemented)`. With the named metadata kept, the decoder stops
earlier (`Abi(UnknownKey) at metadata of entry air.function_groups`): the call-site
`!air.function_groups` of the indirect calls is already dropped (`pipeline/descriptor.rs`), the
module-level list is not decoded. The remaining 1,100 lines (textures, arithmetic) are not the
obstacle. What the raygen needs, in the order it meets it:

1. **Entry role.** A visible function compiles as a kernel entry on request (`RayStage::Raygen`),
   its parameters bound as the converter's dispatch ABI: four argument-buffer pointers, the
   `IRDispatchRaysArgument` pointer (parameter 4, marked `air.arg_unused` though the body reads it:
   the table handles below come from it), and the ray index as the thread position.
2. **Handles in memory.** The acceleration structure, the intersection function table and the
   visible function table are each loaded from the dispatch argument as an 8-byte value
   (`load ptr addrspace(1), ptr addrspace(2)`), not taken as entry arguments, which today's
   lowering requires. Proposed handle model, one rule for all three: the 64-bit value is the
   device address of the object. A structure is `OpConvertUToAccelerationStructureKHR` of the
   address (`VK_KHR_acceleration_structure`'s device address, `bufferDeviceAddress` already
   required); a table is the address of its words, read through `PhysicalStorageBuffer64` with the
   layout of `pipeline::table`. The consumer writes the handle it got from `device address`
   queries, so no new table of handles exists. Needs a runtime statement in `RESOURCE-ID.md`.
3. **Function pointers.** `air.get_function_pointer_visible_function_table(VFT, i)` and the
   indirect call it feeds, whose candidates are the functions the call site's
   `!air.function_groups` names (`closestHit`, `miss`), linked into the entry: a switch over the
   table's entry word, as linked visible functions already compile. The call site's group list
   (now dropped by the decoder) must be kept to bound the switch.
4. **Any-hit as the candidate handler** inside the traversal loop, under the rule below.
5. **Payload.** The payload is the raygen's own alloca (`ptr nonnull %9`) passed to the callee as
   `ptr addrspace(5)`: the linked callee reads and writes it in place, so no layout is chosen.

## Where each piece lands in the code (read, not yet changed)

- **Entry role.** An entry is found by name in `AirAbi::entries` (`air::canon::select`); a visible
  function is in `AirAbi::visible_functions` and `FunctionSource::Visible` refuses at
  `pipeline::compile::with_request`. The change: decode a visible function that is asked for as an
  entry into an `EntryPoint` of stage `Kernel` (parameters in address space 2 as `ParamRole::Buffer`
  at their own index, the `<3 x i32>` as `Builtin::ThreadPositionInGrid`), found by `select` as an
  entry is; the request is an explicit descriptor flag and a CLI flag. Decode is cached by AIR hash
  and shared (`Arc<Decoded>`) by about ten sites in `pipeline/compile.rs`, so the synthesis belongs
  at decode, appended after the module's own entries so no existing entry index moves.
- **Handles in memory and function pointers.** `air::canon` devirtualizes an indirect call only
  through a table that is an entry parameter; "a function pointer loaded from memory ... a table that
  is no entry parameter" is refused there (`post_check`). The memory-loaded VFT must be devirtualized
  to the same switch over the linked candidates, with the call site's group list
  (`!air.function_groups`, dropped by the decoder today, `pipeline/descriptor.rs`) bounding it.
- **Traversal.** `lower::raytracing` takes an acceleration structure and an intersection function
  table only as entry arguments (`select_param`, `slot_of`): both become a handle loaded from
  memory (the device-address model of `RESOURCE-ID.md`), `OpConvertUToAccelerationStructureKHR` for
  the structure and `PhysicalStorageBuffer64` words for the table.
- **Any-hit.** `Entry::intersection_candidates` refuses a table whose stage may link an
  intersection function; the any-hit becomes a candidate whose result is read under the rule above.

Each is a change in `metal2vulkan-air`'s canon or in `lower::raytracing`, with golden-table and
`REFUSALS.md` effects, so the build goes one piece per commit, each with the Control raygen's
refusal as its measure: today it stops at the acceleration-structure argument (block 7,
instruction 764); after the handle piece it must stop at the next one.

## The any-hit result rule

The `{i1, i1}` order is unknown, so the lowering accepts only results it proves order-independent
and refuses the rest, naming the unknown ABI:

| Result of the any-hit function | Reading under (accept, continue) | Reading under (continue, accept) | Lowered |
|---|---|---|---|
| constant `{true, true}` | accept, keep searching | the same | confirm the candidate, keep traversing |
| constant `{false, false}` | reject, end the ray | the same | no confirm, `OpRayQueryTerminateKHR` |
| anything else (`{true, false}`, `{false, true}`, a computed value) | differ | differ | refused: `Unsupported`, "any-hit result `{i1, i1}`: the converter's order of accept and continue is not known" |

A refusal test compiles an any-hit returning `{true, false}` and one returning a computed pair and
asserts the typed refusal and its message.

## Two ways to lower

**A. Ray-tracing pipeline (what is asked).** Each visible function becomes one stage of a
`VK_KHR_ray_tracing_pipeline`:

| Visible function | SPIR-V model |
|---|---|
| `*RayGeneration` | `RayGenerationKHR` |
| `*ClosestHit` | `ClosestHitKHR` |
| `*Miss` | `MissKHR` |
| `*AnyHit` | `AnyHitKHR` |
| intersection function (custom primitives) | `IntersectionKHR` (not in the corpus; keep refused) |

Role is not in the AIR. The API takes it explicitly (new `RayStage` on the function descriptor, CLI
`--ray-stage raygen|closest|miss|anyhit`); a heuristic from the parameter names
(`mtl_dispatch_rays_argument`, `mtl_fat_payload`, `mtl_user_attributes`) may default it but never
overrides.

Parameter mapping for any-hit:
- ids -> `PrimitiveId`, `InstanceCustomIndexKHR` (user id), `InstanceId`, `RayGeometryIndexKHR`.
- ray -> `WorldRayOriginKHR`, `WorldRayDirectionKHR`, `ObjectRayOriginKHR`,
  `ObjectRayDirectionKHR`, `RayTminKHR`, `HitTKHR` (`t_current`), `IncomingRayFlagsKHR`,
  `ObjectToWorldKHR`, `WorldToObjectKHR`.
- hit kind -> `HitKindKHR`; attributes -> `HitAttributeKHR` variable (barycentrics are two floats,
  matching `<2 x float>`).
- payload -> `IncomingRayPayloadKHR` in the hit stages, `RayPayloadKHR` in raygen/miss callers; its
  layout is the struct behind `ptr addrspace(5)`, sized at link time (all stages of one pipeline
  must agree).
- result -> any-hit's `{accept, continue}`: not accepted = `OpIgnoreIntersectionKHR`; accepted and
  continue = fall through (commit, keep traversing); accepted and stop = `OpTerminateRayKHR`.
  (Vulkan commits on return; `TerminateRayKHR` also commits.)

Traversal calls from raygen/closest-hit: `air.intersect` today lowers to ray query. In a pipeline
the converter's trace call becomes `OpTraceRayKHR` with SBT offset, stride and miss index taken from
the call's arguments; this is new code in `lower/raytracing` beside the ray-query path.

**B. Inline any-hit in the existing ray-query loop (alternative).** Today's lowering already runs
the traversal loop and commits triangle candidates per intersection-function-table entry, and
refuses only when the table may link a function (`Entry::intersection_candidates`). Linking the
any-hit function as a case of the entry switch (the way linked visible functions already link)
needs no ray-tracing pipeline, no SBT and no runtime change beyond a per-geometry table index. It
cannot express raygen/closest-hit/miss as stages, which in Control are separate visible functions
called by the converter's runtime dispatch, so B alone does not take the 18 libraries; it covers
Metal programs that call `intersector` themselves. Recommendation: build A for the corpus and keep
B in view for native Metal intersection functions. This is the decision I need from you.

## Tables to SBT

Metal side (existing layouts, `pipeline::table`, `bind::table`): visible function table = buffer,
word 0 present, word 1 size, word `2+i` entry `i` (a `FunctionHandle` word, 0 null, 1 the opaque
triangle marker). Intersection function table = the same layout; entry chosen by the instance's
`intersectionFunctionTableOffset` plus the geometry's own offset.

Vulkan side: a shader binding table with raygen, miss and hit-group regions.

| Metal | Vulkan |
|---|---|
| visible function table entry `i` | table entry `i` -> SBT record; stages are called by `OpTraceRayKHR` or `OpExecuteCallableKHR` (CallableKHR stage) for a plain visible-function call |
| instance `intersectionFunctionTableOffset` | TLAS instance `instanceShaderBindingTableRecordOffset` (24 bits; Metal's is 32: values past 2^24 refuse) |
| geometry's table offset | no per-geometry field: hit-group index is `offset + geometryIndex * stride`; the runtime builds hit groups so `stride`-spaced records reproduce Metal's index, or keeps a per-BLAS offset array the shader reads (needs the geometry index, available as `RayGeometryIndexKHR`) |
| table entry 0/1 markers | null -> empty SBT record (`shaderGroupHandle` zeroed, call is a no-op); opaque triangle -> a hit group with no any-hit stage and the opaque instance flag |
| function signature in table | all stages of one pipeline share one payload/attribute layout; per-entry signatures that differ refuse |

Plain visible-function calls through a table (`air.call` of a loaded handle) stay on the existing
mechanism (linked into the caller, switch over handles) unless the callee is one of the stages
above; if both appear the pipeline route needs `CallableKHR` and `executeCallable` slots.

## Runtime side

1. Device: require `rayTracingPipeline`, `rayTraversalPrimitiveCulling` for skip flags,
   `rayTracingPipelineShaderGroupHandleCaptureReplay` not needed. Profiles lacking it refuse typed
   (`Capability::Feature`), as ray query does now.
2. Pipeline objects: a Metal-shaped `RayTracingPipeline` (or one `ComputePipelineDescriptor` with a
   `linked_functions` list marked with roles) that compiles each stage to SPIR-V and creates the
   `VkPipeline` with groups: general (raygen, miss), triangles hit (closest + any-hit).
3. SBT: the runtime owns SBT buffers. A visible/intersection function table object holds a
   host-side array of `FunctionHandle` and builds SBT records lazily at dispatch from
   `vkGetRayTracingShaderGroupHandlesKHR`; `setFunction:atIndex:` updates the record. Record data
   (the argument-buffer pointers a stage reads) follows the handle in the record; the converter's
   `top_level_local_ab` is exactly this per-record data.
4. Dispatch: `dispatchRays` -> `vkCmdTraceRaysKHR` with raygen, miss, hit, callable regions and the
   grid size; `mtl_dispatch_rays_argument` is the converter's own struct, filled by the consumer.
5. Acceleration structures: the binder already wraps primitive structures in identity instances;
   it must also write each instance's SBT record offset from Metal's table offset and set
   per-geometry flags (opaque, no-duplicate-any-hit).
6. Conformance: one device test per stage kind comparing hit counts and payload round trips
   against the CPU interpreter's ray model, plus an any-hit rejecting every second candidate. The
   Metal side of the comparison needs the Mac (`ssh mac`, scratch dir only).

## Build order

1. Role plumbing: `RayStage` on the function descriptor and CLI; refuse as today when unset.
2. Any-hit alone: stage entry, parameter mapping, the `{accept, continue}` result, validated with
   `spirv-val` on the 18 Control libraries (any-hit is 36 of the corpus functions and the simplest
   body). Counts per stage kind after each step.
3. Closest-hit and miss (payload write-back, `OpTraceRayKHR`).
4. Raygen and the trace call; SBT and runtime pieces.
5. Device tests and docs (`REFUSALS.md` rows move from `ours: out of scope by ruling`).

## Open questions

- Confirm the any-hit result order and the fat-payload layout against the converter's runtime
  (not in the repo). A wrong guess accepts or rejects hits silently.
- Is `shaderGroupHandle` data per record needed for the converter's local argument buffer, or is it
  carried in the dispatch argument? Decides whether SBT records need user data.
- A vs B above.
