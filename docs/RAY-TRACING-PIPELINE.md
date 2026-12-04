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
