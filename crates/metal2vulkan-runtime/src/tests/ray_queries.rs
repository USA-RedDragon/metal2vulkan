//! Ray intersection on a device, under a device cfg, on every device of the cfg's kind that
//! enables ray queries (`floor::RAY_EXTENSIONS`): the Metal shader converter's ray-generation
//! form, a visible function that reads its acceleration structure, its intersection function
//! table and its output from its dispatch argument (`docs/RESOURCE-ID.md`, ray tracing handles),
//! compiled as a kernel and dispatched over one ray per thread.
//!
//! The runtime builds no acceleration structure, so the test builds one with the device's raw
//! handles ([`crate::Device::raw`]): one triangle, not opaque, whose span at `y = 0` is
//! `x < 2.5`, in one instance of mask `0xff` at table offset 0. Thread `t` traces from
//! `(t, 0, -1)` along `+z`, so threads 0 to 2 cross it at distance 1 and the others miss. Each
//! thread writes the intersection's type, Metal's `intersection_type` (1 a triangle, 0 none).
//!
//! The table's entry 0 decides each candidate, as `lower::raytracing` reads it: a null table and
//! the opaque triangle function commit it; an entry never set leaves it; the any-hit function that
//! returns the constant `{true, true}` commits it, and the one that returns `{false, false}` ends
//! the search with nothing committed (`air::canon::any_hit`).
//!
//! `llvm-as` assembles the modules; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use ash::vk;

    use crate::tests::command::on_device::{each_device, finished, Arena};
    use crate::{
        Buffer, ComputePipelineDescriptor, DispatchType, FunctionDescriptor, Library,
        LinkedFunction, StageSource,
    };
    use metal2vulkan::pipeline::LinkedFunctions;
    use metal2vulkan_devtools::{llvm_assemble, AssembleError};

    /// Threads of the dispatch, one ray each.
    const THREADS: u32 = 8;

    /// The threads whose ray crosses the triangle.
    const HITS: u32 = 3;

    const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64-apple-macosx14.0.0\"\n\n";

    /// The ray-generation function: the structure, the table and the output at bytes 0, 8 and 16
    /// of its dispatch argument (parameter 4); thread `t` stores its intersection's type at
    /// `out[t]`.
    const TRACER: &str = r#"define void @tracer(ptr addrspace(2) %0, ptr addrspace(2) %1, ptr addrspace(2) %2, ptr addrspace(2) %3, ptr addrspace(2) %4, <3 x i32> %5) {
  %as = load ptr addrspace(1), ptr addrspace(2) %4, align 8
  %tp = getelementptr i8, ptr addrspace(2) %4, i64 8
  %ift = load ptr addrspace(1), ptr addrspace(2) %tp, align 8
  %op = getelementptr i8, ptr addrspace(2) %4, i64 16
  %out = load ptr addrspace(1), ptr addrspace(2) %op, align 8
  %t = extractelement <3 x i32> %5, i64 0
  %x = uitofp i32 %t to float
  %o = insertelement <3 x float> <float 0.0, float 0.0, float -1.0>, float %x, i64 0
  %r = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.intersect.instancing.triangle_data.world_space_data(<3 x float> %o, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 100.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) %ift, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ty = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %r, 0
  %p = getelementptr i32, ptr addrspace(1) %out, i32 %t
  store i32 %ty, ptr addrspace(1) %p, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.intersect.instancing.triangle_data.world_space_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
!air.visible = !{!0}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @tracer, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !11}
!3 = !{i32 0, !"air.visible_input", !"air.arg_name", !"g"}
!4 = !{i32 1, !"air.visible_input", !"air.arg_name", !"l"}
!5 = !{i32 2, !"air.visible_input", !"air.arg_name", !"r"}
!6 = !{i32 3, !"air.visible_input", !"air.arg_name", !"s"}
!7 = !{i32 4, !"air.visible_input", !"air.arg_name", !"mtl_dispatch_rays_argument", !"air.arg_unused"}
!11 = !{i32 5, !"air.visible_input", !"air.arg_name", !"mtl_ray_index"}
!8 = !{i32 2, i32 6, i32 0}
!9 = !{!"Metal", i32 3, i32 1, i32 0}
"#;

    /// The any-hit functions: accept and continue, and reject and end.
    const ANY_HITS: &str = r#"define { i1, i1 } @ah_accept(i32 %x) {
  ret { i1, i1 } { i1 true, i1 true }
}
define { i1, i1 } @ah_end(i32 %x) {
  ret { i1, i1 } { i1 false, i1 false }
}
!air.visible = !{!0, !4}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @ah_accept, !10, !2}
!4 = !{ptr @ah_end, !10, !2}
!10 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.visible_input", !"air.arg_name", !"x"}
!8 = !{i32 2, i32 6, i32 0}
!9 = !{!"Metal", i32 3, i32 1, i32 0}
"#;

    /// `text` after [`HEADER`] as a library, or `None` where `llvm-as` is missing.
    fn library(tag: &str, text: &str) -> Option<Library> {
        let dir =
            std::env::temp_dir().join(format!("m2v-ray-queries-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch");
        let ll = dir.join("m.ll");
        std::fs::write(&ll, format!("{HEADER}{text}")).expect("write");
        let r = llvm_assemble(&ll);
        let _ = std::fs::remove_dir_all(&dir);
        match r {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("{tag}: {error:?}"),
        }
    }

    /// A buffer and its memory, made for the acceleration structure's build, with its device
    /// address.
    struct Raw {
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        address: u64,
    }

    /// The acceleration structures of one scene: a bottom level holding the triangle and a top
    /// level holding one instance of it, with everything they were built from.
    struct Scene {
        loader: ash::khr::acceleration_structure::Device,
        structures: Vec<vk::AccelerationStructureKHR>,
        buffers: Vec<Raw>,
        /// The top level's device address.
        top: u64,
    }

    impl Scene {
        /// Destroy everything, the device idle.
        fn destroy(self, device: &ash::Device) {
            // SAFETY: the work that read the structures completed; nothing else holds them.
            unsafe {
                for s in self.structures {
                    self.loader.destroy_acceleration_structure(s, None);
                }
                for b in self.buffers {
                    device.destroy_buffer(b.buffer, None);
                    device.free_memory(b.memory, None);
                }
            }
        }
    }

    /// A host-visible buffer of `size` bytes with `usage` and a device address, holding `bytes`
    /// at its start.
    fn raw_buffer(
        raw: &crate::RawDevice<'_>,
        size: u64,
        usage: vk::BufferUsageFlags,
        bytes: &[u8],
    ) -> Raw {
        let device = raw.device;
        // SAFETY: valid create and allocate infos on a live device; the memory is mapped only
        // while the bytes are written.
        unsafe {
            let buffer = device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size.max(16))
                        .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .expect("a buffer");
            let needs = device.get_buffer_memory_requirements(buffer);
            let types = raw
                .instance
                .get_physical_device_memory_properties(raw.physical_device);
            let wanted =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let index = (0..types.memory_type_count)
                .find(|&i| {
                    needs.memory_type_bits & (1 << i) != 0
                        && types.memory_types[i as usize]
                            .property_flags
                            .contains(wanted)
                })
                .expect("a host-visible memory type");
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let memory = device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(needs.size)
                        .memory_type_index(index)
                        .push_next(&mut flags),
                    None,
                )
                .expect("memory");
            device
                .bind_buffer_memory(buffer, memory, 0)
                .expect("a binding");
            if !bytes.is_empty() {
                let at = device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                    .expect("a mapping");
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast::<u8>(), bytes.len());
                device.unmap_memory(memory);
            }
            let address = device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            Raw {
                buffer,
                memory,
                address,
            }
        }
    }

    /// The bytes of `floats`.
    fn float_bytes(floats: &[f32]) -> Vec<u8> {
        floats.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    /// Build the scene on `device`: the triangle `(-1, -1, 0)`, `(6, -1, 0)`, `(-1, 1, 0)`, not
    /// opaque, in one instance (identity transform, mask 0xff, table offset 0).
    fn build(device: &crate::Device) -> Scene {
        let raw = device.raw();
        let loader = ash::khr::acceleration_structure::Device::new(raw.instance, raw.device);
        let mut buffers = Vec::new();
        let mut structures = Vec::new();
        let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let storage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        let scratch_usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let vertices = raw_buffer(
            &raw,
            36,
            input,
            &float_bytes(&[-1.0, -1.0, 0.0, 6.0, -1.0, 0.0, -1.0, 1.0, 0.0]),
        );
        // SAFETY: every handle is live; the build commands run on the runtime's queue under its
        // lock, and the host waits for them.
        unsafe {
            let build = |level: vk::AccelerationStructureTypeKHR,
                         geometry: vk::AccelerationStructureGeometryKHR<'_>,
                         primitives: u32,
                         buffers: &mut Vec<Raw>|
             -> (vk::AccelerationStructureKHR, u64) {
                let geometries = [geometry];
                let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                    .ty(level)
                    .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                    .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                    .geometries(&geometries);
                let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
                loader.get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &info,
                    &[primitives],
                    &mut sizes,
                );
                let backing = raw_buffer(&raw, sizes.acceleration_structure_size, storage, &[]);
                let structure = loader
                    .create_acceleration_structure(
                        &vk::AccelerationStructureCreateInfoKHR::default()
                            .buffer(backing.buffer)
                            .size(sizes.acceleration_structure_size)
                            .ty(level),
                        None,
                    )
                    .expect("a structure");
                // The scratch at an address a multiple of 256, past the widest alignment the
                // property allows.
                let scratch = raw_buffer(&raw, sizes.build_scratch_size + 256, scratch_usage, &[]);
                info = info.dst_acceleration_structure(structure).scratch_data(
                    vk::DeviceOrHostAddressKHR {
                        device_address: (scratch.address + 255) & !255,
                    },
                );
                let range = [vk::AccelerationStructureBuildRangeInfoKHR::default()
                    .primitive_count(primitives)];
                let pool = raw
                    .device
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(raw.queue_family_index),
                        None,
                    )
                    .expect("a pool");
                let commands = raw
                    .device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .command_buffer_count(1),
                    )
                    .expect("a command buffer");
                raw.device
                    .begin_command_buffer(
                        commands[0],
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .expect("a begin");
                loader.cmd_build_acceleration_structures(
                    commands[0],
                    std::slice::from_ref(&info),
                    &[&range[..]],
                );
                // The build's writes, visible to what reads the structure next (the top level's
                // build, the dispatch).
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                    .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR);
                raw.device.cmd_pipeline_barrier(
                    commands[0],
                    vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                    vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                        | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                raw.device.end_command_buffer(commands[0]).expect("an end");
                device.with_present_queue(|queue| {
                    raw.device
                        .queue_submit(
                            queue,
                            &[vk::SubmitInfo::default().command_buffers(&commands)],
                            vk::Fence::null(),
                        )
                        .expect("a submit");
                    raw.device.queue_wait_idle(queue).expect("a wait");
                });
                raw.device.destroy_command_pool(pool, None);
                let address = loader.get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                        .acceleration_structure(structure),
                );
                buffers.push(backing);
                buffers.push(scratch);
                (structure, address)
            };
            let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: vertices.address,
                })
                .vertex_stride(12)
                .max_vertex(2)
                .index_type(vk::IndexType::NONE_KHR);
            // Not opaque: each candidate reaches the table.
            let geometry = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { triangles });
            let (bottom, bottom_address) = build(
                vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                geometry,
                1,
                &mut buffers,
            );
            structures.push(bottom);
            let instance = vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR {
                    matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                },
                instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xff),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                    device_handle: bottom_address,
                },
            };
            let instance_bytes = std::slice::from_raw_parts(
                std::ptr::from_ref(&instance).cast::<u8>(),
                std::mem::size_of::<vk::AccelerationStructureInstanceKHR>(),
            );
            let instances = raw_buffer(&raw, 64, input, instance_bytes);
            let geometry = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .geometry(vk::AccelerationStructureGeometryDataKHR {
                    instances: vk::AccelerationStructureGeometryInstancesDataKHR::default().data(
                        vk::DeviceOrHostAddressConstKHR {
                            device_address: instances.address,
                        },
                    ),
                });
            let (top, top_address) = build(
                vk::AccelerationStructureTypeKHR::TOP_LEVEL,
                geometry,
                1,
                &mut buffers,
            );
            structures.push(top);
            buffers.push(vertices);
            buffers.push(instances);
            Scene {
                loader,
                structures,
                buffers,
                top: top_address,
            }
        }
    }

    /// The words of `buffer`, read once its writer completed.
    fn words(buffer: &Buffer) -> Vec<u32> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the work that wrote the buffer completed; it holds at least `THREADS` words.
        let words = unsafe {
            std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), THREADS as usize)
        };
        words.to_vec()
    }

    /// Write `bytes` at the start of Shared buffer `buffer`.
    fn write(buffer: &Buffer, bytes: &[u8]) {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: nothing reads the buffer yet; it holds at least `bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len());
        }
    }

    #[test]
    fn every_ray_query_device_decides_candidates_by_the_table_s_entry() {
        let (Some(tracer), Some(any_hits)) = (library("tracer", TRACER), library("ah", ANY_HITS))
        else {
            return;
        };
        let function = |name: &str| any_hits.function(name).expect(name);
        let linked = LinkedFunctions::new()
            .with_function(function("ah_accept"))
            .with_function(function("ah_end"));
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(tracer.function("tracer").expect("the tracer"))
                .with_linked(linked),
        ));
        let mut traced = 0;
        each_device("ray_queries", |name, _, device| {
            let rays = device
                .extensions()
                .iter()
                .any(|e| e.as_c_str() == ash::khr::ray_query::NAME);
            if !rays {
                println!("{name}: no ray queries; skipped");
                return;
            }
            traced += 1;
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let word = |f: &str| {
                state
                    .function_handle(&LinkedFunction::new(function(f)))
                    .map(crate::FunctionHandle::word)
                    .unwrap_or_else(|| panic!("{name}: {f}'s handle"))
            };
            let scene = build(&device);
            let mut arena = Arena::new(&device);
            // Entry 0 of each table, and what a hit thread then writes: `None` for a null table.
            let cases: [(Option<u32>, u32); 5] = [
                (None, 1),
                (Some(1), 1),
                (Some(word("ah_accept")), 1),
                (Some(0), 0),
                (Some(word("ah_end")), 0),
            ];
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder
                .set_compute_pipeline_state(&state)
                .expect("the state");
            let mut outs = Vec::new();
            let mut held = Vec::new();
            for (entry, _) in cases {
                let out = arena.buffer();
                let table = entry.map(|e| {
                    let t = arena.buffer();
                    write(&t, &[1u32, 1, e].map(u32::to_le_bytes).concat());
                    t
                });
                let argument = arena.buffer();
                let table_address = table.as_ref().map_or(0, Buffer::gpu_address);
                write(
                    &argument,
                    &[scene.top, table_address, out.gpu_address()]
                        .map(u64::to_le_bytes)
                        .concat(),
                );
                for slot in 0..4 {
                    encoder
                        .set_buffer(Some(&argument), 0, slot)
                        .expect("a buffer");
                }
                encoder
                    .set_buffer(Some(&argument), 0, 4)
                    .expect("the argument");
                (encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1])).expect("a dispatch");
                outs.push(out);
                held.push((table, argument));
            }
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            for (at, ((entry, hit), out)) in cases.iter().zip(&outs).enumerate() {
                let want: Vec<u32> = (0..THREADS)
                    .map(|t| if t < HITS { *hit } else { 0 })
                    .collect();
                assert_eq!(words(out), want, "{name}: case {at}, entry {entry:?}");
            }
            drop(held);
            drop(outs);
            drop(arena);
            scene.destroy(device.raw().device);
            println!("{name}: every table entry decided its candidates");
        });
        assert!(
            traced > 0,
            "no device of this cfg's kind enables ray queries"
        );
    }
}
