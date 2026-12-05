//! Textures read and written through the descriptor heap of Apple's Metal shader converter, under
//! a device cfg on every device of the cfg's kind.
//!
//! The owned fixture `kernel_converter_descriptor_heap` has two kernels over a top-level argument
//! buffer whose layout is empty: its first word is the address of an array of 24-byte descriptors,
//! and a texture is the second word of the descriptor at the thread's index. Here that word is the
//! texture's resource ID (`Texture::gpu_resource_id`), for 4 `RGBA8Unorm` textures of 1 by 1
//! texel, shader read and write usage:
//!
//! - `heap_texture_read` stores the first channel its thread's texture reads at texel 0 (10, 20,
//!   30 and 40 over 255): on every device the stored floats are those, one per thread;
//! - `heap_texture_write` writes (1, 0.5, 0.25, 0.125) to the texel of its thread's texture: on
//!   every device each texture holds those channels as unorm codes (within one code of 255 times
//!   the value, for the rounding of the half and the quarter).
//!
//! `llvm-as` assembles the fixture; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished, Arena};
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, HostBytes, IndexClass,
        Library, PixelFormat, Region, Resource, ResourceUsage, StageSource, TextureDescriptor,
        TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    const FIXTURE: &str = include_str!(
        "../../../metal2vulkan-validation/fixtures/public/kernel_converter_descriptor_heap.ll"
    );
    /// Textures, and threads of a dispatch.
    const TEXTURES: u32 = 4;

    #[test]
    fn every_device_reads_and_writes_the_textures_of_a_converter_descriptor_heap() {
        let library = match llvm_assemble_text(FIXTURE) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("the descriptor heap fixture: {error:?}"),
        };
        let mut wrong = Vec::new();
        each_device("converter descriptor heap", |name, _, device| {
            let state = |kernel: &str| {
                let function = library.function(kernel).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                (device.new_compute_pipeline_state(&descriptor, |samplers| {
                    Ok(vec![0; samplers.len()])
                }))
                .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"))
            };
            let _grant = (device.grant_indices(IndexClass::Texture, 1, TEXTURES))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let textures: Vec<_> = (0..TEXTURES)
                .map(|g| {
                    let mut d =
                        TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 1, 1);
                    d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                    let texture = (device.new_texture(&d, Some(1 + g)))
                        .unwrap_or_else(|error| panic!("{name}: texture {g}: {error}"));
                    let region = Region {
                        origin: [0; 3],
                        size: [1, 1, 1],
                    };
                    let code = 10 * (g as u8 + 1);
                    (texture.replace_region(
                        region,
                        0,
                        0,
                        HostBytes::from(&[code, 0, 0, 255][..]),
                        4,
                        4,
                    ))
                    .unwrap_or_else(|error| panic!("{name}: texture {g}: {error}"));
                    texture
                })
                .collect();
            let mut arena = Arena::new(&device);
            let (top, heap, out) = (arena.buffer(), arena.buffer(), arena.buffer());
            // SAFETY (each write): the bytes lie in a live 256-byte Shared buffer that no GPU work
            // uses yet.
            let put = |buffer: &crate::Buffer, at: usize, word: u64| unsafe {
                let contents = buffer.contents().expect("a Shared buffer");
                std::ptr::copy_nonoverlapping(
                    word.to_le_bytes().as_ptr(),
                    contents.as_ptr().add(at),
                    8,
                )
            };
            put(&top, 0, heap.gpu_address());
            for (g, texture) in textures.iter().enumerate() {
                let id = texture.gpu_resource_id();
                put(
                    &heap,
                    24 * g + 8,
                    u64::from(id.index) | u64::from(id.word) << 32,
                );
            }
            let run = |kernel: &str| {
                let pipeline = state(kernel);
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                for texture in &textures {
                    let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                    (encoder.use_resource(Resource::Texture(texture), usage)).expect("a use");
                }
                (encoder.use_resource(Resource::Buffer(&heap), ResourceUsage::READ))
                    .expect("a use");
                encoder.set_buffer(Some(&top), 0, 2).expect("a buffer");
                encoder.set_buffer(Some(&out), 0, 3).expect("a buffer");
                (encoder.set_compute_pipeline_state(&pipeline)).expect("the state");
                (encoder.dispatch_threadgroups([1, 1, 1], [TEXTURES, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished("converter descriptor heap", &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}: {kernel}");
            };
            run("heap_texture_read");
            let contents = out.contents().expect("a Shared buffer").cast::<f32>();
            let stored: Vec<f32> = (0..TEXTURES as usize)
                // SAFETY: the buffer is alive and 256 bytes long, and its work completed.
                .map(|i| unsafe { contents.as_ptr().add(i).read_volatile() })
                .collect();
            let bad = (stored.iter().enumerate())
                .filter(|(g, v)| (**v - 10.0 * (*g as f32 + 1.0) / 255.0).abs() > 1.0 / 1024.0)
                .count();
            println!(
                "{name}: heap_texture_read: {bad} wrong reads of {TEXTURES}, stored {stored:?}"
            );
            if bad > 0 {
                wrong.push(format!("{name}: read: {stored:?}"));
            }
            run("heap_texture_write");
            let want = [1.0f32, 0.5, 0.25, 0.125].map(|v| (v * 255.0).round() as i32);
            let mut bad = 0;
            for (g, texture) in textures.iter().enumerate() {
                let mut bytes = [0u8; 4];
                let region = Region {
                    origin: [0; 3],
                    size: [1, 1, 1],
                };
                (texture.get_bytes(&mut bytes, 4, 4, region, 0, 0))
                    .unwrap_or_else(|error| panic!("{name}: texture {g}: {error}"));
                if (bytes.iter().zip(want)).any(|(&b, w)| (i32::from(b) - w).abs() > 1) {
                    bad += 1;
                    wrong.push(format!(
                        "{name}: write: texture {g} holds {bytes:?}, want {want:?}"
                    ));
                }
            }
            println!("{name}: heap_texture_write: {bad} wrong textures of {TEXTURES}");
        });
        assert!(wrong.is_empty(), "wrong: {wrong:#?}");
    }
}
