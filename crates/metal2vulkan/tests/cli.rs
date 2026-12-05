//! The `metal2vulkan` binary (feature `cli`) on owned public fixtures and committed device
//! profiles: it writes what the library compiles, its stages, a refusal as `FALLBACK` with exit
//! status 2 and a repro bundle, its `spirv-val` and `llvm-as` steps, and no scratch file.
#![cfg(feature = "cli")]

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use metal2vulkan::device::{Device, DeviceDescription};
use metal2vulkan::library::Library;
use metal2vulkan::metal::VertexFormat;
use metal2vulkan::pipeline::{
    ComputePipelineDescriptor, FunctionDescriptor, StageSource, VertexAttributeDescriptor,
    VertexBufferLayoutDescriptor, VertexDescriptor,
};
use metal2vulkan::repro::ReproDevice;
use metal2vulkan::Budget;

fn repo() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn fixture(name: &str) -> PathBuf {
    repo()
        .join("../metal2vulkan-validation/fixtures/public/engine")
        .join(name)
}

fn profile(stem: &str) -> PathBuf {
    repo().join(format!("../metal2vulkan-validation/profiles/{stem}.json"))
}

/// A private directory, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Scratch {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "m2v-cli-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Scratch(path)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// The names in the directory, sorted.
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The binary with `args`, its repro bundles under `scratch/repros`, and its tools from the
/// environment unless `env` overrides them.
fn cli(scratch: &Scratch, args: &[&OsStr], env: &[(&str, &Path)]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_metal2vulkan"));
    command
        .args(args)
        .env("METAL2VULKAN_REPRO_DIR", scratch.join("repros"));
    for (name, value) in env {
        command.env(name, value);
    }
    command.output().unwrap()
}

fn os(s: &str) -> &OsStr {
    OsStr::new(s)
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Whether the binary finds `spirv-val` as it would (the override, else `PATH`).
fn spirv_val_found() -> bool {
    let program = std::env::var_os("METAL2VULKAN_SPIRV_VAL").unwrap_or_else(|| "spirv-val".into());
    Command::new(program).arg("--version").output().is_ok()
}

/// The `llvm-as` the binary would run, when there is one.
fn llvm_as() -> Option<PathBuf> {
    let program: PathBuf = std::env::var_os("METAL2VULKAN_LLVM_AS")
        .unwrap_or_else(|| "llvm-as".into())
        .into();
    Command::new(&program)
        .arg("--version")
        .output()
        .ok()
        .map(|_| program)
}

/// A vertex descriptor file in `scratch` giving attribute 0 a `uint` from buffer 0.
fn vertex_descriptor(scratch: &Scratch) -> PathBuf {
    let mut descriptor = VertexDescriptor::new();
    descriptor
        .layouts
        .insert(0, VertexBufferLayoutDescriptor::new(Some(4)));
    descriptor
        .attributes
        .insert(0, VertexAttributeDescriptor::new(VertexFormat::UInt, 0, 0));
    let path = scratch.join("vertex-descriptor.json");
    std::fs::write(&path, serde_json::to_vec(&descriptor).unwrap()).unwrap();
    path
}

/// The one repro bundle under `repros`.
fn only_bundle(repros: &Path) -> PathBuf {
    let bundles = std::fs::read_dir(repros)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect::<Vec<_>>();
    let [bundle] = &bundles[..] else {
        panic!("one repro bundle: {bundles:?}");
    };
    bundle.clone()
}

#[test]
fn a_kernel_writes_the_pipeline_the_library_compiles() {
    let scratch = Scratch::new();
    let input = fixture("ob3_texture_array.air");
    let output = scratch.join("kernel.spv");
    let meta = scratch.join("kernel.json");
    let result = cli(
        &scratch,
        &[
            input.as_os_str(),
            output.as_os_str(),
            os("--profile"),
            profile("moltenvk-m3").as_os_str(),
            os("--emit-meta"),
            meta.as_os_str(),
        ],
        &[],
    );
    let stdout = text(&result.stdout);
    assert!(result.status.success(), "{}", text(&result.stderr));
    assert!(stdout.contains("verified: PASS"), "{stdout}");
    if spirv_val_found() {
        assert!(
            stdout.contains("spirv-val vulkan1.2, vulkan1.4: PASS"),
            "{stdout}"
        );
    } else {
        assert!(stdout.contains("spirv-val: not found"), "{stdout}");
    }

    let json = std::fs::read_to_string(profile("moltenvk-m3")).unwrap();
    let description = DeviceDescription::from_khronos_json(&json, None).unwrap();
    let device = Device::from_queries(description).unwrap();
    let library = Library::parse(&std::fs::read(&input).unwrap()).unwrap();
    let kernel = FunctionDescriptor::new(library.function("ob3_texture_array").unwrap());
    let descriptor = ComputePipelineDescriptor::new(StageSource::Function(kernel));
    let pipeline = device
        .compile_compute_pipeline(&descriptor, &Budget::standard())
        .unwrap();
    assert_eq!(
        std::fs::read(&output).unwrap(),
        pipeline.stage.spirv_bytes()
    );

    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&meta).unwrap()).unwrap();
    assert_eq!(meta["kind"], "compute");
    assert_eq!(meta["stages"][0]["stage"], "comp");
    assert_eq!(meta["stages"][0]["entry_point"], pipeline.stage.entry_point);
    assert_eq!(
        meta["layout"],
        serde_json::to_value(&pipeline.layout).unwrap()
    );
    assert_eq!(
        meta["interface"],
        serde_json::to_value(&pipeline.interface).unwrap()
    );
    assert_eq!(scratch.names(), ["kernel.json", "kernel.spv"]);
}

#[test]
fn a_render_pipeline_writes_a_module_per_stage_from_its_vertex_descriptor() {
    let scratch = Scratch::new();
    let descriptor = vertex_descriptor(&scratch);
    let input = fixture("ob3_vertex_input.air");
    let output = scratch.join("pipeline.spv");
    let profile = profile("moltenvk-m3");
    let args = [
        input.as_os_str(),
        output.as_os_str(),
        os("--profile"),
        profile.as_os_str(),
    ];

    // Without its vertex descriptor, the vertex function's attribute has no format.
    let result = cli(&scratch, &args, &[]);
    assert_eq!(result.status.code(), Some(2), "{}", text(&result.stdout));
    assert!(text(&result.stderr).contains("--vertex-descriptor"));

    let mut with_descriptor = args.to_vec();
    with_descriptor.extend([os("--vertex-descriptor"), descriptor.as_os_str()]);
    let result = cli(&scratch, &with_descriptor, &[]);
    assert!(result.status.success(), "{}", text(&result.stderr));
    assert!(text(&result.stdout).contains("pipeline.vert.spv"));
    let module = std::fs::read(scratch.join("pipeline.vert.spv")).unwrap();
    assert_eq!(module.get(..4), Some(&0x0723_0203u32.to_le_bytes()[..]));
}

/// A vertex library writing `user(a)` and `user(b)`, and a fragment library reading `user(b)`
/// alone: one stage to each library.
const SPLIT_VERTEX: &str = r#"define <{ <4 x float>, float, <2 x float> }> @split_vertex(<2 x float> %position) {
  %p = shufflevector <2 x float> %position, <2 x float> <float 0.0, float 1.0>, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %a = extractelement <2 x float> %position, i64 0
  %o0 = insertvalue <{ <4 x float>, float, <2 x float> }> undef, <4 x float> %p, 0
  %o1 = insertvalue <{ <4 x float>, float, <2 x float> }> %o0, float %a, 1
  %o2 = insertvalue <{ <4 x float>, float, <2 x float> }> %o1, <2 x float> %position, 2
  ret <{ <4 x float>, float, <2 x float> }> %o2
}
!air.vertex = !{!0}
!0 = !{ptr @split_vertex, !1, !5}
!1 = !{!2, !3, !4}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!3 = !{!"air.vertex_output", !"user(a)", !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!4 = !{!"air.vertex_output", !"user(b)", !"air.arg_type_name", !"float2", !"air.arg_name", !"b"}
!5 = !{!6}
!6 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float2", !"air.arg_name", !"position"}
"#;

const SPLIT_FRAGMENT: &str = r#"define <4 x float> @split_fragment(<2 x float> %b) {
  %c = shufflevector <2 x float> %b, <2 x float> <float 0.5, float 1.0>, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  ret <4 x float> %c
}
!air.fragment = !{!0}
!0 = !{ptr @split_fragment, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!3 = !{!4}
!4 = !{i32 0, !"air.fragment_input", !"user(b)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"b"}
"#;

/// The `Location` of each `Input` variable of `module` (SPIR-V words, little-endian bytes).
fn input_locations(module: &[u8]) -> Vec<u32> {
    let words: Vec<u32> = module
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let (mut inputs, mut locations) = (Vec::new(), Vec::new());
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        assert!(count > 0, "a zero-length instruction");
        let ops = &words[at + 1..at + count];
        match words[at] & 0xffff {
            // OpVariable of storage class Input.
            59 if ops.get(2) == Some(&1) => inputs.push(ops[1]),
            // OpDecorate .. Location.
            71 if ops.get(1) == Some(&30) => locations.push((ops[0], ops[2])),
            _ => {}
        }
        at += count;
    }
    locations
        .into_iter()
        .filter(|(id, _)| inputs.contains(id))
        .map(|(_, l)| l)
        .collect()
}

/// On `moltenvk-m3`, a vertex function and a fragment function from two single-stage libraries link
/// as one render pipeline: the fragment input `user(b)` takes the vertex output's location (1,
/// after `user(a)`), not the 0 its own library alone would give it. The fragment library alone is
/// no input; with a kernel the option is a usage error, and a vertex function named from it is a
/// stage mismatch, each exit 2.
#[test]
fn a_fragment_library_links_its_fragment_function_into_the_pipeline() {
    let Some(llvm_as) = llvm_as() else {
        eprintln!("SKIPPED: llvm-as not on PATH and METAL2VULKAN_LLVM_AS unset");
        return;
    };
    let scratch = Scratch::new();
    let vertex = scratch.join("vertex.ll");
    let fragment = scratch.join("fragment.ll");
    std::fs::write(&vertex, SPLIT_VERTEX).unwrap();
    std::fs::write(&fragment, SPLIT_FRAGMENT).unwrap();
    let mut descriptor = VertexDescriptor::new();
    descriptor
        .layouts
        .insert(0, VertexBufferLayoutDescriptor::new(Some(8)));
    descriptor.attributes.insert(
        0,
        VertexAttributeDescriptor::new(VertexFormat::Float2, 0, 0),
    );
    let descriptor_path = scratch.join("vd.json");
    std::fs::write(&descriptor_path, serde_json::to_vec(&descriptor).unwrap()).unwrap();
    let output = scratch.join("pipeline.spv");
    let profile = profile("moltenvk-m3");
    let args = [
        vertex.as_os_str(),
        output.as_os_str(),
        os("--profile"),
        profile.as_os_str(),
        os("--vertex-descriptor"),
        descriptor_path.as_os_str(),
        os("--color-format"),
        os("0:RGBA8Unorm"),
        os("--fragment-library"),
        fragment.as_os_str(),
    ];
    let env = [("METAL2VULKAN_LLVM_AS", llvm_as.as_path())];
    let result = cli(&scratch, &args, &env);
    assert!(result.status.success(), "{}", text(&result.stderr));
    assert!(text(&result.stdout).contains("pipeline.frag.spv"));
    let module = std::fs::read(scratch.join("pipeline.frag.spv")).unwrap();
    assert_eq!(input_locations(&module), [1]);
    assert!(scratch.join("pipeline.vert.spv").exists());
    // The fragment library's function named, as --fragment names one.
    let mut named = args.to_vec();
    named.extend([os("--fragment"), os("split_fragment")]);
    let result = cli(&scratch, &named, &env);
    assert!(result.status.success(), "{}", text(&result.stderr));
    // The fragment library alone is no input.
    let result = cli(
        &scratch,
        &[
            fragment.as_os_str(),
            output.as_os_str(),
            os("--profile"),
            profile.as_os_str(),
        ],
        &env,
    );
    assert_eq!(result.status.code(), Some(2), "{}", text(&result.stdout));
    assert!(text(&result.stderr).contains("--fragment-library"));
    // A kernel takes no fragment library.
    let kernel = fixture("ob3_texture_array.air");
    let mut with_kernel = args.to_vec();
    with_kernel[0] = kernel.as_os_str();
    with_kernel.truncate(4);
    with_kernel.extend([os("--fragment-library"), fragment.as_os_str()]);
    let result = cli(&scratch, &with_kernel, &env);
    assert_eq!(result.status.code(), Some(2), "{}", text(&result.stdout));
    assert!(text(&result.stderr).contains("--fragment-library"));
    // The function named in it must be a fragment function.
    let mut mismatch = args.to_vec();
    mismatch[9] = vertex.as_os_str();
    mismatch.extend([os("--fragment"), os("split_vertex")]);
    let result = cli(&scratch, &mismatch, &env);
    assert_eq!(result.status.code(), Some(2), "{}", text(&result.stdout));
    assert!(
        text(&result.stderr).contains("Vertex function"),
        "{}",
        text(&result.stderr)
    );
}

/// On `moltenvk-m3`, a fragment library reading `user(c)`, which the vertex function does not
/// write, is refused as `UnmatchedVarying`: exit 2 and no module written.
#[test]
fn a_fragment_input_no_vertex_output_writes_is_refused() {
    let Some(llvm_as) = llvm_as() else {
        eprintln!("SKIPPED: llvm-as not on PATH and METAL2VULKAN_LLVM_AS unset");
        return;
    };
    let scratch = Scratch::new();
    let vertex = scratch.join("vertex.ll");
    let fragment = scratch.join("fragment.ll");
    std::fs::write(&vertex, SPLIT_VERTEX).unwrap();
    std::fs::write(&fragment, SPLIT_FRAGMENT.replace("user(b)", "user(c)")).unwrap();
    let mut descriptor = VertexDescriptor::new();
    descriptor
        .layouts
        .insert(0, VertexBufferLayoutDescriptor::new(Some(8)));
    descriptor.attributes.insert(
        0,
        VertexAttributeDescriptor::new(VertexFormat::Float2, 0, 0),
    );
    let descriptor_path = scratch.join("vd.json");
    std::fs::write(&descriptor_path, serde_json::to_vec(&descriptor).unwrap()).unwrap();
    let output = scratch.join("pipeline.spv");
    let profile = profile("moltenvk-m3");
    let args = [
        vertex.as_os_str(),
        output.as_os_str(),
        os("--profile"),
        profile.as_os_str(),
        os("--vertex-descriptor"),
        descriptor_path.as_os_str(),
        os("--color-format"),
        os("0:RGBA8Unorm"),
        os("--fragment-library"),
        fragment.as_os_str(),
    ];
    let env = [("METAL2VULKAN_LLVM_AS", llvm_as.as_path())];
    let result = cli(&scratch, &args, &env);
    assert_eq!(result.status.code(), Some(2), "{}", text(&result.stdout));
    assert!(
        text(&result.stderr).contains("UnmatchedVarying"),
        "{}",
        text(&result.stderr)
    );
    assert!(!scratch.join("pipeline.frag.spv").exists());
    assert!(!scratch.join("pipeline.vert.spv").exists());
}

#[test]
fn a_refusal_is_a_fallback_with_a_repro_bundle_and_no_output() {
    let scratch = Scratch::new();
    let input = fixture("ob3_stage_input.air");
    let output = scratch.join("kernel.spv");
    let result = cli(
        &scratch,
        &[
            input.as_os_str(),
            output.as_os_str(),
            os("--profile"),
            profile("moltenvk-m3").as_os_str(),
        ],
        &[],
    );
    let stderr = text(&result.stderr);
    assert_eq!(result.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("FALLBACK"), "{stderr}");
    assert!(stderr.contains("StageInputDescriptor"), "{stderr}");
    assert!(stderr.contains("--stage-input"), "{stderr}");
    assert!(!output.exists());

    let bundle = only_bundle(&scratch.join("repros"));
    let mut names: Vec<String> = std::fs::read_dir(&bundle)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            "failure.txt",
            "input.air",
            "profile.json",
            "repro-command.txt",
            "repro.sh"
        ]
    );
    assert_eq!(
        std::fs::read(bundle.join("input.air")).unwrap(),
        std::fs::read(&input).unwrap()
    );
    let command = std::fs::read_to_string(bundle.join("repro-command.txt")).unwrap();
    assert_eq!(
        command,
        "metal2vulkan input.air out.spv --profile profile.json\n"
    );
    assert!(std::fs::read_to_string(bundle.join("failure.txt"))
        .unwrap()
        .contains("StageInputDescriptor"));
    assert_eq!(scratch.names(), ["repros"]);
}

/// The built binary runs and prints its help: the usage line, and the `METAL2VULKAN_*` registry
/// it reads.
#[test]
fn the_binary_prints_its_help() {
    let scratch = Scratch::new();
    for flag in ["--help", "-h"] {
        let result = cli(&scratch, &[os(flag)], &[]);
        let stdout = text(&result.stdout);
        assert_eq!(result.status.code(), Some(0), "{}", text(&result.stderr));
        assert!(stdout.starts_with("usage: metal2vulkan "), "{stdout}");
        assert!(stdout.contains("METAL2VULKAN_REPRO_DIR"), "{stdout}");
    }
    assert!(scratch.names().is_empty());
}

#[test]
fn usage_errors_are_fallbacks_without_a_bundle() {
    let scratch = Scratch::new();
    let input = fixture("ob3_texture_array.air");
    for (args, says) in [
        (
            vec![input.as_os_str()],
            "crates/metal2vulkan-validation/profiles",
        ),
        (
            vec![input.as_os_str(), os("--stag"), os("kernel")],
            "unrecognized option `--stag`",
        ),
        (
            vec![input.as_os_str(), os("--constant"), os("0:uchar:256")],
            "0:uchar:256",
        ),
    ] {
        let result = cli(&scratch, &args, &[]);
        let stderr = text(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{stderr}");
        assert!(stderr.contains("FALLBACK"), "{stderr}");
        assert!(stderr.contains(says), "{stderr}");
    }
    assert!(scratch.names().is_empty());
}

#[cfg(unix)]
#[test]
fn spirv_val_runs_unless_skipped_and_a_rejection_is_a_fallback() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new();
    let rejecting = scratch.join("rejecting-spirv-val");
    std::fs::write(
        &rejecting,
        "#!/bin/sh\necho 'error: rejected' >&2\nexit 1\n",
    )
    .unwrap();
    std::fs::set_permissions(&rejecting, std::fs::Permissions::from_mode(0o700)).unwrap();
    let input = fixture("ob3_texture_array.air");
    let output = scratch.join("kernel.spv");
    let profile = profile("runtime-floor");
    let args = [
        input.as_os_str(),
        output.as_os_str(),
        os("--profile"),
        profile.as_os_str(),
    ];

    let result = cli(&scratch, &args, &[("METAL2VULKAN_SPIRV_VAL", &rejecting)]);
    let stderr = text(&result.stderr);
    assert_eq!(result.status.code(), Some(2), "{stderr}");
    assert!(
        stderr.contains("FALLBACK (spirv-val vulkan1.2 rejected"),
        "{stderr}"
    );
    assert!(stderr.contains("error: rejected"), "{stderr}");
    assert!(!output.exists());

    let missing = scratch.join("no-such-spirv-val");
    let result = cli(&scratch, &args, &[("METAL2VULKAN_SPIRV_VAL", &missing)]);
    assert!(result.status.success(), "{}", text(&result.stderr));
    assert!(text(&result.stdout).ends_with("verified: PASS; spirv-val: not found\n"));

    let mut skipped = args.to_vec();
    skipped.push(os("--no-spirv-val"));
    let result = cli(
        &scratch,
        &skipped,
        &[("METAL2VULKAN_SPIRV_VAL", &rejecting)],
    );
    assert!(result.status.success(), "{}", text(&result.stderr));
    assert!(text(&result.stdout).ends_with("verified: PASS\n"));
}

#[test]
fn llvm_text_is_assembled_by_llvm_as() {
    let scratch = Scratch::new();
    let input = fixture("kernel_vector_function_constant.ll");
    let output = scratch.join("kernel.spv");
    let profile = profile("moltenvk-m3");
    let args = [
        input.as_os_str(),
        output.as_os_str(),
        os("--profile"),
        profile.as_os_str(),
    ];

    let missing = scratch.join("no-such-llvm-as");
    let result = cli(&scratch, &args, &[("METAL2VULKAN_LLVM_AS", &missing)]);
    let stderr = text(&result.stderr);
    assert_eq!(result.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("needs llvm-as"), "{stderr}");

    let Some(llvm_as) = llvm_as() else {
        eprintln!("SKIPPED: llvm-as not on PATH and METAL2VULKAN_LLVM_AS unset");
        return;
    };
    // The kernel reads a function constant: it compiles with the constant undefined, as Metal's
    // does, and with its value.
    let result = cli(&scratch, &args, &[("METAL2VULKAN_LLVM_AS", &llvm_as)]);
    assert!(result.status.success(), "{}", text(&result.stderr));
    assert!(output.exists());
    std::fs::remove_file(&output).unwrap();
    let mut supplied = args.to_vec();
    supplied.extend([os("--constant"), os("0:uint4:1,2,3,4")]);
    let result = cli(&scratch, &supplied, &[("METAL2VULKAN_LLVM_AS", &llvm_as)]);
    assert!(result.status.success(), "{}", text(&result.stderr));
    assert!(output.exists());
}

#[cfg(unix)]
#[test]
fn a_bundle_carries_its_descriptor_files_and_replays_the_failure() {
    let scratch = Scratch::new();
    let descriptor = vertex_descriptor(&scratch);
    // The post-tessellation vertex function reads attribute 1 too, which the descriptor lacks.
    let input = fixture("ob3_control_point.air");
    let output = scratch.join("pipeline.spv");
    let profile = profile("moltenvk-m3");
    let result = cli(
        &scratch,
        &[
            input.as_os_str(),
            output.as_os_str(),
            os("--profile"),
            profile.as_os_str(),
            os("--vertex-descriptor"),
            descriptor.as_os_str(),
            os("--no-spirv-val"),
        ],
        &[],
    );
    let stderr = text(&result.stderr);
    assert_eq!(result.status.code(), Some(2), "{stderr}");
    assert!(
        stderr.contains("VertexAttribute { attribute: 1 }"),
        "{stderr}"
    );
    let bundle = only_bundle(&scratch.join("repros"));
    assert_eq!(
        std::fs::read(bundle.join("vertex-descriptor.json")).unwrap(),
        std::fs::read(&descriptor).unwrap()
    );
    assert_eq!(
        std::fs::read_to_string(bundle.join("repro-command.txt")).unwrap(),
        "metal2vulkan input.air out.spv --profile profile.json --vertex-descriptor \
         vertex-descriptor.json --no-spirv-val\n"
    );

    // The bundle's script replays the failure from the bundle alone.
    let binary = Path::new(env!("CARGO_BIN_EXE_metal2vulkan"));
    let path = std::env::join_paths(
        std::iter::once(binary.parent().unwrap().to_path_buf()).chain(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        )),
    )
    .unwrap();
    let replay = Command::new(bundle.join("repro.sh"))
        .env("PATH", path)
        .env("METAL2VULKAN_REPRO_DIR", scratch.join("replays"))
        .output()
        .unwrap();
    let replayed = text(&replay.stderr);
    assert_eq!(replay.status.code(), Some(2), "{replayed}");
    assert!(
        replayed.contains("VertexAttribute { attribute: 1 }"),
        "{replayed}"
    );
}

/// `--device` reads a device description and policy (`ReproDevice`'s JSON) in place of
/// `--profile`, and compiles the same pipeline the profile's device does; the
/// two together, or `--profile-name` with `--device`, are usage errors.
#[test]
fn a_device_file_takes_the_place_of_a_profile() {
    let scratch = Scratch::new();
    let json = std::fs::read_to_string(profile("moltenvk-m3")).unwrap();
    let description = DeviceDescription::from_khronos_json(&json, None).unwrap();
    let device_file = scratch.join("device.json");
    std::fs::write(
        &device_file,
        ReproDevice::new(description).to_json().unwrap(),
    )
    .unwrap();
    let input = fixture("ob3_texture_array.air");
    let by_profile = scratch.join("profile.spv");
    let by_device = scratch.join("device.spv");
    for (output, flag, file) in [
        (&by_profile, "--profile", profile("moltenvk-m3")),
        (&by_device, "--device", device_file.clone()),
    ] {
        let result = cli(
            &scratch,
            &[
                input.as_os_str(),
                output.as_os_str(),
                os(flag),
                file.as_os_str(),
                os("--no-spirv-val"),
            ],
            &[],
        );
        assert!(result.status.success(), "{}", text(&result.stderr));
    }
    assert_eq!(
        std::fs::read(&by_profile).unwrap(),
        std::fs::read(&by_device).unwrap()
    );
    let profile_path = profile("moltenvk-m3");
    for extra in [
        [os("--profile"), profile_path.as_os_str()],
        [os("--profile-name"), os("any")],
    ] {
        let mut args = vec![
            input.as_os_str(),
            by_device.as_os_str(),
            os("--device"),
            device_file.as_os_str(),
        ];
        args.extend(extra);
        let result = cli(&scratch, &args, &[]);
        assert_eq!(result.status.code(), Some(2), "{}", text(&result.stderr));
        assert!(text(&result.stderr).contains("--device"));
    }
}
