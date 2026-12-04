; Owned synthetic fixture, written by hand in the form Apple's Metal shader converter gives a
; compute function that reaches a descriptor heap: the top-level argument buffer is an
; `air.indirect_buffer` with an empty `air.struct_type_info`, its first word the address of an
; array of 24-byte descriptors { buffer address, texture, metadata }, and a texture is read from a
; descriptor at an index the program computes. Not derived from a third-party metallib.
source_filename = "kernel_converter_descriptor_heap.ll"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"

%struct__desc = type { ptr addrspace(1), ptr addrspace(1), i64 }

define void @heap_texture_read(<3 x i32> %gid, ptr addrspace(2) %top, ptr addrspace(1) %out) {
  %heap = load ptr addrspace(2), ptr addrspace(2) %top, align 8
  %x = extractelement <3 x i32> %gid, i64 0
  %index = zext i32 %x to i64
  %slot = getelementptr inbounds %struct__desc, ptr addrspace(2) %heap, i64 %index, i32 1
  %tex = load ptr addrspace(1), ptr addrspace(2) %slot, align 8
  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %texel = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %smp, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)
  %color = extractvalue { <4 x float>, i8 } %texel, 0
  %first = extractelement <4 x float> %color, i64 0
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i64 %index
  store float %first, ptr addrspace(1) %dst, align 4
  ret void
}

define void @heap_texture_write(<3 x i32> %gid, ptr addrspace(2) %top, ptr addrspace(1) %out) {
  %heap = load ptr addrspace(2), ptr addrspace(2) %top, align 8
  %x = extractelement <3 x i32> %gid, i64 0
  %index = zext i32 %x to i64
  %slot = getelementptr inbounds %struct__desc, ptr addrspace(2) %heap, i64 %index, i32 1
  %tex = load ptr addrspace(1), ptr addrspace(2) %slot, align 8
  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %tex, <2 x i32> zeroinitializer, <4 x float> <float 1.0, float 0.5, float 0.25, float 0.125>, i32 0, i32 2)
  ret void
}

declare ptr addrspace(2) @air.get_read_sampler() #0
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32) #1
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32) #2

attributes #0 = { nounwind memory(none) }
attributes #1 = { nounwind memory(read) }
attributes #2 = { nounwind memory(write) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8, !9}
!air.version = !{!10}
!air.language_version = !{!11}
!air.kernel = !{!12, !20}

!0 = !{i32 7, !"air.max_device_buffers", i32 31}
!1 = !{i32 7, !"air.max_constant_buffers", i32 31}
!2 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!3 = !{i32 7, !"air.max_textures", i32 128}
!4 = !{i32 7, !"air.max_read_write_textures", i32 8}
!5 = !{i32 7, !"air.max_samplers", i32 16}
!6 = !{i32 7, !"agx.allow_mismatched_component_counts", i32 1}
!7 = !{i32 1, !"irc.version_major", i32 3}
!8 = !{i32 1, !"irc.version_minor", i32 0}
!9 = !{i32 1, !"irc.version_patch", i32 0}
!10 = !{i32 2, i32 6, i32 0}
!11 = !{!"Metal", i32 3, i32 1, i32 0}
!12 = !{ptr @heap_texture_read, !13, !14}
!13 = !{}
!14 = !{!15, !16, !17}
!15 = !{i32 0, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"gid"}
!16 = !{i32 1, !"air.indirect_buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !13, !"air.arg_type_name", !"struct.top_level_global_ab", !"air.arg_name", !"struct.top_level_global_ab"}
!17 = !{i32 2, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!20 = !{ptr @heap_texture_write, !13, !14}
