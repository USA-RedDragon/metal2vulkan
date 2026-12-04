; Owned synthetic fixture: a fragment function with an integer varying whose interpolation
; metadata is written the way Apple's Metal shader converter writes it, a sampling key before
; air.flat. Not derived from a third-party metallib.
source_filename = "fragment_converter_flat_integer.ll"
target triple = "air64-apple-macosx14.0.0"

define <4 x float> @converter_flat_integer(<4 x float> %position, i32 %id) {
  %f = uitofp i32 %id to float
  %color = insertelement <4 x float> zeroinitializer, float %f, i32 0
  ret <4 x float> %color
}

!air.fragment = !{!0}
!0 = !{ptr @converter_flat_integer, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!5 = !{i32 1, !"air.fragment_input", !"generated(2idj)", !"air.center", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
