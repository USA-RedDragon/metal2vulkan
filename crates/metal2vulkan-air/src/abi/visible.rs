//! `!air.visible`: the functions a module exports to the Metal linker.
//!
//! Each list entry is `!{ptr @fn, !outputs, !inputs[, !stitching]}`:
//!
//! - `!outputs` holds at most one `!{!"air.visible_output", <attr>*}` node, the return value;
//! - `!inputs` holds one node per LLVM parameter, `!{i32 <param>, !"air.visible_input",
//!   <attr>*}` or `!{i32 <param>, !"air.visible_padding"}`;
//! - the attributes are `air.arg_type_name` and `air.arg_name`, each at most once, and an input's
//!   `air.arg_unused` (the Metal shader converter's), which is accepted and not read;
//! - `!stitching` (a `[[stitchable]]` function) is `!{!"air.stitching_info", <result>,
//!   <argument>*}`, where the result is `null` (a `void` function) or a stitching type, each
//!   argument is `!{!"air.stitching_argument", <stitching type>[, !"<name>"]}`, and a stitching
//!   type is `!{!"air.stitching_type", !<descriptor>, <helper>, <helper>, <helper>, <helper>}`
//!   with each helper a function or `null`.
//!
//! The recursive MSL type descriptor of a stitching type is only required to be a node: it
//! describes the value for a stitching graph, which no translation reads (the helper functions
//! are ordinary functions of the module). Everything else is strict: an unknown key, a missing
//! operand, or a repeated attribute is an [`AbiError`].

use super::keys::Key;
use super::md::{kept_diag, node_ops, saw_str, Ops, Site, Tok};
use super::{
    AbiInt, Access, ArgTypeInfo, BufferArg, Builtin, EntryPoint, ParamBinding, ParamRole, Slot,
    Stage, Stitching, StitchingArgument, StitchingType, VisibleFunction, VisibleOutput,
    VisibleParam, VisibleParamKind,
};
use crate::budget::Meter;
use crate::error::Error;
use crate::error::{AbiError, DiagName};
use crate::ir::{AddrSpace, MdId, Module, Type};

/// Decode one `!air.visible` entry.
pub(super) fn function(m: &Module, id: MdId, meter: &mut Meter) -> Result<VisibleFunction, Error> {
    meter.tick(1)?;
    let module_site = Site::module();
    let key = Some("air.visible");
    let mut n = Ops::node(m, id, module_site.clone())?;
    let func = match n.next(key)? {
        Tok::Func(f) => f,
        _ => return Err(module_site.err(AbiError::BadValue, key)),
    };
    let name = m
        .func(func)
        .and_then(|f| m.symbols().get(f.name))
        .ok_or_else(|| module_site.err(AbiError::BadValue, key))?;
    let name = kept_diag(name, meter)?;
    let site = Site {
        entry: Some(name.clone()),
        arg: None,
    };
    n.site = site.clone();
    let outputs_node = n.child(key)?;
    let inputs_node = n.child(key)?;
    let stitching = if n.is_done() {
        None
    } else {
        Some(stitching(m, n.child(key)?, &site, meter)?)
    };
    n.finish()?;

    let output_ids = node_ops(m, outputs_node).ok_or_else(|| site.err(AbiError::BadValue, key))?;
    let mut outputs = Vec::new();
    meter.reserve(&mut outputs, output_ids.len())?;
    for &op in output_ids {
        meter.tick(1)?;
        let op = op.ok_or_else(|| site.err(AbiError::BadValue, key))?;
        let mut o = Ops::node(m, op, site.clone())?;
        match role(&mut o)? {
            Key::VisibleOutput => {}
            other => return Err(site.err(AbiError::UnknownKey, Some(other.name()))),
        }
        let (type_name, arg_name, unused) = attrs(&mut o, meter)?;
        if arg_name.is_some() {
            return Err(site.err(AbiError::UnknownKey, Some(Key::ArgName.name())));
        }
        // An argument's mark: a return value has none.
        if unused {
            return Err(site.err(AbiError::UnknownKey, Some(Key::ArgUnused.name())));
        }
        outputs.push(VisibleOutput { type_name });
    }

    let input_ids = node_ops(m, inputs_node).ok_or_else(|| site.err(AbiError::BadValue, key))?;
    let mut params = Vec::new();
    meter.reserve(&mut params, input_ids.len())?;
    for &op in input_ids {
        meter.tick(1)?;
        let op = op.ok_or_else(|| site.err(AbiError::BadValue, key))?;
        let mut i = Ops::node(m, op, site.clone())?;
        let param = i.u32(key)?;
        i.site.arg = Some(param);
        let kind = match role(&mut i)? {
            Key::VisibleInput => {
                let (type_name, name, _) = attrs(&mut i, meter)?;
                VisibleParamKind::Input { type_name, name }
            }
            Key::VisiblePadding => {
                i.finish()?;
                VisibleParamKind::Padding
            }
            other => return Err(i.site.err(AbiError::UnknownKey, Some(other.name()))),
        };
        params.push(VisibleParam { param, kind });
    }
    Ok(VisibleFunction {
        func,
        params,
        outputs,
        stitching,
        name,
    })
}

/// The role key of a visible input or output node; a string the ABI does not define is
/// `UnknownKey`, naming it.
fn role(ops: &mut Ops<'_>) -> Result<Key, Error> {
    let s = ops.string(None)?;
    Key::parse(s).ok_or_else(|| ops.site.unknown(None, saw_str(s)))
}

/// `air.arg_type_name`, `air.arg_name` and `air.arg_unused`, each at most once, until the node
/// ends: the two names, and whether it said `air.arg_unused`.
fn attrs(
    ops: &mut Ops<'_>,
    meter: &mut Meter,
) -> Result<(Option<DiagName>, Option<DiagName>, bool), Error> {
    let (mut type_name, mut name, mut unused) = (None, None, false);
    while !ops.is_done() {
        meter.tick(1)?;
        let k = role(ops)?;
        let slot = match k {
            Key::ArgTypeName => &mut type_name,
            Key::ArgName => &mut name,
            // The Metal shader converter's visible functions mark the arguments their bodies do
            // not read, at most once each; a linked call passes every argument whatever it says,
            // and no translation reads it.
            Key::ArgUnused if !unused => {
                unused = true;
                continue;
            }
            Key::ArgUnused => return Err(ops.site.err(AbiError::BadValue, Some(k.name()))),
            other => return Err(ops.site.err(AbiError::UnknownKey, Some(other.name()))),
        };
        if slot.is_some() {
            return Err(ops.site.err(AbiError::BadValue, Some(k.name())));
        }
        *slot = Some(ops.diag(Some(k.name()), meter)?);
    }
    Ok((type_name, name, unused))
}

const STITCHING_INFO: &str = "air.stitching_info";
const STITCHING_ARGUMENT: &str = "air.stitching_argument";
const STITCHING_TYPE: &str = "air.stitching_type";

/// `!{!"air.stitching_info", null | <stitching type>, <argument>*}`.
fn stitching(m: &Module, id: MdId, site: &Site, meter: &mut Meter) -> Result<Stitching, Error> {
    let key = Some(STITCHING_INFO);
    let mut n = Ops::node(m, id, site.clone())?;
    tag(&mut n, STITCHING_INFO)?;
    let result = match n.next(key)? {
        Tok::Null => None,
        Tok::Node(ty) => Some(stitching_type(m, ty, site)?),
        _ => return Err(site.err(AbiError::BadValue, key)),
    };
    let mut arguments = Vec::new();
    meter.reserve(&mut arguments, n.len().saturating_sub(2))?;
    while !n.is_done() {
        meter.tick(1)?;
        let arg_key = Some(STITCHING_ARGUMENT);
        let mut a = Ops::node(m, n.child(key)?, site.clone())?;
        tag(&mut a, STITCHING_ARGUMENT)?;
        let ty = stitching_type(m, a.child(arg_key)?, site)?;
        let name = if a.is_done() {
            None
        } else {
            Some(a.diag(arg_key, meter)?)
        };
        a.finish()?;
        arguments.push(StitchingArgument { ty, name });
    }
    Ok(Stitching { result, arguments })
}

/// `!{!"air.stitching_type", !<descriptor>, <helper> x 4}`, each helper a function or `null`.
fn stitching_type(m: &Module, id: MdId, site: &Site) -> Result<StitchingType, Error> {
    let key = Some(STITCHING_TYPE);
    let mut n = Ops::node(m, id, site.clone())?;
    tag(&mut n, STITCHING_TYPE)?;
    // The MSL type descriptor: a node, not decoded (module documentation).
    n.child(key)?;
    let mut helpers = [None; 4];
    for helper in &mut helpers {
        *helper = match n.next(key)? {
            Tok::Func(f) => Some(f),
            Tok::Null => None,
            _ => return Err(site.err(AbiError::BadValue, key)),
        };
    }
    n.finish()?;
    Ok(StitchingType { helpers })
}

/// The node's leading tag string must be `want`; another is `UnknownKey`, naming it.
fn tag(n: &mut Ops<'_>, want: &'static str) -> Result<(), Error> {
    let s = n.string(Some(want))?;
    if s == want.as_bytes() {
        Ok(())
    } else {
        Err(n.site.unknown(Some(want), saw_str(s)))
    }
}

impl VisibleFunction {
    /// This function as a kernel entry, where its signature is the Metal shader converter's
    /// ray-generation function: `void` of five `constant` pointers (four argument buffers, then
    /// the dispatch argument, `IRDispatchRaysArgument`, which holds the acceleration structure and
    /// the function tables the function traces and calls through) and a `uint3`, the ray's index
    /// in the dispatch grid. The signature alone decides it, never the arguments' names (which are
    /// for diagnostics): no list of the module names the function an entry, so it is compiled as
    /// one only where a compute pipeline asks for it by name. Each pointer is a read
    /// `[[buffer(n)]]` at its own index `n` (0 to 4) and the index is
    /// `[[thread_position_in_grid]]`: a dispatch of the ray grid as a compute grid, one thread per
    /// ray, binds what the converter's dispatch passes. The fifth pointer is declared unused
    /// (`air.arg_unused`) though the body reads it; the entry binds it as used. `None` for any
    /// other visible function.
    pub(crate) fn ray_generation_entry(&self, m: &Module) -> Option<EntryPoint> {
        let f = m.func(self.func)?;
        let Some(Type::Function { ret, params, .. }) = m.types().get(f.ty) else {
            return None;
        };
        if m.types().get(*ret) != Some(&Type::Void) || params.len() != 6 || self.params.len() != 6 {
            return None;
        }
        let constant = |t| {
            matches!(
                m.types().get(t),
                Some(Type::Ptr {
                    space: AddrSpace::Constant
                })
            )
        };
        let (pointers, index) = params.split_at_checked(5)?;
        let uint3 = match index.first().and_then(|t| m.types().get(*t)) {
            Some(Type::Vector { elem, len: 3 }) => m.types().get(*elem) == Some(&Type::Int(32)),
            _ => false,
        };
        if !pointers.iter().all(|t| constant(*t)) || !uint3 {
            return None;
        }
        let mut by_param: Vec<Option<&VisibleParam>> = vec![None; 6];
        for p in &self.params {
            *by_param.get_mut(p.param as usize)? = Some(p);
        }
        let type_name = |p: Option<&VisibleParam>| match p.map(|p| &p.kind) {
            Some(VisibleParamKind::Input { type_name, .. }) => type_name.clone(),
            _ => None,
        };
        let arg_name = |p: Option<&VisibleParam>| match p.map(|p| &p.kind) {
            Some(VisibleParamKind::Input { name, .. }) => name.clone(),
            _ => None,
        };
        let mut out = Vec::with_capacity(6);
        for (param, p) in (0u32..).zip(&by_param) {
            let role = match param {
                0..=4 => ParamRole::Buffer(BufferArg {
                    location: Slot {
                        index: AbiInt::Const(param),
                        count: AbiInt::Const(1),
                    },
                    access: Access::Read,
                    space: AddrSpace::Constant,
                    buffer_size: None,
                    layout: None,
                    raster_order_group: None,
                }),
                _ => ParamRole::Builtin(Builtin::ThreadPositionInGrid),
            };
            out.push(ParamBinding {
                param,
                role,
                unused: false,
                predicate: None,
                ty: ArgTypeInfo {
                    size: None,
                    align: None,
                    name: type_name(*p),
                },
                name: arg_name(*p),
            });
        }
        Some(EntryPoint {
            func: self.func,
            stage: Stage::Kernel {
                max_total_threads: None,
                work_group_size: None,
            },
            params: out,
            outputs: Vec::new(),
            name: self.name.clone(),
            user_annotation: None,
        })
    }
}
