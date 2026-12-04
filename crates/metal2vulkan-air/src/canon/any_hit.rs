//! The any-hit functions an intersection function table can hold.
//!
//! The Metal shader converter's any-hit function is a visible function that returns
//! `{i1, i1}`: whether the candidate is accepted and whether the search continues, in an order no
//! documentation or measurement of the converter's runtime has settled (`docs/RAY-TRACING-
//! PIPELINE.md`). Two results mean the same under either order:
//!
//! - `{true, true}`: accept the candidate and keep searching ([`AnyHit::accept`]);
//! - `{false, false}`, or `zeroinitializer`: reject it and end the search ([`AnyHit::end`]).
//!
//! A function whose whole body is `ret` of one of those constants is classified by its table
//! handle word, which an intersection function table's entry holds. Any other function of that
//! return type (another constant, or a computed result) is [`AnyHit::unknown`]: an intersect call
//! through a table refuses it, naming the unknown order, rather than guessing one.

use std::collections::BTreeSet;

use crate::error::DiagName;
use crate::ir::{Const, Constant, InstKind, ModuleParts, Type, Value};

use super::link::Candidate;

/// The any-hit functions of a stage's table candidates, by handle word.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AnyHit {
    /// The words of the functions that return the constant `{true, true}`.
    pub accept: BTreeSet<u32>,
    /// The words of the functions that return the constant `{false, false}`.
    pub end: BTreeSet<u32>,
    /// The first function of the any-hit return type whose result is neither: its name.
    pub unknown: Option<DiagName>,
}

/// The constant result of a two-`i1` struct, if `c` is one: `(first, second)`.
fn pair(parts: &ModuleParts, c: &Constant) -> Option<(bool, bool)> {
    match &c.value {
        Const::Null => Some((false, false)),
        Const::Aggregate(fields) => {
            let [a, b] = fields.as_ref() else {
                return None;
            };
            let bit = |id| match parts.consts.get(id).map(|k| &k.value) {
                Some(Const::Int(v)) => Some(*v & 1 != 0),
                Some(Const::Null) => Some(false),
                _ => None,
            };
            Some((bit(*a)?, bit(*b)?))
        }
        _ => None,
    }
}

/// Whether type `ty` is `{i1, i1}`.
fn any_hit_type(parts: &ModuleParts, ty: crate::ir::TypeId) -> bool {
    match parts.types.get(ty) {
        Some(Type::Struct { fields, .. }) => {
            fields.len() == 2
                && fields
                    .iter()
                    .all(|f| parts.types.get(*f) == Some(&Type::Int(1)))
        }
        _ => false,
    }
}

/// Classify the imported table candidates of `parts` ([`AnyHit`]).
pub(super) fn classify(parts: &ModuleParts, candidates: &[Candidate]) -> AnyHit {
    let mut out = AnyHit::default();
    for c in candidates {
        let Ok(func) = c.def else { continue };
        let Some(f) = parts.funcs.get(func) else {
            continue;
        };
        let Some(Type::Function { ret, .. }) = parts.types.get(f.ty) else {
            continue;
        };
        if !any_hit_type(parts, *ret) {
            continue;
        }
        let result = f.body.as_ref().and_then(|body| {
            let [(_, block)] = body.blocks.iter().collect::<Vec<_>>()[..] else {
                return None;
            };
            if block.len() != 1 {
                return None;
            }
            match body.insts.get(block.start).map(|i| &i.kind) {
                Some(InstKind::Ret(Some(Value::Const(k)))) => pair(parts, parts.consts.get(*k)?),
                _ => None,
            }
        });
        match result {
            Some((true, true)) => {
                out.accept.insert(c.word);
            }
            Some((false, false)) => {
                out.end.insert(c.word);
            }
            _ => {
                if out.unknown.is_none() {
                    out.unknown = Some(DiagName::new(String::from_utf8_lossy(&c.name)));
                }
            }
        }
    }
    out
}
