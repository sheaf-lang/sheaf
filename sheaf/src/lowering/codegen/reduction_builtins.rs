// Copyright (c) 2025 Damien Boureille
// Licensed under the MIT License.

//! Reduction builtin codegen.

use crate::core::dtype::ElementType;
use crate::lowering::stablehlo::{Register, StableHLOType};
use crate::core::expr::CompiledExpr;
use crate::core::error::{SheafError, SheafResult, SourceLocation};
use super::CodeGenerator;

/// Options of a reduction call, after its operand.
pub(crate) struct ReductionArguments<'e> {
    pub axis: Option<&'e CompiledExpr>,
    pub keepdims: bool,
}

/// Read `:axis value` and `:keepdims`, which may be followed by a boolean.
/// Other keywords, such as a dtype, are skipped.
pub(crate) fn reduction_arguments(options: &[CompiledExpr]) -> ReductionArguments<'_> {
    let mut arguments = ReductionArguments { axis: None, keepdims: false };
    let mut index = 0;
    while index < options.len() {
        match (&options[index], options.get(index + 1)) {
            (CompiledExpr::Keyword(key), Some(axis)) if key == "axis" => {
                arguments.axis = Some(axis);
                index += 2;
            }
            (CompiledExpr::Keyword(key), Some(CompiledExpr::Boolean(keep))) if key == "keepdims" => {
                arguments.keepdims = *keep;
                index += 2;
            }
            (CompiledExpr::Keyword(key), _) if key == "keepdims" => {
                arguments.keepdims = true;
                index += 1;
            }
            _ => index += 1,
        }
    }
    arguments
}

impl<'a> CodeGenerator<'a> {
    pub(super) fn generate_reduction_builtin(
        &mut self,
        name: &str,
        args: &[CompiledExpr],
    ) -> Option<SheafResult<(Register, StableHLOType)>> {
        match name {
            "sum" | "mean" if !args.is_empty() => Some(self.gen_sum_mean(name, args)),
            "product" if !args.is_empty() => Some(self.gen_product(args)),
            "min" | "max"
                if !args.is_empty()
                    && (args.len() == 1
                        || matches!(&args[1], CompiledExpr::Keyword(_))) =>
            {
                Some(self.gen_minmax_reduce(name, args))
            }
            "argmax" | "argmin" if !args.is_empty() => Some(self.gen_argmax_argmin(name, args)),
            "var" if !args.is_empty() => Some(self.gen_var(args)),
            "normalize" if !args.is_empty() => Some(self.gen_normalize(args)),
            _ => None,
        }
    }

    fn gen_sum_mean(
        &mut self,
        name: &str,
        args: &[CompiledExpr],
    ) -> SheafResult<(Register, StableHLOType)> {
        let (operand_reg, operand_ty) = self.generate(&args[0])?;
        let compile_error = |message: String| SheafError::Compile {
            message,
            location: SourceLocation::unknown(),
        };
        let options = reduction_arguments(&args[1..]);
        let axis = match options.axis {
            None => None,
            Some(CompiledExpr::Integer(axis)) => Some(*axis),
            Some(CompiledExpr::Float(axis)) => Some(*axis as i64),
            Some(expr) => {
                let (reg, _) = self.generate(expr)?;
                let axis = self.emitter.known_scalar_value(&reg).ok_or_else(|| {
                    compile_error(format!("{name}: axis must be a constant integer"))
                })?;
                Some(axis as i64)
            }
        };
        crate::core::shape::reduce_shape(operand_ty.shape(), axis, options.keepdims)
            .map_err(|error| compile_error(format!("{name}: {error}")))?;

        let (reg, ty) = match axis {
            Some(ax) => {
                if name == "sum" {
                    self.emitter.emit_reduce_sum(&operand_reg, &operand_ty, ax, options.keepdims)
                } else {
                    self.emitter.emit_reduce_mean(&operand_reg, &operand_ty, ax, options.keepdims)
                }
            }
            None => {
                let ndim = operand_ty.shape().len();
                if ndim == 0 {
                    (operand_reg, operand_ty)
                } else {
                    let mut cur_reg = operand_reg;
                    let mut cur_ty = operand_ty;
                    for _ in (0..ndim).rev() {
                        let (r, t) = if name == "sum" {
                            self.emitter.emit_reduce_sum(&cur_reg, &cur_ty, -1, false)
                        } else {
                            self.emitter.emit_reduce_mean(&cur_reg, &cur_ty, -1, false)
                        };
                        cur_reg = r;
                        cur_ty = t;
                    }
                    (cur_reg, cur_ty)
                }
            }
        };
        Ok((reg, ty))
    }

    fn gen_product(
        &mut self,
        args: &[CompiledExpr],
    ) -> SheafResult<(Register, StableHLOType)> {
        let (operand_reg, operand_ty) = self.generate(&args[0])?;

        let mut axis: Option<i64> = None;
        let mut keepdims = false;
        let mut i = 1;
        while i < args.len() {
            match &args[i] {
                CompiledExpr::Keyword(k) if k == "axis" => {
                    if i + 1 < args.len() {
                        match &args[i + 1] {
                            CompiledExpr::Integer(n) => { axis = Some(*n); i += 2; continue; }
                            CompiledExpr::Float(f) => { axis = Some(*f as i64); i += 2; continue; }
                            _ => {
                                if let Ok((reg, _)) = self.generate(&args[i + 1])
                                    && let Some(v) = self.emitter.known_scalar_value(&reg)
                                {
                                    axis = Some(v as i64); i += 2; continue;
                                }
                            }
                        }
                    }
                    i += 1;
                }
                CompiledExpr::Keyword(k) if k == "keepdims" => {
                    if i + 1 < args.len()
                        && let CompiledExpr::Boolean(b) = &args[i + 1]
                    {
                        keepdims = *b;
                        i += 2;
                        continue;
                    }
                    keepdims = true;
                    i += 1;
                }
                _ => { i += 1; }
            }
        }

        let (reg, ty) = match axis {
            Some(ax) => {
                self.emitter.emit_reduce_product(&operand_reg, &operand_ty, ax, keepdims)
            }
            None => {
                let ndim = operand_ty.shape().len();
                if ndim == 0 {
                    (operand_reg, operand_ty)
                } else {
                    let mut cur_reg = operand_reg;
                    let mut cur_ty = operand_ty;
                    for _ in (0..ndim).rev() {
                        let (r, t) = self.emitter.emit_reduce_product(&cur_reg, &cur_ty, -1, false);
                        cur_reg = r;
                        cur_ty = t;
                    }
                    (cur_reg, cur_ty)
                }
            }
        };
        Ok((reg, ty))
    }

    fn gen_minmax_reduce(
        &mut self,
        name: &str,
        args: &[CompiledExpr],
    ) -> SheafResult<(Register, StableHLOType)> {
        let (operand_reg, operand_ty) = self.generate(&args[0])?;

        let mut axis: Option<i64> = None;
        let mut keepdims = false;
        let mut i = 1;
        while i < args.len() {
            match &args[i] {
                CompiledExpr::Keyword(k) if k == "axis" => {
                    if i + 1 < args.len() {
                        match &args[i + 1] {
                            CompiledExpr::Integer(n) => { axis = Some(*n); i += 2; continue; }
                            CompiledExpr::Float(f) => { axis = Some(*f as i64); i += 2; continue; }
                            _ => {
                                if let Ok((reg, _)) = self.generate(&args[i + 1])
                                    && let Some(v) = self.emitter.known_scalar_value(&reg)
                                {
                                    axis = Some(v as i64); i += 2; continue;
                                }
                            }
                        }
                    }
                    i += 1;
                }
                CompiledExpr::Keyword(k) if k == "keepdims" => {
                    if i + 1 < args.len()
                        && let CompiledExpr::Boolean(b) = &args[i + 1]
                    {
                        keepdims = *b;
                        i += 2;
                        continue;
                    }
                    keepdims = true;
                    i += 1;
                }
                _ => { i += 1; }
            }
        }

        let is_min = name == "min";

        let (reg, ty) = match axis {
            Some(ax) => {
                if is_min {
                    self.emitter.emit_reduce_min(&operand_reg, &operand_ty, ax, keepdims)
                } else {
                    self.emitter.emit_reduce_max(&operand_reg, &operand_ty, ax, keepdims)
                }
            }
            None => {
                let ndim = operand_ty.shape().len();
                if ndim == 0 {
                    (operand_reg, operand_ty)
                } else {
                    let mut cur_reg = operand_reg;
                    let mut cur_ty = operand_ty;
                    for _ in (0..ndim).rev() {
                        let (r, t) = if is_min {
                            self.emitter.emit_reduce_min(&cur_reg, &cur_ty, -1, false)
                        } else {
                            self.emitter.emit_reduce_max(&cur_reg, &cur_ty, -1, false)
                        };
                        cur_reg = r;
                        cur_ty = t;
                    }
                    (cur_reg, cur_ty)
                }
            }
        };
        Ok((reg, ty))
    }

    fn gen_argmax_argmin(
        &mut self,
        name: &str,
        args: &[CompiledExpr],
    ) -> SheafResult<(Register, StableHLOType)> {
        let (operand_reg, operand_ty) = self.generate(&args[0])?;

        let mut axis: i64 = -1;
        let mut i = 1;
        while i + 1 < args.len() {
            if let CompiledExpr::Keyword(k) = &args[i]
                && k == "axis"
                && let CompiledExpr::Integer(n) = &args[i + 1]
            {
                axis = *n;
            }
            i += 2;
        }

        let (reg, ty) = if name == "argmax" {
            self.emitter.emit_argmax(&operand_reg, &operand_ty, axis)
        } else {
            self.emitter.emit_argmin(&operand_reg, &operand_ty, axis)
        };
        Ok((reg, ty))
    }

    fn gen_var(
        &mut self,
        args: &[CompiledExpr],
    ) -> SheafResult<(Register, StableHLOType)> {
        let (operand_reg, operand_ty) = self.generate(&args[0])?;

        let mut axis: Option<i64> = None;
        let mut keepdims = false;
        let mut i = 1;
        while i < args.len() {
            match &args[i] {
                CompiledExpr::Keyword(k) if k == "axis" => {
                    if i + 1 < args.len() {
                        match &args[i + 1] {
                            CompiledExpr::Integer(n) => {
                                axis = Some(*n);
                                i += 2;
                                continue;
                            }
                            CompiledExpr::Float(f) => {
                                axis = Some(*f as i64);
                                i += 2;
                                continue;
                            }
                            _ => {
                                if let Ok((reg, _)) = self.generate(&args[i + 1])
                                    && let Some(v) = self.emitter.known_scalar_value(&reg)
                                {
                                    axis = Some(v as i64);
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                    }
                    i += 1;
                }
                CompiledExpr::Keyword(k) if k == "keepdims" => {
                    if i + 1 < args.len()
                        && let CompiledExpr::Boolean(b) = &args[i + 1]
                    {
                        keepdims = *b;
                        i += 2;
                        continue;
                    }
                    keepdims = true;
                    i += 1;
                }
                _ => { i += 1; }
            }
        }

        let (reg, ty) = match axis {
            Some(ax) => {
                {
                    let (mean_reg, mean_ty) = self.emitter.emit_reduce_mean(&operand_reg, &operand_ty, ax, true);
                    let (diff, diff_ty) = self.emitter.emit_binop("-", &operand_reg, &mean_reg, &operand_ty, &mean_ty);
                    let (sq, sq_ty) = self.emitter.emit_binop("*", &diff, &diff, &diff_ty, &diff_ty);
                    self.emitter.emit_reduce_mean(&sq, &sq_ty, ax, keepdims)
                }
            }
            None => {
                let ndim = operand_ty.shape().len();
                if ndim == 0 {
                    let dtype = operand_ty.element_type().unwrap_or(ElementType::F32);
                    let (reg, _) = self.emitter.emit_typed_scalar_constant(0.0, dtype);
                    (reg, operand_ty)
                } else {
                    let mut cur_reg = operand_reg;
                    let mut cur_ty = operand_ty;
                    for _ in (0..ndim).rev() {
                        let (r, t) = {
                            let (mean_reg, mean_ty) = self.emitter.emit_reduce_mean(&cur_reg, &cur_ty, -1, true);
                            let (diff, diff_ty) = self.emitter.emit_binop("-", &cur_reg, &mean_reg, &cur_ty, &mean_ty);
                            let (sq, sq_ty) = self.emitter.emit_binop("*", &diff, &diff, &diff_ty, &diff_ty);
                            self.emitter.emit_reduce_mean(&sq, &sq_ty, -1, false)
                        };
                        cur_reg = r;
                        cur_ty = t;
                    }
                    (cur_reg, cur_ty)
                }
            }
        };
        Ok((reg, ty))
    }

    fn gen_normalize(
        &mut self,
        args: &[CompiledExpr],
    ) -> SheafResult<(Register, StableHLOType)> {
        let (operand_reg, operand_ty) = self.generate(&args[0])?;

        let mut axis: Option<i64> = None;
        let mut i = 1;
        while i + 1 < args.len() {
            match &args[i] {
                CompiledExpr::Keyword(k) if k == "axis" => {
                    if let CompiledExpr::Integer(n) = &args[i + 1] {
                        axis = Some(*n);
                    }
                    i += 2;
                }
                _ => { i += 1; }
            }
        }

        let ax = axis.unwrap_or(-1);
        let (sum_reg, sum_ty) = self.emitter.emit_reduce_sum(&operand_reg, &operand_ty, ax, true);
        let (reg, ty) = self.emitter.emit_binop("/", &operand_reg, &sum_reg, &operand_ty, &sum_ty);
        Ok((reg, ty))
    }
}
