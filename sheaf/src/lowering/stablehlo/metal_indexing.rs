// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

use super::{Register, StableHLOEmitter, StableHLOType};
use crate::core::dtype::ElementType;

impl StableHLOEmitter {
    pub(super) fn metal_single_slice_axis(
        &self,
        input: &StableHLOType,
        slice: &[i64],
    ) -> Option<usize> {
        if !self.metal_indexing
            || !matches!(input.element_type(), Some(ElementType::F16 | ElementType::F32))
            || input.shape().len() != slice.len()
            || slice.iter().any(|&size| size <= 0)
        {
            return None;
        }
        let mut axis = None;
        for (i, (&extent, &size)) in input.shape().iter().zip(slice).enumerate() {
            if extent != size {
                if axis.is_some() || size != 1 || !(2..=i32::MAX as i64).contains(&extent) {
                    return None;
                }
                axis = Some(i);
            }
        }
        axis
    }

    fn clamp_slice_index(&mut self, start: Register, extent: i64) -> Register {
        let zero = self.emit_constant_i32(0).to_mlir();
        let last = self.emit_constant_i32(extent - 1).to_mlir();
        let start = start.to_mlir();
        let index = self.fresh_register();
        self.body.push(format!(
            "    {} = stablehlo.clamp {zero}, {start}, {last} : tensor<i32>", index.to_mlir(),
        ));
        index
    }

    pub(super) fn emit_slice_select(
        &mut self,
        input: &Register,
        input_ty: &StableHLOType,
        update: &Register,
        update_ty: &StableHLOType,
        axis: usize,
        start: Register,
    ) -> Register {
        let extent = input_ty.shape()[axis];
        let line_ty = StableHLOType::i32_tensor(vec![extent]);
        let mask_ty = StableHLOType::i1_tensor(vec![extent]);
        let pred_ty = StableHLOType::i1_tensor(input_ty.shape().to_vec());
        let index = self.clamp_slice_index(start, extent);
        let index_line = self.emit_broadcast(&index, &StableHLOType::i32_tensor(vec![]), &line_ty);
        let iota = self.fresh_register();
        let mask = self.fresh_register();
        let predicate = self.fresh_register();
        let line = line_ty.to_mlir();
        let mask_type = mask_ty.to_mlir();
        let pred_type = pred_ty.to_mlir();
        self.body.push(format!("    {} = stablehlo.iota dim = 0 : {line}", iota.to_mlir()));
        self.body.push(format!(
            "    {} = stablehlo.compare EQ, {}, {}, SIGNED : ({line}, {line}) -> {mask_type}",
            mask.to_mlir(), iota.to_mlir(), index_line.to_mlir(),
        ));
        self.body.push(format!(
            "    {} = stablehlo.broadcast_in_dim {}, dims = [{axis}] : ({mask_type}) -> {pred_type}",
            predicate.to_mlir(), mask.to_mlir(),
        ));
        let update = self.emit_broadcast(update, update_ty, input_ty);
        let result = self.fresh_register();
        // A single dispatch can write the result without first copying the input.
        self.body.push(format!(
            "    {} = stablehlo.select {}, {}, {} : {pred_type}, {}",
            result.to_mlir(), predicate.to_mlir(), update.to_mlir(), input.to_mlir(), input_ty.to_mlir(),
        ));
        result
    }
}
