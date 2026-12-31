// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

//! Shape operations

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BroadcastError<Dimension> {
    pub axis_from_right: usize,
    pub lhs: Dimension,
    pub rhs: Dimension,
}

pub fn broadcast_shapes<Dimension>(
    lhs: &[Dimension],
    rhs: &[Dimension],
) -> Result<Vec<Dimension>, BroadcastError<Dimension>>
where
    Dimension: Copy + Eq + From<u8>,
{
    let one = Dimension::from(1);
    let rank = lhs.len().max(rhs.len());
    let mut reversed = Vec::with_capacity(rank);

    for axis_from_right in 0..rank {
        let lhs_dim = lhs
            .len()
            .checked_sub(axis_from_right + 1)
            .map(|index| lhs[index])
            .unwrap_or(one);
        let rhs_dim = rhs
            .len()
            .checked_sub(axis_from_right + 1)
            .map(|index| rhs[index])
            .unwrap_or(one);

        let result = if lhs_dim == rhs_dim || rhs_dim == one {
            lhs_dim
        } else if lhs_dim == one {
            rhs_dim
        } else {
            return Err(BroadcastError {
                axis_from_right,
                lhs: lhs_dim,
                rhs: rhs_dim,
            });
        };
        reversed.push(result);
    }

    reversed.reverse();
    Ok(reversed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SumToShapeError<Dimension> {
    Rank { source: usize, target: usize },
    Dimension { axis_from_right: usize, source: Dimension, target: Dimension },
}

/// Validate a broadcast adjoint contraction and return axes in the source shape.
pub fn sum_to_shape_axes<Dimension>(
    source: &[Dimension],
    target: &[Dimension],
) -> Result<Vec<usize>, SumToShapeError<Dimension>>
where
    Dimension: Copy + Eq + From<u8>,
{
    if target.len() > source.len() {
        return Err(SumToShapeError::Rank { source: source.len(), target: target.len() });
    }
    let rank = source.len();
    let extra = rank - target.len();
    let mut axes: Vec<_> = (0..extra).collect();
    for (index, (&source, &target)) in source[extra..].iter().zip(target).enumerate() {
        if source == target {
            continue;
        }
        if target != Dimension::from(1) {
            return Err(SumToShapeError::Dimension {
                axis_from_right: rank - 1 - extra - index,
                source,
                target,
            });
        }
        axes.push(extra + index);
    }
    Ok(axes)
}

/// Index of `axis` in a shape of rank `rank`. A negative axis counts from
/// the last dimension.
pub fn normalize_axis(axis: i64, rank: usize) -> Option<usize> {
    let rank = i64::try_from(rank).ok()?;
    let axis = if axis < 0 { axis.checked_add(rank)? } else { axis };
    (0..rank).contains(&axis).then_some(axis as usize)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceError {
    pub axis: i64,
    pub rank: usize,
}

impl std::fmt::Display for ReduceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "axis {} is out of bounds for rank {}", self.axis, self.rank)
    }
}

/// Return the shape of a reduction along `axis`, or along every axis when
/// `axis` is None. A full reduction gives a scalar even with `keepdims`.
///
/// A scalar is returned unchanged whatever the axis, as codegen does.
pub fn reduce_shape(
    input: &[i64],
    axis: Option<i64>,
    keepdims: bool,
) -> Result<Vec<i64>, ReduceError> {
    let Some(axis) = axis.filter(|_| !input.is_empty()) else {
        return Ok(Vec::new());
    };
    let index = normalize_axis(axis, input.len()).ok_or(ReduceError { axis, rank: input.len() })?;
    let mut shape = input.to_vec();
    if keepdims {
        shape[index] = 1;
    } else {
        shape.remove(index);
    }
    Ok(shape)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeError {
    NegativeLength(i64),
    Empty { start: i64, end: i64 },
    Overflow,
}

impl std::fmt::Display for RangeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NegativeLength(length) => {
                write!(f, "range: length {length} must not be negative")
            }
            Self::Empty { start, end } => {
                write!(f, "range: end ({end}) must be greater than start ({start})")
            }
            Self::Overflow => write!(f, "range: length overflows"),
        }
    }
}

/// Return the shape of `(arange end)` when `start` is None, or of
/// `(arange start end)`.
///
/// Unlike the interpreter, which returns an empty tensor, codegen rejects
/// a negative length and a two argument range that does not increase.
pub fn arange_shape(start: Option<i64>, end: i64) -> Result<Vec<i64>, RangeError> {
    match start {
        None if end < 0 => Err(RangeError::NegativeLength(end)),
        None => Ok(vec![end]),
        Some(start) => match end.checked_sub(start).ok_or(RangeError::Overflow)? {
            length if length > 0 => Ok(vec![length]),
            _ => Err(RangeError::Empty { start, end }),
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConcatError {
    NoOperands,
    AxisOutOfBounds { axis: i64, rank: usize },
    RankMismatch,
    DimensionMismatch,
    InvalidDimension,
    Overflow,
}

impl std::fmt::Display for ConcatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoOperands => write!(f, "concat expects at least one tensor"),
            Self::AxisOutOfBounds { axis, rank } => {
                write!(f, "concat: axis {axis} is out of bounds for rank {rank}")
            }
            Self::RankMismatch => write!(f, "concat: all tensors must have the same rank"),
            Self::DimensionMismatch => {
                write!(f, "concat: non-concatenated dimensions must match")
            }
            Self::InvalidDimension => write!(f, "concat: dimensions must be non-negative"),
            Self::Overflow => write!(f, "concat: result dimension overflows"),
        }
    }
}

/// Return the normalized axis and the result shape of a concatenation.
///
/// `axis` may be negative and counts from the last dimension. All operands
/// must have the same rank and agree on every dimension except `axis`.
pub fn concat_shape(operands: &[&[i64]], axis: i64) -> Result<(usize, Vec<i64>), ConcatError> {
    let first = operands.first().ok_or(ConcatError::NoOperands)?;
    let rank = first.len();
    let axis_index = normalize_axis(axis, rank).ok_or(ConcatError::AxisOutOfBounds { axis, rank })?;
    let mut shape = first.to_vec();
    shape[axis_index] = 0;
    for operand in operands {
        if operand.len() != rank {
            return Err(ConcatError::RankMismatch);
        }
        if operand.iter().any(|&dimension| dimension < 0) {
            return Err(ConcatError::InvalidDimension);
        }
        if operand.iter().zip(first.iter()).enumerate()
            .any(|(index, (actual, expected))| index != axis_index && actual != expected)
        {
            return Err(ConcatError::DimensionMismatch);
        }
        shape[axis_index] = shape[axis_index]
            .checked_add(operand[axis_index])
            .ok_or(ConcatError::Overflow)?;
    }
    Ok((axis_index, shape))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReshapeError {
    InvalidDimension(i64),
    MultipleInferred,
    AmbiguousInferred,
    ElementCountMismatch { elements: i64, target: Vec<i64> },
    Overflow,
}

impl std::fmt::Display for ReshapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDimension(dimension) => {
                write!(f, "reshape: invalid dimension {dimension}, only -1 may be negative")
            }
            Self::MultipleInferred => write!(f, "reshape: only one dimension can be -1"),
            Self::AmbiguousInferred => {
                write!(f, "reshape: -1 cannot be inferred when another dimension is 0")
            }
            Self::ElementCountMismatch { elements, target } => {
                write!(f, "reshape: cannot reshape {elements} elements into shape {target:?}")
            }
            Self::Overflow => write!(f, "reshape: number of elements overflows"),
        }
    }
}

/// Check a reshape target on its own and return the position of its -1, if any.
///
/// With a -1, the other dimensions must be non-zero, otherwise any size
/// would fit an empty tensor.
pub fn reshape_target(target: &[i64]) -> Result<Option<usize>, ReshapeError> {
    let mut inferred = None;
    for (index, &dimension) in target.iter().enumerate() {
        if dimension == -1 {
            if inferred.replace(index).is_some() {
                return Err(ReshapeError::MultipleInferred);
            }
        } else if dimension < 0 {
            return Err(ReshapeError::InvalidDimension(dimension));
        }
    }
    let known = target
        .iter()
        .filter(|&&dimension| dimension != -1)
        .try_fold(1i64, |count, &dimension| count.checked_mul(dimension).ok_or(ReshapeError::Overflow))?;
    if inferred.is_some() && known == 0 {
        return Err(ReshapeError::AmbiguousInferred);
    }
    Ok(inferred)
}

/// Return the shape produced by reshaping a tensor of shape `input` to `target`.
///
/// A single -1 in `target` takes the size that keeps the number of elements.
pub fn reshape_shape(input: &[i64], target: &[i64]) -> Result<Vec<i64>, ReshapeError> {
    let inferred = reshape_target(target)?;
    let elements = input.iter().try_fold(1i64, |count, &dimension| {
        if dimension < 0 {
            return Err(ReshapeError::InvalidDimension(dimension));
        }
        count.checked_mul(dimension).ok_or(ReshapeError::Overflow)
    })?;
    let mismatch = || ReshapeError::ElementCountMismatch { elements, target: target.to_vec() };
    // reshape_target already checked that this product does not overflow.
    let known: i64 = target.iter().filter(|&&dimension| dimension != -1).product();
    let mut shape = target.to_vec();
    match inferred {
        Some(index) if elements % known == 0 => shape[index] = elements / known,
        Some(_) => return Err(mismatch()),
        None if known != elements => return Err(mismatch()),
        None => {}
    }
    Ok(shape)
}

#[cfg(test)]
mod tests {
    use super::{BroadcastError, broadcast_shapes};

    #[test]
    fn concat_sums_the_axis_and_keeps_other_dimensions() {
        use super::concat_shape;
        assert_eq!(concat_shape(&[&[2, 2, 4], &[2, 2, 4]], -1), Ok((2, vec![2, 2, 8])));
        assert_eq!(concat_shape(&[&[2, 3], &[5, 3], &[1, 3]], 0), Ok((0, vec![8, 3])));
        assert_eq!(concat_shape(&[&[2, 1, 4], &[2, 3, 4]], -2), Ok((1, vec![2, 4, 4])));
        assert_eq!(concat_shape(&[&[3]], 0), Ok((0, vec![3])));
        assert_eq!(concat_shape(&[&[0, 2], &[4, 2]], 0), Ok((0, vec![4, 2])));
    }

    #[test]
    fn concat_rejects_invalid_operands() {
        use super::{ConcatError, concat_shape};
        let out_of_bounds = |axis, rank| Err(ConcatError::AxisOutOfBounds { axis, rank });
        assert_eq!(concat_shape(&[], 0), Err(ConcatError::NoOperands));
        assert_eq!(concat_shape(&[&[], &[]], 0), out_of_bounds(0, 0));
        assert_eq!(concat_shape(&[&[2, 3]], 2), out_of_bounds(2, 2));
        assert_eq!(concat_shape(&[&[2, 3]], -3), out_of_bounds(-3, 2));
        assert_eq!(concat_shape(&[&[2, 3]], i64::MIN), out_of_bounds(i64::MIN, 2));
        assert_eq!(concat_shape(&[&[2, 3], &[2, 3, 1]], 0), Err(ConcatError::RankMismatch));
        assert_eq!(concat_shape(&[&[2, 3], &[3, 3]], 1), Err(ConcatError::DimensionMismatch));
        assert_eq!(concat_shape(&[&[2, -1], &[2, 3]], 0), Err(ConcatError::InvalidDimension));
        assert_eq!(concat_shape(&[&[-1, 3], &[2, 3]], 0), Err(ConcatError::InvalidDimension));
        assert_eq!(concat_shape(&[&[i64::MAX], &[1]], 0), Err(ConcatError::Overflow));
    }

    #[test]
    fn reduce_removes_or_keeps_one_axis() {
        use super::{ReduceError, reduce_shape};
        assert_eq!(reduce_shape(&[2, 3, 4], None, false), Ok(vec![]));
        assert_eq!(reduce_shape(&[2, 3, 4], None, true), Ok(vec![]));
        assert_eq!(reduce_shape(&[2, 3, 4], Some(1), false), Ok(vec![2, 4]));
        assert_eq!(reduce_shape(&[2, 3, 4], Some(-1), true), Ok(vec![2, 3, 1]));
        assert_eq!(reduce_shape(&[2, 3, 4], Some(-3), false), Ok(vec![3, 4]));
        assert_eq!(reduce_shape(&[5], Some(0), false), Ok(vec![]));
        assert_eq!(reduce_shape(&[0, 3], Some(0), false), Ok(vec![3]));
        assert_eq!(reduce_shape(&[0, 3], Some(1), true), Ok(vec![0, 1]));
        assert_eq!(reduce_shape(&[], Some(4), true), Ok(vec![]));
        assert_eq!(reduce_shape(&[2, 3], Some(2), false), Err(ReduceError { axis: 2, rank: 2 }));
        assert_eq!(reduce_shape(&[2, 3], Some(-3), true), Err(ReduceError { axis: -3, rank: 2 }));
        let lowest = ReduceError { axis: i64::MIN, rank: 2 };
        assert_eq!(reduce_shape(&[2, 3], Some(i64::MIN), false), Err(lowest));
    }

    #[test]
    fn arange_length_follows_codegen() {
        use super::{RangeError, arange_shape};
        assert_eq!(arange_shape(None, 4), Ok(vec![4]));
        assert_eq!(arange_shape(None, 0), Ok(vec![0]));
        assert_eq!(arange_shape(Some(2), 6), Ok(vec![4]));
        assert_eq!(arange_shape(Some(-3), 2), Ok(vec![5]));
        assert_eq!(arange_shape(Some(-5), -2), Ok(vec![3]));
        assert_eq!(arange_shape(None, -2), Err(RangeError::NegativeLength(-2)));
        assert_eq!(arange_shape(Some(3), 3), Err(RangeError::Empty { start: 3, end: 3 }));
        assert_eq!(arange_shape(Some(3), 1), Err(RangeError::Empty { start: 3, end: 1 }));
        assert_eq!(arange_shape(Some(i64::MIN), i64::MAX), Err(RangeError::Overflow));
        assert_eq!(arange_shape(Some(i64::MAX), i64::MIN), Err(RangeError::Overflow));
    }

    #[test]
    fn reshape_infers_one_dimension() {
        use super::{ReshapeError, reshape_shape, reshape_target};
        assert_eq!(reshape_shape(&[2, 3, 4], &[-1, 4]), Ok(vec![6, 4]));
        assert_eq!(reshape_shape(&[2, 3, 4], &[4, 6]), Ok(vec![4, 6]));
        assert_eq!(reshape_shape(&[3, 2], &[3, 1, -1]), Ok(vec![3, 1, 2]));
        assert_eq!(reshape_shape(&[], &[1, 1]), Ok(vec![1, 1]));
        assert_eq!(reshape_shape(&[], &[-1]), Ok(vec![1]));
        assert_eq!(reshape_shape(&[1, 1], &[]), Ok(vec![]));
        assert_eq!(reshape_shape(&[0, 4], &[-1, 2]), Ok(vec![0, 2]));
        assert_eq!(reshape_shape(&[0, 4], &[2, 0, 3]), Ok(vec![2, 0, 3]));
        assert_eq!(reshape_target(&[2, -1]), Ok(Some(1)));
        assert_eq!(reshape_target(&[2, 0]), Ok(None));

        let mismatch = |elements, target: &[i64]| Err(ReshapeError::ElementCountMismatch {
            elements, target: target.to_vec(),
        });
        assert_eq!(reshape_shape(&[2, 3, 4], &[-1, 5]), mismatch(24, &[-1, 5]));
        assert_eq!(reshape_shape(&[2, 3, 4], &[5, 5]), mismatch(24, &[5, 5]));
        assert_eq!(reshape_shape(&[0, 4], &[1]), mismatch(0, &[1]));
        assert_eq!(reshape_shape(&[1], &[-1, -1]), Err(ReshapeError::MultipleInferred));
        assert_eq!(reshape_shape(&[6], &[-2, 3]), Err(ReshapeError::InvalidDimension(-2)));
        assert_eq!(reshape_shape(&[0, 4], &[0, -1]), Err(ReshapeError::AmbiguousInferred));
        assert_eq!(reshape_shape(&[6], &[-1, 0]), Err(ReshapeError::AmbiguousInferred));
        assert_eq!(reshape_shape(&[-1, 4], &[4, -1]), Err(ReshapeError::InvalidDimension(-1)));
        assert_eq!(reshape_shape(&[1], &[i64::MAX, 2, 0]), Err(ReshapeError::Overflow));
        assert_eq!(reshape_shape(&[i64::MAX, 2], &[-1]), Err(ReshapeError::Overflow));
        assert_eq!(reshape_shape(&[1], &[i64::MAX, 2, -1]), Err(ReshapeError::Overflow));
    }

    #[test]
    fn adjoint_contraction_requires_a_broadcast_suffix() {
        use super::sum_to_shape_axes;
        assert_eq!(sum_to_shape_axes(&[2usize, 3, 4], &[1, 4]), Ok(vec![0, 1]));
        assert_eq!(sum_to_shape_axes(&[2usize, 3], &[]), Ok(vec![0, 1]));
        assert_eq!(sum_to_shape_axes(&[2usize, 1], &[2]), Err(super::SumToShapeError::Dimension {
            axis_from_right: 0, source: 1, target: 2,
        }));
        assert!(sum_to_shape_axes(&[2usize], &[1, 2]).is_err());
        assert_eq!(sum_to_shape_axes(&[0usize, 3], &[1, 3]), Ok(vec![0]));
    }

    #[test]
    fn broadcasts_trailing_dimensions() {
        assert_eq!(broadcast_shapes(&[2i64, 1], &[1, 3]), Ok(vec![2, 3]));
        assert_eq!(broadcast_shapes(&[] as &[usize], &[2, 3]), Ok(vec![2, 3]));
        assert_eq!(broadcast_shapes(&[4usize], &[2, 3, 4]), Ok(vec![2, 3, 4]));
    }

    #[test]
    fn reports_the_first_incompatible_trailing_axis() {
        assert_eq!(
            broadcast_shapes(&[2i64, 3], &[2, 4]),
            Err(BroadcastError {
                axis_from_right: 0,
                lhs: 3,
                rhs: 4,
            }),
        );
    }
}
