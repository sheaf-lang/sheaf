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

#[cfg(test)]
mod tests {
    use super::{BroadcastError, broadcast_shapes};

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
