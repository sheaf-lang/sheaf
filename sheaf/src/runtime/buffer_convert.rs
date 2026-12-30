#![allow(dead_code)]

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Arc;

use crate::core::error::SheafError;
use crate::interpreter::value::{Dtype, Value};
use crate::runtime::iree_ffi::*;
use ndarray::ArrayD;

use super::device_buffer::{libc_stderr, DeviceBufferInner, IreeDeviceHandle};
use super::iree_session::IreeSession;

/// Allocation parameters of the tensors uploaded to a device opened with
/// IREE driver `driver`. These buffers are filled and read back through
/// queue transfers and are never mapped by Sheaf.
///
/// CUDA serves DEVICE_LOCAL | HOST_VISIBLE with managed memory, and
/// allocating then prefetching a multi-gigabyte managed buffer can stall
/// indefinitely, so CUDA asks for DEVICE_LOCAL alone. The other drivers keep
/// host visibility: on Apple Silicon, Metal then gives shared storage, which
/// the host fills directly instead of through a staging buffer.
pub(super) fn upload_buffer_params(driver: &str) -> iree_hal_buffer_params_t {
    let type_ = match driver {
        "cuda" => IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
        _ => IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL | IREE_HAL_MEMORY_TYPE_HOST_VISIBLE,
    };
    iree_hal_buffer_params_t {
        usage: IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_DISPATCH_STORAGE,
        access: IREE_HAL_MEMORY_ACCESS_ALL,
        type_,
        queue_affinity: IREE_HAL_QUEUE_AFFINITY_ANY,
        min_alignment: 0,
    }
}

/// Allocates a device buffer view holding a copy of `bytes`.
unsafe fn allocate_buffer_view(
    device: *mut iree_hal_device_t,
    allocator: *mut iree_hal_allocator_t,
    params: iree_hal_buffer_params_t,
    shape: &[iree_hal_dim_t],
    element_type: iree_hal_element_type_t,
    bytes: &[u8],
) -> Result<*mut iree_hal_buffer_view_t, SheafError> {
    let span = iree_const_byte_span_t {
        data: bytes.as_ptr(),
        data_length: bytes.len(),
    };
    let mut bv: *mut iree_hal_buffer_view_t = std::ptr::null_mut();
    let status = unsafe {
        iree_hal_buffer_view_allocate_buffer_copy(
            device,
            allocator,
            shape.len(),
            shape.as_ptr(),
            element_type,
            IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
            params,
            span,
            &mut bv,
        )
    };
    if !iree_status_is_ok(status) || bv.is_null() {
        return Err(iree_err("failed to allocate IREE buffer view"));
    }
    Ok(bv)
}

/// Largest single device to host copy. Reading a buffer the host cannot map
/// goes through a staging buffer as large as the copy, pinned host memory
/// on CUDA, so large tensors are read in pieces of this size.
const READ_CHUNK_BYTES: usize = 4 << 20;

/// Copies `size_of_val(out)` bytes of `buffer`, from byte `start`, into `out`.
pub(super) unsafe fn read_device_buffer<T: Copy>(
    device: *mut iree_hal_device_t,
    buffer: *mut iree_hal_buffer_t,
    start: u64,
    out: &mut [T],
    what: &str,
) -> Result<(), SheafError> {
    #[cfg(test)]
    tests::DEVICE_READS.with(|count| count.set(count.get() + 1));
    let base = out.as_mut_ptr().cast::<u8>();
    let length = std::mem::size_of_val(out);
    let mut offset = 0;
    while offset < length {
        let size = READ_CHUNK_BYTES.min(length - offset);
        let status = unsafe {
            iree_hal_device_transfer_d2h(
                device,
                buffer,
                start + offset as u64,
                base.add(offset).cast::<c_void>(),
                size as u64,
                0,
                iree_timeout_t::infinite(),
            )
        };
        if !iree_status_is_ok(status) {
            unsafe {
                iree_status_fprint(libc_stderr(), status);
                iree_status_free(status);
            }
            return Err(iree_err(&format!("d2h transfer failed ({what})")));
        }
        offset += size;
    }
    Ok(())
}

/// A 16-bit device tensor filled in order by `write`, so that a tensor can
/// be uploaded from a file in bounded chunks. Every supported target is
/// little-endian, so little-endian bits are copied as they are.
pub struct HalfTensorUpload {
    bv: *mut iree_hal_buffer_view_t,
    device: Arc<IreeDeviceHandle>,
    shape: Vec<usize>,
    dtype: Dtype,
    written: u64,
    size: u64,
}

impl HalfTensorUpload {
    /// Allocates an uninitialized f16 or bf16 tensor of `shape` on the device.
    pub fn new(session: &IreeSession, shape: &[usize], dtype: Dtype) -> Result<Self, SheafError> {
        let element_type = match dtype {
            Dtype::F16 => IREE_HAL_ELEMENT_TYPE_FLOAT_16,
            Dtype::BF16 => IREE_HAL_ELEMENT_TYPE_BFLOAT_16,
            other => return Err(iree_err(&format!("cannot upload {other} as a 16-bit tensor"))),
        };
        let dims: Vec<iree_hal_dim_t> = shape.iter().map(|&d| d as iree_hal_dim_t).collect();
        let device = Arc::clone(session.device_handle());
        let bv = unsafe {
            allocate_buffer_view(
                device.device,
                session.device_allocator_ptr(),
                session.upload_buffer_params(),
                &dims,
                element_type,
                &[],
            )?
        };
        Ok(Self {
            bv,
            device,
            shape: shape.to_vec(),
            dtype,
            written: 0,
            size: shape.iter().product::<usize>() as u64 * 2,
        })
    }

    /// Copies the next `bytes` of the tensor to the device.
    pub fn write(&mut self, bytes: &[u8]) -> Result<(), SheafError> {
        let length = bytes.len() as u64;
        if self.written + length > self.size {
            return Err(iree_err(&format!("{} bytes overflow a {} tensor of shape {:?}", self.written + length, self.dtype, self.shape)));
        }
        let status = unsafe {
            iree_hal_device_transfer_h2d(
                self.device.device,
                bytes.as_ptr() as *const c_void,
                iree_hal_buffer_view_buffer(self.bv),
                self.written,
                length,
                0,
                iree_timeout_t::infinite(),
            )
        };
        if !iree_status_is_ok(status) {
            unsafe { iree_status_free(status) };
            return Err(iree_err("h2d transfer failed"));
        }
        self.written += length;
        Ok(())
    }

    /// Returns the tensor once every byte has been written.
    pub fn finish(mut self) -> Result<Value, SheafError> {
        if self.written != self.size {
            return Err(iree_err(&format!(
                "{} of {} bytes written to a {} tensor of shape {:?}", self.written, self.size, self.dtype, self.shape,
            )));
        }
        let bv = std::mem::replace(&mut self.bv, std::ptr::null_mut());
        let shape = std::mem::take(&mut self.shape);
        Ok(Value::DeviceBuffer(Arc::new(DeviceBufferInner::new(bv, Arc::clone(&self.device), shape, self.dtype))))
    }
}

impl Drop for HalfTensorUpload {
    fn drop(&mut self) {
        if !self.bv.is_null() {
            unsafe { iree_hal_buffer_view_release(self.bv) };
        }
    }
}

pub(super) unsafe fn value_to_buffer_view(
    device: *mut iree_hal_device_t,
    allocator: *mut iree_hal_allocator_t,
    params: iree_hal_buffer_params_t,
    val: &Value,
) -> Result<*mut iree_hal_buffer_view_t, SheafError> {
    unsafe {
        match val {
            Value::Tensor { data, dtype } => {
                let shape: Vec<iree_hal_dim_t> =
                    data.shape().iter().map(|&d| d as iree_hal_dim_t).collect();

                let f32_slice = data
                    .as_slice()
                    .ok_or_else(|| iree_err("cannot convert non-contiguous tensor to IREE buffer"))?;
                let (byte_data, element_type) = match dtype {
                    Dtype::F16 => {
                        let bytes: Vec<u8> = f32_slice
                            .iter()
                            .flat_map(|f| crate::core::dtype::f32_to_f16_bits(*f).to_ne_bytes())
                            .collect();
                        (bytes, IREE_HAL_ELEMENT_TYPE_FLOAT_16)
                    }
                    Dtype::BF16 => {
                        let bytes: Vec<u8> = f32_slice
                            .iter()
                            .flat_map(|f| crate::core::dtype::f32_to_bf16_bits(*f).to_ne_bytes())
                            .collect();
                        (bytes, IREE_HAL_ELEMENT_TYPE_BFLOAT_16)
                    }
                    _ => {
                        let bytes: Vec<u8> = f32_slice
                            .iter()
                            .flat_map(|f| f.to_ne_bytes())
                            .collect();
                        (bytes, IREE_HAL_ELEMENT_TYPE_FLOAT_32)
                    }
                };

                allocate_buffer_view(device, allocator, params, &shape, element_type, &byte_data)
            }
            Value::Float(f) => {
                let tensor = Value::Tensor {
                    data: Arc::new(ArrayD::from_elem(vec![], *f)),
                    dtype: Dtype::F32,
                };
                value_to_buffer_view(device, allocator, params, &tensor)
            }
            Value::Int(n) => {
                let tensor = Value::Tensor {
                    data: Arc::new(ArrayD::from_elem(vec![], *n as f32)),
                    dtype: Dtype::F32,
                };
                value_to_buffer_view(device, allocator, params, &tensor)
            }
            Value::Bool(b) => {
                let tensor = Value::Tensor {
                    data: Arc::new(ArrayD::from_elem(vec![], if *b { 1.0f32 } else { 0.0f32 })),
                    dtype: Dtype::F32,
                };
                value_to_buffer_view(device, allocator, params, &tensor)
            }
            Value::List(values) if val.numeric_list_elements().is_some() => {
                let values: Result<Vec<f32>, _> = values.iter()
                    .map(|value| value.to_f32().ok_or_else(|| iree_err("invalid numeric list element")))
                    .collect();
                let values = values?;
                let tensor = Value::tensor_f32(ArrayD::from_shape_vec(vec![values.len()], values)
                    .map_err(|error| iree_err(&format!("numeric list shape: {error}")))?);
                value_to_buffer_view(device, allocator, params, &tensor)
            }
            Value::DeviceBuffer(db) => {
                // Return a retained reference.
                iree_hal_buffer_view_retain(db.buffer_view());
                Ok(db.buffer_view())
            }
            _ => Err(iree_err(&format!(
                "cannot convert {} to tensor buffer",
                val.type_name()
            ))),
        }
    }
}

pub(super) unsafe fn buffer_view_to_value(
    device: *mut iree_hal_device_t,
    bv: *mut iree_hal_buffer_view_t,
) -> Result<Value, SheafError> {
    unsafe {
        let rank = iree_hal_buffer_view_shape_rank(bv);
        let shape: Vec<usize> = (0..rank)
            .map(|i| iree_hal_buffer_view_shape_dim(bv, i) as usize)
            .collect();
        let elem_type = iree_hal_buffer_view_element_type(bv);
        let n_elems: usize = shape.iter().product::<usize>().max(1);

        let buf = iree_hal_buffer_view_buffer(bv);

        let (f32_data, dtype) = if elem_type == IREE_HAL_ELEMENT_TYPE_FLOAT_32 {
            let mut f32_buf: Vec<f32> = vec![0.0; n_elems];
            read_device_buffer(device, buf, 0, &mut f32_buf, "f32")?;
            (f32_buf, Dtype::F32)
        } else if elem_type == IREE_HAL_ELEMENT_TYPE_FLOAT_16 {
            let mut raw: Vec<u16> = vec![0; n_elems];
            read_device_buffer(device, buf, 0, &mut raw, "f16")?;
            (raw.iter().map(|&bits| crate::core::dtype::f16_bits_to_f32(bits)).collect(), Dtype::F16)
        } else if elem_type == IREE_HAL_ELEMENT_TYPE_BFLOAT_16 {
            let mut raw: Vec<u16> = vec![0; n_elems];
            read_device_buffer(device, buf, 0, &mut raw, "bf16")?;
            let f32_buf: Vec<f32> = raw.iter()
                .map(|&bits| crate::core::dtype::bf16_bits_to_f32(bits))
                .collect();
            (f32_buf, Dtype::BF16)
        } else if elem_type == IREE_HAL_ELEMENT_TYPE_INT_32 {
            let mut i32_buf: Vec<i32> = vec![0; n_elems];
            read_device_buffer(device, buf, 0, &mut i32_buf, "i32")?;
            (i32_buf.iter().map(|&x| x as f32).collect::<Vec<f32>>(), Dtype::I32)
        } else {
            return Err(iree_err(&format!(
                "unsupported tensor element type: 0x{:08x}",
                elem_type
            )));
        };

        let data = ArrayD::from_shape_vec(shape, f32_data)
            .map_err(|e| iree_err(&format!("shape mismatch: {}", e)))?;

        Ok(Value::Tensor {
            data: Arc::new(data),
            dtype,
        })
    }
}

pub(super) fn flatten_values(inputs: &[Value]) -> Result<Vec<&Value>, SheafError> {
    let mut flat = Vec::new();
    for val in inputs {
        flatten_value(val, &mut flat)?;
    }
    Ok(flat)
}

fn flatten_value<'a>(val: &'a Value, out: &mut Vec<&'a Value>) -> Result<(), SheafError> {
    match val {
        Value::Dict(map) => {
            for v in map.values() {
                flatten_value(v, out)?;
            }
            Ok(())
        }
        Value::List(_) if val.numeric_list_elements().is_some() => {
            out.push(val);
            Ok(())
        }
        Value::Tuple(elems) | Value::List(elems) => {
            for v in elems {
                flatten_value(v, out)?;
            }
            Ok(())
        }
        Value::Tensor { .. } | Value::Float(_) | Value::Int(_) | Value::Bool(_)
        | Value::DeviceBuffer(_) => {
            out.push(val);
            Ok(())
        }
        // Specialized away; the module has no parameter for it.
        Value::Nil => Ok(()),
        _ => Err(iree_err(&format!(
            "cannot flatten {} for function call",
            val.type_name()
        ))),
    }
}

pub(super) fn unflatten_value(
    ty: &crate::lowering::stablehlo::StableHLOType,
    flat: &[Value],
    cursor: &mut usize,
) -> Result<Value, SheafError> {
    use crate::lowering::stablehlo::StableHLOType;
    match ty {
        StableHLOType::Tuple(elem_tys, keys) => {
            let mut elems = Vec::new();
            for elem_ty in elem_tys {
                elems.push(unflatten_value(elem_ty, flat, cursor)?);
            }
            if let Some(key_names) = keys {
                let map: BTreeMap<String, Value> = key_names
                    .iter()
                    .zip(elems)
                    .map(|(k, v)| (k.clone(), v))
                    .collect();
                Ok(Value::Dict(map))
            } else {
                Ok(Value::Tuple(elems))
            }
        }
        _ => {
            if *cursor >= flat.len() {
                return Err(iree_err(
                    "not enough IREE outputs to reconstruct tuple structure",
                ));
            }
            let value = flat[*cursor].clone();
            *cursor += 1;
            if let StableHLOType::Tensor { shape, dtype } = ty
                && shape.is_empty()
            {
                let scalar = match &value {
                    Value::Float(value) => Some(*value),
                    Value::Int(value) => Some(*value as f32),
                    Value::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
                    _ => None,
                };
                if let Some(scalar) = scalar {
                    return Ok(Value::Tensor {
                        data: Arc::new(ArrayD::from_elem(Vec::new(), scalar)),
                        dtype: *dtype,
                    });
                }
            }
            Ok(value)
        }
    }
}

pub(crate) fn iree_err(msg: &str) -> SheafError {
    SheafError::Runtime {
        message: msg.to_string(),
        location: None,
    }
}

#[cfg(test)]
mod tests {
    use super::{unflatten_value, upload_buffer_params, value_to_buffer_view};
    use crate::interpreter::value::{Dtype, Value};
    use crate::lowering::stablehlo::StableHLOType;
    use ndarray::{ArrayD, IxDyn};
    use std::sync::Arc;

    thread_local! {
        pub(super) static DEVICE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn guards_read_device_memory_only_when_needed() {
        use crate::core::expr::GuardCheck;
        use crate::interpreter::{apply_guard_check, eval::Interpreter};

        let mut interpreter = Interpreter::new();
        interpreter.eval("(defn guard-double [x] (* x 2.0))").unwrap();
        let values = interpreter.eval("(def result (guard-double (ones [2 3])))").unwrap();
        let empty = interpreter.eval("(guard-double (zeros [0 3]))").unwrap();
        let ids = interpreter.eval("(defn guard-ids [x] (cast x :i32)) (guard-ids (ones [2]))").unwrap();
        for value in [&values, &empty, &ids] {
            assert!(matches!(value, Value::DeviceBuffer(_)));
        }
        let range = GuardCheck::Range { lo: 2.0, hi: 2.0 };
        let before = DEVICE_READS.get();
        interpreter.eval("(guard :shape [2 3] result)").unwrap();
        assert!(apply_guard_check(&GuardCheck::Shape(vec![3, 2]), &values).is_err());
        apply_guard_check(&range, &empty).unwrap();
        apply_guard_check(&GuardCheck::NoNan, &ids).unwrap();
        assert_eq!(DEVICE_READS.get(), before);
        apply_guard_check(&range, &values).unwrap();
        assert_eq!(DEVICE_READS.get(), before + 1);
    }

    #[test]
    fn numeric_lists_match_their_inferred_tensor_abi() {
        let device = std::env::var("SHEAF_SIGNATURE_DEVICE").unwrap_or_else(|_| "cpu".to_string());
        crate::core::config::init(0, Some(device), false);
        let mut compiler = crate::core::expr::CompilerContext::new();
        let ast = crate::core::parse(
            "(defn reduce-list [x xs] (reduce (fn [c n] (+ c n)) x xs))", "<list-abi>",
        ).unwrap();
        compiler.compile(&ast[0]).unwrap();
        let definition = compiler.registry.get("reduce-list").unwrap();
        let session = crate::runtime::iree_session::shared_session().unwrap();
        let mut jit = crate::runtime::jit::JitCompiler::new();
        for (values, expected) in [
            (vec![Value::Int(1), Value::Int(2), Value::Int(3)], 6.0),
            (vec![Value::Int(2), Value::Int(3), Value::Int(4)], 9.0),
            (vec![Value::Float(1.0), Value::Float(2.0), Value::Float(3.0)], 6.0),
            (vec![Value::Int(1), Value::Float(2.5), Value::Int(3)], 6.5),
        ] {
            let args = [Value::tensor_f32(ArrayD::zeros(IxDyn(&[2]))), Value::List(values)];
            let types = args.iter().map(crate::core::trace::value_to_stablehlo_type)
                .collect::<Result<Vec<_>, _>>().unwrap();
            assert!(crate::runtime::signature::args_match_signature(&args, &types));
            assert!(crate::runtime::signature::check_shapes_match(&args, &types).is_ok());
            assert_eq!(super::flatten_values(&args).unwrap().len(), 2);
            let outcome = jit.try_jit_compile(definition, &args, &compiler.registry, &session);
            assert!(matches!(outcome, crate::runtime::jit::JitCompileOutcome::Compiled(_)), "{outcome:?}");
            let module = jit.module_for_args(definition, &args).unwrap();
            let result = session.call_typed_device(
                &format!("{}.reduce_list", module.module_name), &args, &module.sig.return_type,
            ).unwrap().ensure_host().unwrap();
            let Value::Tensor { data, .. } = result else { panic!("expected tensor result") };
            assert_eq!(data.shape(), &[2]);
            assert!(data.iter().all(|value| (*value - expected).abs() < 1e-6));
        }
    }

    #[test]
    fn structured_lists_and_tuples_keep_their_separate_leaves() {
        for value in [
            Value::Tuple(vec![Value::Int(1), Value::Int(2)]),
            Value::List(vec![Value::Bool(false), Value::Bool(true)]),
            Value::List(Vec::new()),
            Value::Nil,
        ] {
            let ty = crate::core::trace::value_to_stablehlo_type(&value).unwrap();
            assert!(crate::runtime::signature::check_shapes_match(std::slice::from_ref(&value), &[ty]).is_ok());
            let expected = crate::runtime::signature::count_arg_tensors(std::slice::from_ref(&value));
            assert_eq!(super::flatten_values(&[value]).unwrap().len(), expected);
        }
    }

    #[test]
    fn rejects_unsupported_values_without_a_buffer_view() {
        let result = unsafe {
            value_to_buffer_view(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                upload_buffer_params("local-task"),
                &Value::String("not a tensor".to_string()),
            )
        };

        assert!(result.is_err());
    }

    #[test]
    fn preserves_rank_zero_tensor_results() {
        let mut cursor = 0;
        let value = unflatten_value(
            &StableHLOType::tensor(Vec::new(), Dtype::F16),
            &[Value::Float(2.0)],
            &mut cursor,
        )
        .unwrap();
        let Value::Tensor { data, dtype } = value else {
            panic!("expected a tensor");
        };
        assert!(data.shape().is_empty());
        assert_eq!(dtype, Dtype::F16);

        let mut cursor = 0;
        assert!(matches!(
            unflatten_value(
                &StableHLOType::ScalarF16,
                &[Value::Float(2.0)],
                &mut cursor,
            )
            .unwrap(),
            Value::Float(2.0),
        ));
    }

    #[test]
    fn rejects_non_contiguous_tensors_without_panicking() {
        let data = ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![1.0, 2.0, 3.0, 4.0])
            .expect("test tensor shape")
            .reversed_axes();
        let value = Value::Tensor {
            data: Arc::new(data),
            dtype: Dtype::F32,
        };

        let result = unsafe {
            value_to_buffer_view(std::ptr::null_mut(), std::ptr::null_mut(), upload_buffer_params("local-task"), &value)
        };

        assert!(result.is_err());
    }

    #[test]
    fn only_cuda_uploads_drop_host_visibility() {
        use crate::runtime::iree_ffi::{
            IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL, IREE_HAL_MEMORY_TYPE_HOST_VISIBLE,
        };

        assert_eq!(upload_buffer_params("cuda").type_, IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL);
        for driver in ["metal", "vulkan", "local-task", "local-sync"] {
            assert_eq!(
                upload_buffer_params(driver).type_,
                IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL | IREE_HAL_MEMORY_TYPE_HOST_VISIBLE,
                "{driver}",
            );
        }
    }

    /// Upload more than 4 GiB in 4 MiB chunks, each filled with its index + 1
    /// as raw u16 bits. Check offsets around 2 GiB, 4 GiB and the buffer end.
    #[test]
    fn half_tensor_upload_handles_tensors_over_4_gib() {
        use super::HalfTensorUpload;
        use crate::runtime::iree_ffi::*;

        const CHUNK: usize = 4 << 20;
        let device = std::env::var("SHEAF_SIGNATURE_DEVICE").unwrap_or_else(|_| "cpu".to_string());
        crate::core::config::init(0, Some(device), false);
        let session = crate::runtime::iree_session::shared_session().unwrap();
        let shape = [4480, 524288];
        let size = shape.iter().product::<usize>() * 2;
        let chunks = size / CHUNK;
        assert_eq!(size % CHUNK, 0);

        let mut upload = HalfTensorUpload::new(&session, &shape, Dtype::BF16).unwrap();
        let mut bytes = vec![0u8; CHUNK];
        for chunk in 0..chunks {
            let bits = (chunk as u16 + 1).to_le_bytes();
            bytes.as_chunks_mut::<2>().0.fill(bits);
            upload.write(&bytes).unwrap();
        }
        let Value::DeviceBuffer(tensor) = upload.finish().unwrap() else {
            panic!("a 16-bit upload must stay on the device");
        };

        // Windows of a few chunks, read back in pieces as large tensors are.
        let device = session.device_handle().device;
        let buffer = unsafe { iree_hal_buffer_view_buffer(tensor.buffer_view()) };
        let mut read = vec![0u16; 3 * CHUNK / 2];
        for start in [(1 << 31) - CHUNK, (1 << 32) - CHUNK, size - 3 * CHUNK] {
            unsafe { super::read_device_buffer(device, buffer, start as u64, &mut read, "bf16") }.unwrap();
            for (index, &value) in read.iter().enumerate() {
                let chunk = (start + 2 * index) / CHUNK;
                assert_eq!(value, chunk as u16 + 1, "element {index} after byte {start}");
            }
        }
    }
}
