use cudarc::{
    driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg},
    nvrtc::compile_ptx,
};
use std::sync::{Arc, OnceLock};

const CUDA_SMOKE_KERNEL: &str = r#"
extern "C" __global__ void add_vectors(float *output, const float *left, const float *right, int len) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < len) {
        output[index] = left[index] + right[index];
    }
}
"#;

const TERNARY_GEMV_KERNEL: &str = r#"
extern "C" __global__ void ternary_gemv(
    float *output,
    const float *weights,
    const signed char *input,
    int rows,
    int columns,
    float weight_scale,
    float input_scale
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        int accumulator = 0;
        int offset = row * columns;
        for (int column = 0; column < columns; ++column) {
            float weight = weights[offset + column];
            int ternary = weight >= 0.5f * weight_scale ? 1 :
                          weight <= -0.5f * weight_scale ? -1 : 0;
            accumulator += ternary * (int)input[column];
        }
        output[row] = (float)accumulator * weight_scale * input_scale;
    }
}

extern "C" __global__ void ternary_linear_backward_input(
    float *input_gradient,
    const float *weights,
    const float *output_gradient,
    int rows,
    int columns,
    float weight_scale
) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column < columns) {
        float gradient = 0.0f;
        for (int row = 0; row < rows; ++row) {
            float weight = weights[row * columns + column];
            int ternary = weight >= 0.5f * weight_scale ? 1 :
                          weight <= -0.5f * weight_scale ? -1 : 0;
            gradient += output_gradient[row] * (float)ternary * weight_scale;
        }
        input_gradient[column] = gradient;
    }
}

extern "C" __global__ void ternary_linear_backward_weights(
    float *weight_gradient,
    const float *input,
    const float *output_gradient,
    int rows,
    int columns
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = rows * columns;
    if (index < count) {
        int row = index / columns;
        int column = index % columns;
        weight_gradient[index] = output_gradient[row] * input[column];
    }
}

extern "C" __global__ void adam_update(
    float *weights,
    const float *gradient,
    float *first_moment,
    float *second_moment,
    int count,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    float correction1,
    float correction2
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        float grad = gradient[index];
        float first = beta1 * first_moment[index] + (1.0f - beta1) * grad;
        float second = beta2 * second_moment[index] + (1.0f - beta2) * grad * grad;
        first_moment[index] = first;
        second_moment[index] = second;
        float update = learning_rate * (first / correction1) /
                       (sqrtf(second / correction2) + epsilon);
        weights[index] -= update;
    }
}

extern "C" __global__ void adam_update_weight_decay(
    float *weights,
    const float *gradient,
    float *first_moment,
    float *second_moment,
    int count,
    float learning_rate,
    float weight_decay,
    float beta1,
    float beta2,
    float epsilon,
    float correction1,
    float correction2
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        float grad = gradient[index];
        float first = beta1 * first_moment[index] + (1.0f - beta1) * grad;
        float second = beta2 * second_moment[index] + (1.0f - beta2) * grad * grad;
        first_moment[index] = first;
        second_moment[index] = second;
        float update = learning_rate * (first / correction1) /
                       (sqrtf(second / correction2) + epsilon);
        weights[index] *= 1.0f - learning_rate * weight_decay;
        weights[index] -= update;
    }
}
"#;

struct AdamRuntime {
    stream: Arc<CudaStream>,
    function: CudaFunction,
}

fn adam_runtime() -> Result<&'static AdamRuntime, String> {
    static RUNTIME: OnceLock<Result<AdamRuntime, String>> = OnceLock::new();
    match RUNTIME.get_or_init(|| {
        let context = CudaContext::new(0).map_err(|error| error.to_string())?;
        let stream = context.default_stream();
        let ptx = compile_ptx(TERNARY_GEMV_KERNEL).map_err(|error| error.to_string())?;
        let module = context
            .load_module(ptx)
            .map_err(|error| error.to_string())?;
        let function = module
            .load_function("adam_update_weight_decay")
            .map_err(|error| error.to_string())?;
        Ok(AdamRuntime { stream, function })
    }) {
        Ok(runtime) => Ok(runtime),
        Err(error) => Err(error.clone()),
    }
}

pub fn device_name() -> Result<String, String> {
    let context = CudaContext::new(0).map_err(|error| error.to_string())?;
    context.name().map_err(|error| error.to_string())
}

pub fn adam_update(
    weights: &mut [f32],
    gradient: &mut [f32],
    first_moment: &mut [f32],
    second_moment: &mut [f32],
    learning_rate: f32,
    weight_decay: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    correction1: f32,
    correction2: f32,
) -> Result<(), String> {
    if weights.len() != gradient.len()
        || weights.len() != first_moment.len()
        || weights.len() != second_moment.len()
    {
        return Err("CUDA Adam tensor lengths do not match".to_string());
    }
    if weights.is_empty() {
        return Ok(());
    }

    let runtime = adam_runtime()?;
    let stream = &runtime.stream;
    let function = &runtime.function;

    let mut weights_device = stream
        .memcpy_stod(weights)
        .map_err(|error| error.to_string())?;
    let gradient_device = stream
        .memcpy_stod(gradient)
        .map_err(|error| error.to_string())?;
    let mut first_device = stream
        .memcpy_stod(first_moment)
        .map_err(|error| error.to_string())?;
    let mut second_device = stream
        .memcpy_stod(second_moment)
        .map_err(|error| error.to_string())?;
    let count = weights.len() as i32;
    let launch_config = LaunchConfig::for_num_elems(weights.len() as u32);
    let mut launch = stream.launch_builder(function);
    launch
        .arg(&mut weights_device)
        .arg(&gradient_device)
        .arg(&mut first_device)
        .arg(&mut second_device)
        .arg(&count)
        .arg(&learning_rate)
        .arg(&weight_decay)
        .arg(&beta1)
        .arg(&beta2)
        .arg(&epsilon)
        .arg(&correction1)
        .arg(&correction2);
    unsafe { launch.launch(launch_config) }.map_err(|error| error.to_string())?;

    let updated_weights = stream
        .memcpy_dtov(&weights_device)
        .map_err(|error| error.to_string())?;
    let updated_first = stream
        .memcpy_dtov(&first_device)
        .map_err(|error| error.to_string())?;
    let updated_second = stream
        .memcpy_dtov(&second_device)
        .map_err(|error| error.to_string())?;
    weights.copy_from_slice(&updated_weights);
    first_moment.copy_from_slice(&updated_first);
    second_moment.copy_from_slice(&updated_second);
    gradient.fill(0.0);
    Ok(())
}

pub fn verify_runtime() -> Result<(), String> {
    let context = CudaContext::new(0).map_err(|error| error.to_string())?;
    let stream = context.default_stream();
    let ptx = compile_ptx(CUDA_SMOKE_KERNEL).map_err(|error| error.to_string())?;
    let module = context
        .load_module(ptx)
        .map_err(|error| error.to_string())?;
    let function = module
        .load_function("add_vectors")
        .map_err(|error| error.to_string())?;

    let left = [1.0_f32, 2.0, 3.0, 4.0];
    let right = [4.0_f32, 3.0, 2.0, 1.0];
    let left_device = stream
        .memcpy_stod(&left)
        .map_err(|error| error.to_string())?;
    let right_device = stream
        .memcpy_stod(&right)
        .map_err(|error| error.to_string())?;
    let mut output_device = stream
        .alloc_zeros::<f32>(left.len())
        .map_err(|error| error.to_string())?;
    let len = left.len() as i32;
    let config = LaunchConfig::for_num_elems(len as u32);
    let mut launch = stream.launch_builder(&function);
    launch
        .arg(&mut output_device)
        .arg(&left_device)
        .arg(&right_device)
        .arg(&len);
    unsafe { launch.launch(config) }.map_err(|error| error.to_string())?;

    let output = stream
        .memcpy_dtov(&output_device)
        .map_err(|error| error.to_string())?;
    if output != [5.0, 5.0, 5.0, 5.0] {
        return Err(format!(
            "CUDA kernel returned unexpected result: {output:?}"
        ));
    }
    Ok(())
}

pub fn verify_ternary_gemv() -> Result<(), String> {
    let context = CudaContext::new(0).map_err(|error| error.to_string())?;
    let stream = context.default_stream();
    let ptx = compile_ptx(TERNARY_GEMV_KERNEL).map_err(|error| error.to_string())?;
    let module = context
        .load_module(ptx)
        .map_err(|error| error.to_string())?;
    let function = module
        .load_function("ternary_gemv")
        .map_err(|error| error.to_string())?;

    let weights = [0.8_f32, -0.8, 0.2, -1.2, 1.5, 0.1];
    let input = [10_i8, -5, 2];
    let weight_scale = 0.85_f32;
    let input_scale = 0.1_f32;
    let weights_device = stream
        .memcpy_stod(&weights)
        .map_err(|error| error.to_string())?;
    let input_device = stream
        .memcpy_stod(&input)
        .map_err(|error| error.to_string())?;
    let mut output_device = stream
        .alloc_zeros::<f32>(2)
        .map_err(|error| error.to_string())?;
    let rows = 2_i32;
    let columns = 3_i32;
    let config = LaunchConfig::for_num_elems(rows as u32);
    let mut launch = stream.launch_builder(&function);
    launch
        .arg(&mut output_device)
        .arg(&weights_device)
        .arg(&input_device)
        .arg(&rows)
        .arg(&columns)
        .arg(&weight_scale)
        .arg(&input_scale);
    unsafe { launch.launch(config) }.map_err(|error| error.to_string())?;

    let output = stream
        .memcpy_dtov(&output_device)
        .map_err(|error| error.to_string())?;
    let expected = [1.275_f32, -1.275];
    if output
        .iter()
        .zip(expected)
        .any(|(actual, expected)| (actual - expected).abs() > 1e-5)
    {
        return Err(format!(
            "ternary GEMV returned unexpected result: {output:?}"
        ));
    }
    Ok(())
}

pub fn verify_ternary_training_kernels() -> Result<(), String> {
    let context = CudaContext::new(0).map_err(|error| error.to_string())?;
    let stream = context.default_stream();
    let ptx = compile_ptx(TERNARY_GEMV_KERNEL).map_err(|error| error.to_string())?;
    let module = context
        .load_module(ptx)
        .map_err(|error| error.to_string())?;
    let input_gradient_function = module
        .load_function("ternary_linear_backward_input")
        .map_err(|error| error.to_string())?;
    let weight_gradient_function = module
        .load_function("ternary_linear_backward_weights")
        .map_err(|error| error.to_string())?;
    let adam_function = module
        .load_function("adam_update")
        .map_err(|error| error.to_string())?;

    let mut weights = stream
        .memcpy_stod(&[0.8_f32, -0.8, 0.2, -1.2, 1.5, 0.1])
        .map_err(|error| error.to_string())?;
    let input = [1.0_f32, -2.0, 3.0];
    let output_gradient = [0.5_f32, -0.25];
    let input_device = stream
        .memcpy_stod(&input)
        .map_err(|error| error.to_string())?;
    let output_gradient_device = stream
        .memcpy_stod(&output_gradient)
        .map_err(|error| error.to_string())?;
    let mut input_gradient_device = stream
        .alloc_zeros::<f32>(input.len())
        .map_err(|error| error.to_string())?;
    let mut weight_gradient_device = stream
        .alloc_zeros::<f32>(weights.len())
        .map_err(|error| error.to_string())?;
    let weight_scale = 0.85_f32;
    let rows = 2_i32;
    let columns = 3_i32;

    let config = LaunchConfig::for_num_elems(columns as u32);
    let mut launch = stream.launch_builder(&input_gradient_function);
    launch
        .arg(&mut input_gradient_device)
        .arg(&weights)
        .arg(&output_gradient_device)
        .arg(&rows)
        .arg(&columns)
        .arg(&weight_scale);
    unsafe { launch.launch(config) }.map_err(|error| error.to_string())?;

    let config = LaunchConfig::for_num_elems((rows * columns) as u32);
    let mut launch = stream.launch_builder(&weight_gradient_function);
    launch
        .arg(&mut weight_gradient_device)
        .arg(&input_device)
        .arg(&output_gradient_device)
        .arg(&rows)
        .arg(&columns);
    unsafe { launch.launch(config) }.map_err(|error| error.to_string())?;

    let learning_rate = 0.01_f32;
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let epsilon = 1e-8_f32;
    let correction1 = 1.0 - beta1;
    let correction2 = 1.0 - beta2;
    let mut first_moment = stream
        .alloc_zeros::<f32>(weights.len())
        .map_err(|error| error.to_string())?;
    let mut second_moment = stream
        .alloc_zeros::<f32>(weights.len())
        .map_err(|error| error.to_string())?;
    let count = weights.len() as i32;
    let config = LaunchConfig::for_num_elems(count as u32);
    let mut launch = stream.launch_builder(&adam_function);
    launch
        .arg(&mut weights)
        .arg(&weight_gradient_device)
        .arg(&mut first_moment)
        .arg(&mut second_moment)
        .arg(&count)
        .arg(&learning_rate)
        .arg(&beta1)
        .arg(&beta2)
        .arg(&epsilon)
        .arg(&correction1)
        .arg(&correction2);
    unsafe { launch.launch(config) }.map_err(|error| error.to_string())?;

    let input_gradient = stream
        .memcpy_dtov(&input_gradient_device)
        .map_err(|error| error.to_string())?;
    let weight_gradient = stream
        .memcpy_dtov(&weight_gradient_device)
        .map_err(|error| error.to_string())?;
    let updated_weights = stream
        .memcpy_dtov(&weights)
        .map_err(|error| error.to_string())?;
    let expected_input_gradient = [0.6375_f32, -0.6375, 0.0];
    let expected_weight_gradient = [0.5_f32, -1.0, 1.5, -0.25, 0.5, -0.75];
    let expected_updated_weights = [0.79_f32, -0.79, 0.19, -1.19, 1.49, 0.11];
    for (actual, expected) in input_gradient.iter().zip(expected_input_gradient) {
        if (actual - expected).abs() > 1e-5 {
            return Err(format!("unexpected input gradient: {input_gradient:?}"));
        }
    }
    for (actual, expected) in weight_gradient.iter().zip(expected_weight_gradient) {
        if (actual - expected).abs() > 1e-5 {
            return Err(format!("unexpected weight gradient: {weight_gradient:?}"));
        }
    }
    for (actual, expected) in updated_weights.iter().zip(expected_updated_weights) {
        if (actual - expected).abs() > 1e-5 {
            return Err(format!("unexpected Adam update: {updated_weights:?}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn cuda_adam_update_reuses_cached_runtime() {
        let mut weights = [1.0_f32, -1.0];
        let mut gradient = [0.1_f32, -0.2];
        let mut first_moment = [0.0_f32; 2];
        let mut second_moment = [0.0_f32; 2];

        super::adam_update(
            &mut weights,
            &mut gradient,
            &mut first_moment,
            &mut second_moment,
            0.01,
            0.0,
            0.9,
            0.999,
            1e-8,
            0.1,
            0.001,
        )
        .unwrap();
        let first_update = weights;
        gradient = [-0.05, 0.1];
        super::adam_update(
            &mut weights,
            &mut gradient,
            &mut first_moment,
            &mut second_moment,
            0.01,
            0.0,
            0.9,
            0.999,
            1e-8,
            0.19,
            0.001999,
        )
        .unwrap();

        assert_ne!(first_update, [1.0, -1.0]);
        assert_ne!(weights, first_update);
        assert_eq!(gradient, [0.0; 2]);
    }

    #[test]
    fn cuda_runtime_compiles_and_executes_a_kernel() {
        super::verify_runtime().unwrap();
    }

    #[test]
    fn cuda_ternary_gemv_matches_reference() {
        super::verify_ternary_gemv().unwrap();
    }

    #[test]
    fn cuda_ternary_training_kernels_match_reference() {
        super::verify_ternary_training_kernels().unwrap();
    }
}
