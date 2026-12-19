use rayon::prelude::*;

const PARALLEL_MIN_ROWS: usize = 128;

#[derive(Clone, Debug)]
pub struct PackedTernaryMatrix {
    rows: usize,
    columns: usize,
    row_bytes: usize,
    weight_scale: f32,
    weights: Vec<u8>,
}

impl PackedTernaryMatrix {
    pub fn from_f32(rows: usize, columns: usize, weights: &[f32]) -> Result<Self, &'static str> {
        let expected_len = rows
            .checked_mul(columns)
            .ok_or("matrix dimensions overflow")?;
        if rows == 0 || columns == 0 || weights.len() != expected_len {
            return Err("matrix dimensions do not match weight data");
        }

        let weight_scale =
            weights.iter().map(|weight| weight.abs()).sum::<f32>() / weights.len() as f32;
        Self::from_f32_with_scale(rows, columns, weights, weight_scale)
    }

    pub fn from_f32_with_scale(
        rows: usize,
        columns: usize,
        weights: &[f32],
        weight_scale: f32,
    ) -> Result<Self, &'static str> {
        let expected_len = rows
            .checked_mul(columns)
            .ok_or("matrix dimensions overflow")?;
        if rows == 0 || columns == 0 || weights.len() != expected_len {
            return Err("matrix dimensions do not match weight data");
        }
        if !weight_scale.is_finite() || weight_scale < 0.0 {
            return Err("weight scale must be finite and non-negative");
        }

        let row_bytes = columns.div_ceil(4);
        let packed_len = rows
            .checked_mul(row_bytes)
            .ok_or("packed matrix dimensions overflow")?;
        let mut packed = vec![0_u8; packed_len];

        if weight_scale > 0.0 {
            for row in 0..rows {
                for column in 0..columns {
                    let weight = weights[row * columns + column];
                    let code = if weight >= 0.5 * weight_scale {
                        1
                    } else if weight <= -0.5 * weight_scale {
                        2
                    } else {
                        0
                    };
                    let packed_index = row * row_bytes + column / 4;
                    packed[packed_index] |= code << ((column % 4) * 2);
                }
            }
        }

        Ok(Self {
            rows,
            columns,
            row_bytes,
            weight_scale,
            weights: packed,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn weight_scale(&self) -> f32 {
        self.weight_scale
    }

    pub fn storage_bytes(&self) -> usize {
        self.weights.len() + std::mem::size_of::<f32>()
    }

    pub fn matvec(&self, input: &[f32]) -> Result<Vec<f32>, &'static str> {
        if input.len() != self.columns {
            return Err("input length does not match matrix columns");
        }
        let mut quantized_input = vec![0_i8; self.columns];
        let input_scale = Self::quantize_activations_into(input, &mut quantized_input)?;
        let mut output = vec![0.0; self.rows];
        self.matvec_quantized_into(&quantized_input, input_scale, &mut output)?;
        Ok(output)
    }

    pub fn quantize_activations_into(
        input: &[f32],
        output: &mut [i8],
    ) -> Result<f32, &'static str> {
        if input.len() != output.len() {
            return Err("input and quantized activation lengths do not match");
        }
        let max_abs = input
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f32, f32::max);
        if max_abs == 0.0 {
            output.fill(0);
            return Ok(0.0);
        }
        let input_scale = max_abs / 127.0;
        for (value, quantized) in input.iter().zip(output) {
            *quantized = (*value / input_scale).round().clamp(-127.0, 127.0) as i8;
        }
        Ok(input_scale)
    }

    pub fn matvec_quantized_into(
        &self,
        activations: &[i8],
        input_scale: f32,
        output: &mut [f32],
    ) -> Result<(), &'static str> {
        if activations.len() != self.columns || output.len() != self.rows {
            return Err("quantized matvec dimensions do not match matrix");
        }
        if !input_scale.is_finite() || input_scale < 0.0 {
            return Err("input scale must be finite and non-negative");
        }
        if self.weight_scale == 0.0 || input_scale == 0.0 {
            output.fill(0.0);
            return Ok(());
        }
        if self.rows >= PARALLEL_MIN_ROWS {
            self.weights
                .par_chunks_exact(self.row_bytes)
                .zip(output.par_iter_mut())
                .for_each(|(packed_row, value)| {
                    let accumulator = dot_packed_row(packed_row, activations, self.columns);
                    *value = accumulator as f32 * self.weight_scale * input_scale;
                });
        } else {
            self.weights
                .chunks_exact(self.row_bytes)
                .zip(output.iter_mut())
                .for_each(|(packed_row, value)| {
                    let accumulator = dot_packed_row(packed_row, activations, self.columns);
                    *value = accumulator as f32 * self.weight_scale * input_scale;
                });
        }
        Ok(())
    }

    pub fn matvec_f32(&self, input: &[f32]) -> Result<Vec<f32>, &'static str> {
        if input.len() != self.columns {
            return Err("input length does not match matrix columns");
        }
        if self.weight_scale == 0.0 {
            return Ok(vec![0.0; self.rows]);
        }

        let output = self
            .weights
            .par_chunks_exact(self.row_bytes)
            .map(|packed_row| {
                dot_packed_row_f32(packed_row, input, self.columns) * self.weight_scale
            })
            .collect();
        Ok(output)
    }
}

fn dot_packed_row_f32(packed_row: &[u8], activations: &[f32], columns: usize) -> f32 {
    let mut accumulator = 0.0_f32;
    for column in 0..columns {
        let code = (packed_row[column / 4] >> ((column % 4) * 2)) & 0b11;
        match code {
            1 => accumulator += activations[column],
            2 => accumulator -= activations[column],
            _ => {}
        }
    }
    accumulator
}

fn dot_packed_row(packed_row: &[u8], activations: &[i8], columns: usize) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return unsafe { dot_packed_row_avx2(packed_row, activations, columns) };
    }

    dot_packed_row_scalar(packed_row, activations, columns)
}

fn dot_packed_row_scalar(packed_row: &[u8], activations: &[i8], columns: usize) -> i32 {
    let mut accumulator = 0_i32;
    for column in 0..columns {
        let code = (packed_row[column / 4] >> ((column % 4) * 2)) & 0b11;
        let activation = i32::from(activations[column]);
        match code {
            1 => accumulator += activation,
            2 => accumulator -= activation,
            _ => {}
        }
    }
    accumulator
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_packed_row_avx2(packed_row: &[u8], activations: &[i8], columns: usize) -> i32 {
    use std::arch::x86_64::*;

    unsafe {
        let mut accumulator = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let lookup = _mm256_setr_epi8(
            0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, 0,
            0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, 0,
        );
        let low2_mask = _mm256_set1_epi8(0x03);

        let mut column = 0;
        while column + 16 <= columns {
            let packed_word = u32::from_le_bytes([
                packed_row[column / 4],
                packed_row[column / 4 + 1],
                packed_row[column / 4 + 2],
                packed_row[column / 4 + 3],
            ]);
            let packed_vec = _mm256_set1_epi32(packed_word as i32);
            let dup_indices = _mm256_setr_epi8(
                0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
            );
            let duplicated = _mm256_shuffle_epi8(packed_vec, dup_indices);
            let s0 = duplicated;
            let s2 = _mm256_srli_epi32(duplicated, 2);
            let s4 = _mm256_srli_epi32(duplicated, 4);
            let s6 = _mm256_srli_epi32(duplicated, 6);
            let mask_byte0 = _mm256_set1_epi32(0x00_00_00_FF_i32 as u32 as i32);
            let t0 = _mm256_blendv_epi8(s2, s0, mask_byte0);
            let mask_byte2 = _mm256_set1_epi32(0x00_00_FF_00_i32 as u32 as i32);
            let t1 = _mm256_blendv_epi8(t0, s4, mask_byte2); 
            let mask_byte3 = _mm256_set1_epi32(0x00_FF_00_00_i32 as u32 as i32);
            let blended = _mm256_blendv_epi8(t1, s6, mask_byte3); 
            let codes = _mm256_and_si256(blended, low2_mask);
            let weight_bytes = _mm256_shuffle_epi8(lookup, codes);
            let weight_words = _mm256_srai_epi16(_mm256_slli_epi16(weight_bytes, 8), 8);
            let activation_bytes = _mm_loadu_si128(activations.as_ptr().add(column).cast());
            let activation_words = _mm256_cvtepi8_epi16(activation_bytes);
            let products = _mm256_mullo_epi16(activation_words, weight_words);
            let pair_sums = _mm256_madd_epi16(products, ones);
            accumulator = _mm256_add_epi32(accumulator, pair_sums);
            column += 16;
        }

        let mut lanes = [0_i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), accumulator);
        lanes.iter().sum::<i32>()
            + dot_packed_row_scalar(
                &packed_row[column / 4..],
                &activations[column..],
                columns - column,
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_ternary_weights_and_reports_compact_storage() {
        let matrix = PackedTernaryMatrix::from_f32(
            2,
            5,
            &[1.0, -1.0, 0.0, 0.1, 0.2, -2.0, 3.0, 0.0, -0.1, 0.0],
        )
        .unwrap();

        assert_eq!(matrix.rows(), 2);
        assert_eq!(matrix.columns(), 5);
        assert_eq!(matrix.storage_bytes(), 8);
        assert!(matrix.weight_scale() > 0.0);
    }

    #[test]
    fn packed_matvec_matches_ternary_dot_with_quantized_activations() {
        let weights = [1.0, -1.0, 0.0, 0.1, 0.2, -2.0, 3.0, 0.0, -0.1, 0.0];
        let input = [3.0, 2.0, -1.0, 4.0, 1.0];
        let matrix = PackedTernaryMatrix::from_f32(2, 5, &weights).unwrap();
        let output = matrix.matvec(&input).unwrap();
        let weight_scale = matrix.weight_scale();
        let input_scale = input
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f32, f32::max)
            / 127.0;
        let quantized_input: Vec<i8> = input
            .iter()
            .map(|value| (value / input_scale).round().clamp(-127.0, 127.0) as i8)
            .collect();
        let expected: Vec<f32> = weights
            .chunks_exact(5)
            .map(|row| {
                row.iter()
                    .zip(&quantized_input)
                    .map(|(weight, activation)| {
                        let ternary = if *weight >= 0.5 * weight_scale {
                            1
                        } else if *weight <= -0.5 * weight_scale {
                            -1
                        } else {
                            0
                        };
                        (ternary * i32::from(*activation)) as f32 * weight_scale * input_scale
                    })
                    .sum()
            })
            .collect();

        for (actual, expected) in output.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn zero_matrices_and_inputs_produce_zero_outputs() {
        let matrix = PackedTernaryMatrix::from_f32(2, 3, &[0.0; 6]).unwrap();
        assert_eq!(matrix.matvec(&[1.0, 2.0, 3.0]).unwrap(), [0.0, 0.0]);

        let matrix = PackedTernaryMatrix::from_f32(1, 3, &[1.0, -1.0, 1.0]).unwrap();
        assert_eq!(matrix.matvec(&[0.0, 0.0, 0.0]).unwrap(), [0.0]);
    }

    #[test]
    fn fp32_activation_matvec_uses_packed_ternary_weights() {
        let weights = [1.0, -1.0, 0.0, 0.1, 0.2];
        let matrix = PackedTernaryMatrix::from_f32(1, 5, &weights).unwrap();
        let output = matrix.matvec_f32(&[2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let expected = (2.0 - 3.0) * matrix.weight_scale();
        assert!((output[0] - expected).abs() < 1e-6);
    }
}
