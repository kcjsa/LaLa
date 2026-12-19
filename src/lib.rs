use rayon::prelude::*;
use std::io::{self, Read};

pub mod bitnet;
pub mod tokenizer;
use bitnet::PackedTernaryMatrix;
pub use tokenizer::ByteBpeTokenizer;

#[cfg(feature = "cuda")]
pub mod cuda;

pub const VOCAB_SIZE: usize = 16_384;
pub const HIDDEN_DIM: usize = 256;
pub const GRAPH_NODES: usize = 32;
pub const PERSISTENT_DIM: usize = 64;
pub const TRANSIENT_DIM: usize = 32;
pub const MAX_DEGREE: usize = 4;
pub const MAX_EDGES: usize = 128;
pub const GRAPH_BLOCKS: usize = 8;
const TRUNCATED_BPTT_STEPS: usize = 16;
const RESPONSE_ONLY_BPTT_STEPS: usize = 128;
const PARALLEL_MIN_WORK: usize = 262_144;
#[cfg(feature = "cuda")]
const CUDA_ADAM_MIN_ELEMENTS: usize = 4096;
const OUTPUT_PARALLEL_ROWS: usize = 128;
const READOUT_PARALLEL_ROWS: usize = 32;
const STATE_UPDATE_SCALE: f32 = 0.4;
const LEGACY_STATE_UPDATE_SCALE: f32 = 1.0;
const STATE_UPDATE_MARKER: u32 = 0x5253_5441;
const STATE_GATE_MARKER: u32 = 0x5347_4154;
const NODE_INPUT_SCALE_MARKER: u32 = 0x4e49_5343;
const TRANSIENT_MIX_MARKER: u32 = 0x5452_4d58;
const NODE_EXPERT_GROUP_MARKER: u32 = 0x4e45_5850;
const TRANSIENT_HIDDEN_RATIO: f32 = 0.2;
const LALA_MAGIC: &[u8; 8] = b"LALA0001";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    pub src: usize,
    pub dst: usize,
}

#[derive(Debug)]
pub struct VelocityConfig {
    pub nodes: usize,
    pub max_degree: usize,
    pub max_edges: usize,
    pub hidden_dim: usize,
    pub persistent_dim: usize,
    pub transient_dim: usize,
    pub graph_blocks: usize,
    pub node_expert_groups: usize,
}

impl Default for VelocityConfig {
    fn default() -> Self {
        Self {
            nodes: GRAPH_NODES,
            max_degree: MAX_DEGREE,
            max_edges: MAX_EDGES,
            hidden_dim: HIDDEN_DIM,
            persistent_dim: PERSISTENT_DIM,
            transient_dim: TRANSIENT_DIM,
            graph_blocks: GRAPH_BLOCKS,
            node_expert_groups: 1,
        }
    }
}

pub fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn initialize_readout_weights(config: &VelocityConfig) -> Vec<f32> {
    let input_dim = config.nodes * config.transient_dim;
    let limit = (6.0 / (input_dim + config.hidden_dim) as f32).sqrt();
    let mut weights = vec![0.0; config.hidden_dim * input_dim];
    let mut rng = SeededRng::new(0x7265_6164_6f75_7421);
    for weight in &mut weights {
        *weight = rng.range_f32(-limit, limit);
    }
    weights
}

fn legacy_readout_weights(config: &VelocityConfig) -> Vec<f32> {
    let input_dim = config.nodes * config.transient_dim;
    let mut weights = vec![0.0; config.hidden_dim * input_dim];
    for output_dimension in 0..config.hidden_dim {
        for node in 0..config.nodes {
            let input_dimension =
                node * config.transient_dim + output_dimension % config.transient_dim;
            weights[output_dimension * input_dim + input_dimension] = 1.0;
        }
    }
    weights
}

fn mean_absolute_value(weights: &[f32]) -> f32 {
    if weights.len() >= PARALLEL_MIN_WORK {
        weights.par_iter().map(|weight| weight.abs()).sum::<f32>() / weights.len() as f32
    } else if weights.is_empty() {
        0.0
    } else {
        weights.iter().map(|weight| weight.abs()).sum::<f32>() / weights.len() as f32
    }
}

#[inline]
fn ternary_weight(weight: f32, scale: f32) -> f32 {
    if scale <= 0.0 {
        0.0
    } else if weight >= 0.5 * scale {
        scale
    } else if weight <= -0.5 * scale {
        -scale
    } else {
        0.0
    }
}

pub fn create_sparse_graph(nodes: usize, max_degree: usize) -> Vec<Edge> {
    let mut edges = Vec::with_capacity(nodes * max_degree);

    for src in 0..nodes {
        for hop in 1..=max_degree {
            edges.push(Edge {
                src,
                dst: (src + hop) % nodes,
            });
        }
    }

    edges
}

struct TrainingTrace {
    token: usize,
    input: Vec<f32>,
    target: usize,
    transient: Vec<f32>,
    node_features: Vec<f32>,
    edge_gates: Vec<f32>,
    aggregated: Vec<f32>,
    persistent_before: Vec<f32>,
    projected: Vec<f32>,
    write_gate: Vec<f32>,
    candidate: Vec<f32>,
}

impl TrainingTrace {
    fn capture(session: &VelocitySession, target: usize) -> Self {
        Self {
            token: session.fwd_token,
            target,
            input: session.fwd_input.clone(),
            transient: session.transient.clone(),
            node_features: session.fwd_node_features.clone(),
            edge_gates: session.fwd_edge_gates.clone(),
            aggregated: session.fwd_aggregated.clone(),
            persistent_before: session.fwd_persistent_before.clone(),
            projected: session.fwd_projected.clone(),
            write_gate: session.fwd_write_gate.clone(),
            candidate: session.fwd_candidate.clone(),
        }
    }

    fn restore(&self, session: &mut VelocitySession) {
        session.fwd_token = self.token;
        session.fwd_input.copy_from_slice(&self.input);
        session.transient.copy_from_slice(&self.transient);
        session
            .fwd_node_features
            .copy_from_slice(&self.node_features);
        session.fwd_edge_gates.copy_from_slice(&self.edge_gates);
        session.fwd_aggregated.copy_from_slice(&self.aggregated);
        session
            .fwd_persistent_before
            .copy_from_slice(&self.persistent_before);
        session.fwd_projected.copy_from_slice(&self.projected);
        session.fwd_write_gate.copy_from_slice(&self.write_gate);
        session.fwd_candidate.copy_from_slice(&self.candidate);
    }
}

pub struct VelocitySession {
    config: VelocityConfig,
    graph: Vec<Edge>,
    tokenizer: ByteBpeTokenizer,
    recent_tokens: Vec<usize>,
    pub embeddings: Vec<f32>,
    output_weights: Vec<f32>,
    readout_weights: Vec<f32>,
    node_bias: Vec<f32>,
    node_input_scale: Vec<f32>,
    transient_hidden_ratio: f32,
    ternary_qat: bool,
    state_update_scale: f32,
    embedding_scale: f32,
    output_scale: f32,
    readout_scale: f32,
    update_scale: f32,
    state_gate_scale: f32,
    gate_scale: f32,
    message_scale: f32,
    inference_readout_cache: Option<PackedTernaryMatrix>,
    inference_output_cache: Option<PackedTernaryMatrix>,
    inference_update_cache: Option<Vec<PackedTernaryMatrix>>,
    inference_state_gate_cache: Option<Vec<PackedTernaryMatrix>>,
    packed_state_inference: bool,
    state_update_input: Vec<f32>,
    state_quantized_input: Vec<i8>,
    state_update_candidate: Vec<f32>,
    state_update_gate: Vec<f32>,
    adam_step: usize,
    cuda_training: bool,
    pub persistent: Vec<f32>,
    pub transient: Vec<f32>,
    pub edge_gates: Vec<f32>,
    pub aggregated: Vec<f32>,
    pub node_features: Vec<f32>,
    input_similarities: Vec<f32>,
    next_persistent: Vec<f32>,
    messages: Vec<f32>,
    gate_weights: Vec<f32>,
    message_weights: Vec<f32>,
    update_weights: Vec<f32>,
    state_gate_weights: Vec<f32>,
    bptt_gate_grad: Vec<f32>,
    bptt_message_grad: Vec<f32>,
    bptt_update_grad: Vec<f32>,
    bptt_state_gate_grad: Vec<f32>,
    bptt_embed_grad: Vec<f32>,
    bptt_output_grad: Vec<f32>,
    bptt_readout_grad: Vec<f32>,
    bptt_node_bias_grad: Vec<f32>,
    bptt_node_input_scale_grad: Vec<f32>,
    bptt_gate_adam_first: Vec<f32>,
    bptt_gate_adam_second: Vec<f32>,
    bptt_message_adam_first: Vec<f32>,
    bptt_message_adam_second: Vec<f32>,
    bptt_update_adam_first: Vec<f32>,
    bptt_update_adam_second: Vec<f32>,
    bptt_state_gate_adam_first: Vec<f32>,
    bptt_state_gate_adam_second: Vec<f32>,
    bptt_embed_adam_first: Vec<f32>,
    bptt_embed_adam_second: Vec<f32>,
    bptt_output_adam_first: Vec<f32>,
    bptt_output_adam_second: Vec<f32>,
    bptt_readout_adam_first: Vec<f32>,
    bptt_readout_adam_second: Vec<f32>,
    bptt_node_bias_adam_first: Vec<f32>,
    bptt_node_bias_adam_second: Vec<f32>,
    bptt_node_input_scale_adam_first: Vec<f32>,
    bptt_node_input_scale_adam_second: Vec<f32>,
    pending_embedding_tokens: Vec<usize>,
    fwd_token: usize,
    fwd_input: Vec<f32>,
    fwd_node_features: Vec<f32>,
    fwd_edge_gates: Vec<f32>,
    fwd_aggregated: Vec<f32>,
    fwd_persistent_before: Vec<f32>,
    fwd_next_persistent: Vec<f32>,
    fwd_projected: Vec<f32>,
    fwd_write_gate: Vec<f32>,
    fwd_candidate: Vec<f32>,
}

impl VelocitySession {
    pub fn import_lfm_state_weights(&mut self, path: &std::path::Path) -> io::Result<()> {
        let bytes = std::fs::read(path)?;
        if bytes.len() % 4 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "LFM state weight file must contain little-endian f32 values",
            ));
        }
        let expected = self.update_weights.len();
        if bytes.len() != expected * 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "LFM state weight file has {} values; expected {}",
                    bytes.len() / 4,
                    expected,
                ),
            ));
        }
        let mut imported = Vec::with_capacity(expected);
        for chunk in bytes.chunks_exact(4) {
            imported.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let rms = (imported.iter().map(|value| value * value).sum::<f32>()
            / imported.len().max(1) as f32)
            .sqrt();
        if !rms.is_finite() || rms <= f32::EPSILON {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "LFM state weights have invalid or zero RMS",
            ));
        }
        let target_scale = (6.0
            / (self.config.hidden_dim + 2 * self.config.persistent_dim) as f32)
            .sqrt();
        for weight in &mut imported {
            *weight = (*weight / rms * target_scale).clamp(-1.0, 1.0);
        }
        self.update_weights.copy_from_slice(&imported);
        self.state_gate_weights.copy_from_slice(&imported);
        self.update_scale = mean_absolute_value(&self.update_weights);
        self.state_gate_scale = mean_absolute_value(&self.state_gate_weights);
        Ok(())
    }

    pub fn set_node_expert_groups(&mut self, groups: usize) -> io::Result<()> {
        if groups == 0 || groups > self.config.nodes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "node expert groups must be between 1 and the number of nodes",
            ));
        }
        if groups == self.config.node_expert_groups {
            return Ok(());
        }
        if self.config.node_expert_groups != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "changing an already grouped model is not supported",
            ));
        }

        let graph_blocks = self.config.graph_blocks;
        let block_width =
            self.config.persistent_dim * (self.config.hidden_dim + self.config.persistent_dim);
        let expand = |values: &[f32]| {
            let mut expanded = vec![0.0; graph_blocks * groups * block_width];
            for block in 0..graph_blocks {
                let source = &values[block * block_width..(block + 1) * block_width];
                for group in 0..groups {
                    let start = (block * groups + group) * block_width;
                    expanded[start..start + block_width].copy_from_slice(source);
                }
            }
            expanded
        };
        let expand_with_noise = |values: &[f32]| {
            let mut expanded = expand(values);
            let noise_seed = values
                .iter()
                .take(4)
                .fold(0x6e6f_6973_u64, |acc, &v| acc.wrapping_add(v.to_bits() as u64));
            let mut noise_rng = SeededRng::new(noise_seed);
            for block in 0..graph_blocks {
                for group in 1..groups {
                    let start = (block * groups + group) * block_width;
                    let dest = &mut expanded[start..start + block_width];
                    for weight in dest.iter_mut() {
                        *weight += noise_rng.range_f32(-0.001, 0.001);
                    }
                }
            }
            expanded
        };
        self.update_weights = expand_with_noise(&self.update_weights);
        self.state_gate_weights = expand_with_noise(&self.state_gate_weights);
        self.bptt_update_grad = vec![0.0; self.update_weights.len()];
        self.bptt_state_gate_grad = vec![0.0; self.state_gate_weights.len()];
        self.bptt_update_adam_first = expand(&self.bptt_update_adam_first);
        self.bptt_update_adam_second = expand(&self.bptt_update_adam_second);
        self.bptt_state_gate_adam_first = expand(&self.bptt_state_gate_adam_first);
        self.bptt_state_gate_adam_second = expand(&self.bptt_state_gate_adam_second);
        self.config.node_expert_groups = groups;
        self.refresh_quantization_scales();
        Ok(())
    }

    pub fn new(config: VelocityConfig) -> Self {
        let persistent_len = config.nodes * config.persistent_dim;
        let transient_len = config.nodes * config.transient_dim;
        let feature_len = config.nodes * config.hidden_dim;
        let readout_len = config.hidden_dim * transient_len;
        let graph = create_sparse_graph(config.nodes, config.max_degree);
        let graph_edge_count = graph.len();
        let blocks = config.graph_blocks;
        let mut gate_weights = vec![0.0; blocks * graph_edge_count];
        let mut message_weights = vec![0.0; blocks * graph_edge_count];
        let update_weight_count =
            config.persistent_dim * (config.hidden_dim + config.persistent_dim);
        let groups = config.node_expert_groups;
        let mut update_weights = vec![0.0; blocks * groups * update_weight_count];
        let mut embeddings = vec![0.0; VOCAB_SIZE * config.hidden_dim];
        let adam_len = VOCAB_SIZE * config.hidden_dim;
        let mut gate_rng = SeededRng::new(0x6761_7465_7765_6967);
        let mut message_rng = SeededRng::new(0x6d65_7373_6167_6573);
        let mut update_rng = SeededRng::new(0x7570_6461_7465_7765);
        let mut embedding_rng = SeededRng::new(0x656d_6265_6464_696e);

        for block in 0..blocks {
            let gate_offset = block * graph_edge_count;
            let msg_offset = block * graph_edge_count;
            let upd_offset = block * groups * update_weight_count;
            for weight in &mut gate_weights[gate_offset..gate_offset + graph_edge_count] {
                *weight = gate_rng.range_f32(-0.016, 0.016);
            }
            for weight in &mut message_weights[msg_offset..msg_offset + graph_edge_count] {
                *weight = message_rng.range_f32(0.61, 0.69);
            }
            let update_limit =
                (6.0 / (config.hidden_dim + 2 * config.persistent_dim) as f32).sqrt();
            for group in 0..groups {
                let group_offset = upd_offset + group * update_weight_count;
                for weight in &mut update_weights[group_offset..group_offset + update_weight_count]
                {
                    *weight = update_rng.range_f32(-update_limit, update_limit);
                }
            }
        }
        let state_gate_weights = update_weights.clone();
        let embedding_limit = (3.0 / config.hidden_dim as f32).sqrt();
        for value in &mut embeddings {
            *value = embedding_rng.range_f32(-embedding_limit, embedding_limit);
        }
        let mut node_bias = vec![0.0; feature_len];
        let mut node_bias_rng = SeededRng::new(0x6e6f_6465_6269_6173);
        for value in &mut node_bias {
            *value = node_bias_rng.range_f32(-0.002, 0.002);
        }
        let mut node_input_scale = vec![1.0; feature_len];
        let mut node_input_scale_rng = SeededRng::new(0x6e6f_6465_7363_616c);
        for value in &mut node_input_scale {
            let sign = if node_input_scale_rng.range_f32(-1.0, 1.0) < 0.0 {
                -1.0
            } else {
                1.0
            };
            *value = sign * node_input_scale_rng.range_f32(0.5, 1.5);
        }

        let update_weight_count =
            config.persistent_dim * (config.hidden_dim + config.persistent_dim);
        let hidden_dim = config.hidden_dim;
        let bptt_gate_len = blocks * graph_edge_count;
        let bptt_msg_len = blocks * graph_edge_count;
        let bptt_upd_len = blocks * groups * update_weight_count;
        let mut session = Self {
            graph,
            tokenizer: ByteBpeTokenizer::default(),
            recent_tokens: Vec::with_capacity(64),
            output_weights: embeddings.clone(),
            embeddings,
            readout_weights: initialize_readout_weights(&config),
            node_bias,
            node_input_scale,
            transient_hidden_ratio: TRANSIENT_HIDDEN_RATIO,
            ternary_qat: false,
            state_update_scale: STATE_UPDATE_SCALE,
            embedding_scale: 0.0,
            output_scale: 0.0,
            readout_scale: 0.0,
            update_scale: 0.0,
            state_gate_scale: 0.0,
            gate_scale: 0.0,
            message_scale: 0.0,
            inference_readout_cache: None,
            inference_output_cache: None,
            inference_update_cache: None,
            inference_state_gate_cache: None,
            packed_state_inference: false,
            state_update_input: vec![0.0; config.hidden_dim + config.persistent_dim],
            state_quantized_input: vec![0; config.hidden_dim + config.persistent_dim],
            state_update_candidate: vec![0.0; config.persistent_dim],
            state_update_gate: vec![0.0; config.persistent_dim],
            adam_step: 0,
            cuda_training: false,
            persistent: vec![0.0; persistent_len],
            transient: vec![0.0; transient_len],
            edge_gates: vec![0.0; graph_edge_count],
            aggregated: vec![0.0; persistent_len],
            node_features: vec![0.0; feature_len],
            input_similarities: vec![0.0; graph_edge_count],
            next_persistent: vec![0.0; persistent_len],
            messages: vec![0.0; persistent_len],
            gate_weights,
            message_weights,
            update_weights,
            state_gate_weights,
            config,
            bptt_gate_grad: vec![0.0; bptt_gate_len],
            bptt_message_grad: vec![0.0; bptt_msg_len],
            bptt_update_grad: vec![0.0; bptt_upd_len],
            bptt_state_gate_grad: vec![0.0; bptt_upd_len],
            bptt_embed_grad: vec![0.0; adam_len],
            bptt_output_grad: vec![0.0; adam_len],
            bptt_readout_grad: vec![0.0; readout_len],
            bptt_node_bias_grad: vec![0.0; feature_len],
            bptt_node_input_scale_grad: vec![0.0; feature_len],
            bptt_gate_adam_first: vec![0.0; bptt_gate_len],
            bptt_gate_adam_second: vec![0.0; bptt_gate_len],
            bptt_message_adam_first: vec![0.0; bptt_msg_len],
            bptt_message_adam_second: vec![0.0; bptt_msg_len],
            bptt_update_adam_first: vec![0.0; bptt_upd_len],
            bptt_update_adam_second: vec![0.0; bptt_upd_len],
            bptt_state_gate_adam_first: vec![0.0; bptt_upd_len],
            bptt_state_gate_adam_second: vec![0.0; bptt_upd_len],
            bptt_embed_adam_first: vec![0.0; adam_len],
            bptt_embed_adam_second: vec![0.0; adam_len],
            bptt_output_adam_first: vec![0.0; adam_len],
            bptt_output_adam_second: vec![0.0; adam_len],
            bptt_readout_adam_first: vec![0.0; readout_len],
            bptt_readout_adam_second: vec![0.0; readout_len],
            bptt_node_bias_adam_first: vec![0.0; feature_len],
            bptt_node_bias_adam_second: vec![0.0; feature_len],
            bptt_node_input_scale_adam_first: vec![0.0; feature_len],
            bptt_node_input_scale_adam_second: vec![0.0; feature_len],
            pending_embedding_tokens: Vec::new(),
            fwd_token: usize::MAX,
            fwd_input: vec![0.0; hidden_dim],
            fwd_node_features: vec![0.0; feature_len],
            fwd_edge_gates: vec![0.0; blocks * graph_edge_count],
            fwd_aggregated: vec![0.0; blocks * persistent_len],
            fwd_persistent_before: vec![0.0; blocks * persistent_len],
            fwd_next_persistent: vec![0.0; blocks * persistent_len],
            fwd_projected: vec![0.0; blocks * persistent_len],
            fwd_write_gate: vec![0.0; blocks * persistent_len],
            fwd_candidate: vec![0.0; blocks * persistent_len],
        };
        session.refresh_quantization_scales();
        session
    }

    fn refresh_quantization_scales(&mut self) {
        let active_weight_count = self.tokenizer.vocab_size() * self.config.hidden_dim;
        self.embedding_scale = mean_absolute_value(&self.embeddings[..active_weight_count]);
        self.output_scale = mean_absolute_value(&self.output_weights[..active_weight_count]);
        self.readout_scale = mean_absolute_value(&self.readout_weights);
        self.update_scale = mean_absolute_value(&self.update_weights);
        self.state_gate_scale = mean_absolute_value(&self.state_gate_weights);
        self.gate_scale = mean_absolute_value(&self.gate_weights);
        self.message_scale = mean_absolute_value(&self.message_weights);
        if self.ternary_qat {
            let transient_len = self.config.nodes * self.config.transient_dim;
            self.inference_readout_cache = PackedTernaryMatrix::from_f32(
                self.config.hidden_dim,
                transient_len,
                &self.readout_weights,
            )
            .ok();
            let active_output_len = self.tokenizer.vocab_size() * self.config.hidden_dim;
            self.inference_output_cache = PackedTernaryMatrix::from_f32(
                self.tokenizer.vocab_size(),
                self.config.hidden_dim,
                &self.output_weights[..active_output_len],
            )
            .ok();
        } else {
            self.inference_readout_cache = None;
            self.inference_output_cache = None;
        }
        self.refresh_packed_state_cache();
    }

    fn refresh_packed_state_cache(&mut self) {
        if !self.ternary_qat || !self.packed_state_inference {
            self.inference_update_cache = None;
            self.inference_state_gate_cache = None;
            return;
        }
        let matrix_len =
            self.config.persistent_dim * (self.config.hidden_dim + self.config.persistent_dim);
        if matrix_len == 0
            || self.update_weights.len() % matrix_len != 0
            || self.state_gate_weights.len() % matrix_len != 0
        {
            self.inference_update_cache = None;
            self.inference_state_gate_cache = None;
            return;
        }
        self.inference_update_cache = self
            .update_weights
            .chunks_exact(matrix_len)
            .map(|weights| {
                PackedTernaryMatrix::from_f32_with_scale(
                    self.config.persistent_dim,
                    self.config.hidden_dim + self.config.persistent_dim,
                    weights,
                    self.update_scale,
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .ok();
        self.inference_state_gate_cache = self
            .state_gate_weights
            .chunks_exact(matrix_len)
            .map(|weights| {
                PackedTernaryMatrix::from_f32_with_scale(
                    self.config.persistent_dim,
                    self.config.hidden_dim + self.config.persistent_dim,
                    weights,
                    self.state_gate_scale,
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .ok();
    }

    fn quantized_weight(&self, weight: f32, scale: f32) -> f32 {
        if self.ternary_qat {
            ternary_weight(weight, scale)
        } else {
            weight
        }
    }

    pub fn set_ternary_qat(&mut self, enabled: bool) {
        self.ternary_qat = enabled;
        self.refresh_quantization_scales();
    }

    pub fn set_packed_state_inference(&mut self, enabled: bool) {
        self.packed_state_inference = enabled;
        self.refresh_packed_state_cache();
    }

    pub fn set_state_update_scale(&mut self, scale: f32) -> Result<(), String> {
        let maximum = LEGACY_STATE_UPDATE_SCALE * self.config.graph_blocks as f32;
        if !scale.is_finite() || !(0.0..=maximum).contains(&scale) {
            return Err(format!(
                "recurrent state update scale must be finite and between 0 and {maximum}"
            ));
        }
        self.state_update_scale = scale;
        Ok(())
    }

    pub fn set_transient_hidden_ratio(&mut self, ratio: f32) -> Result<(), String> {
        if !ratio.is_finite() || !(0.0..=1.0).contains(&ratio) {
            return Err("transient hidden ratio must be finite and between 0 and 1".to_string());
        }
        self.transient_hidden_ratio = ratio;
        Ok(())
    }

    pub fn ternary_qat_enabled(&self) -> bool {
        self.ternary_qat
    }

    pub fn upgrade_recurrent_state_for_training(&mut self) {
        self.state_update_scale = STATE_UPDATE_SCALE;
        self.reset();
    }

    #[cfg(feature = "cuda")]
    pub fn enable_cuda_training(&mut self) {
        self.cuda_training = true;
    }

    pub fn reset(&mut self) {
        self.recent_tokens.clear();
        self.fwd_token = usize::MAX;
        self.persistent.fill(0.0);
        self.transient.fill(0.0);
        self.edge_gates.fill(0.0);
        self.aggregated.fill(0.0);
        self.node_features.fill(0.0);
        self.input_similarities.fill(0.0);
        self.next_persistent.fill(0.0);
        self.messages.fill(0.0);
        self.bptt_gate_grad.fill(0.0);
        self.bptt_message_grad.fill(0.0);
        self.bptt_update_grad.fill(0.0);
        self.bptt_state_gate_grad.fill(0.0);
        self.bptt_embed_grad.fill(0.0);
        self.bptt_output_grad.fill(0.0);
        self.bptt_readout_grad.fill(0.0);
        self.bptt_node_bias_grad.fill(0.0);
        self.bptt_node_input_scale_grad.fill(0.0);
        self.pending_embedding_tokens.clear();
        self.fwd_input.fill(0.0);
        self.fwd_node_features.fill(0.0);
        self.fwd_edge_gates.fill(0.0);
        self.fwd_aggregated.fill(0.0);
        self.fwd_persistent_before.fill(0.0);
        self.fwd_next_persistent.fill(0.0);
        self.fwd_projected.fill(0.0);
        self.fwd_write_gate.fill(0.0);
        self.fwd_candidate.fill(0.0);
    }

    pub fn forward(&mut self, input: &[f32]) {
        assert_eq!(
            input.len(),
            self.config.hidden_dim,
            "input length must equal hidden_dim"
        );

        self.transient.fill(0.0);
        self.aggregated.fill(0.0);
        self.messages.fill(0.0);
        self.fwd_input.copy_from_slice(input);
        let state_update_scale = self.state_update_scale / self.config.graph_blocks.max(1) as f32;

        for node in 0..self.config.nodes {
            let feature_offset = node * self.config.hidden_dim;
            for (dimension, value) in input.iter().enumerate() {
                let feature_index = feature_offset + dimension;
                let scaled = *value * self.node_input_scale[feature_index]
                    + self.node_bias[feature_offset + dimension];
                self.node_features[feature_index] = scaled;
                self.fwd_node_features[feature_index] = scaled;
            }
        }

        debug_assert_eq!(self.graph.len(), self.config.max_edges);

        for (edge_index, edge) in self.graph.iter().enumerate() {
            let src_features = edge.src * self.config.hidden_dim;
            let dst_features = edge.dst * self.config.hidden_dim;
            let mut input_similarity = 0.0;
            for dimension in 0..self.config.hidden_dim {
                input_similarity += self.node_features[src_features + dimension]
                    * self.node_features[dst_features + dimension];
            }
            self.input_similarities[edge_index] = input_similarity / self.config.hidden_dim as f32;
        }

        for block in 0..self.config.graph_blocks {
            let persistent_trace_offset = block * self.config.nodes * self.config.persistent_dim;
            let block_persistent = &self.persistent;
            self.fwd_persistent_before
                [persistent_trace_offset..persistent_trace_offset + block_persistent.len()]
                .copy_from_slice(block_persistent);
            let gate_offset = block * self.config.max_edges;
            let msg_offset = block * self.config.max_edges;
            let update_weight_count =
                self.config.persistent_dim * (self.config.hidden_dim + self.config.persistent_dim);

            self.aggregated.fill(0.0);

            for (edge_index, edge) in self.graph.iter().enumerate() {
                let src_persistent = edge.src * self.config.persistent_dim;
                let dst_persistent = edge.dst * self.config.persistent_dim;

                let mut persistent_similarity = 0.0;
                for dimension in 0..self.config.persistent_dim {
                    persistent_similarity += self.persistent[src_persistent + dimension]
                        * self.persistent[dst_persistent + dimension];
                }

                let gate = sigmoid(
                    persistent_similarity * 0.01
                        + self.input_similarities[edge_index]
                        + self.quantized_weight(
                            self.gate_weights[gate_offset + edge_index],
                            self.gate_scale,
                        ),
                );
                self.edge_gates[edge_index] = gate;
                self.fwd_edge_gates[block * self.config.max_edges + edge_index] = gate;

                for dimension in 0..self.config.persistent_dim {
                    let message = gate
                        * self.quantized_weight(
                            self.message_weights[msg_offset + edge_index],
                            self.message_scale,
                        )
                        * self.persistent[src_persistent + dimension];
                    let offset = dst_persistent + dimension;
                    self.aggregated[offset] += message;
                }
            }
            self.fwd_aggregated[persistent_trace_offset
                ..persistent_trace_offset + self.config.nodes * self.config.persistent_dim]
                .copy_from_slice(&self.aggregated);

            self.next_persistent.copy_from_slice(&self.persistent);
            for node in 0..self.config.nodes {
                let persistent_offset = node * self.config.persistent_dim;
                let feature_offset = node * self.config.hidden_dim;
                let group = node * self.config.node_expert_groups / self.config.nodes;
                let upd_offset =
                    (block * self.config.node_expert_groups + group) * update_weight_count;
                let use_packed_state = self.packed_state_inference
                    && self.inference_update_cache.is_some()
                    && self.inference_state_gate_cache.is_some();
                if use_packed_state {
                    let hidden_end = self.config.hidden_dim;
                    self.state_update_input[..hidden_end].copy_from_slice(
                        &self.node_features[feature_offset..feature_offset + hidden_end],
                    );
                    self.state_update_input[hidden_end..].copy_from_slice(
                        &self.aggregated
                            [persistent_offset..persistent_offset + self.config.persistent_dim],
                    );
                    let input_scale = PackedTernaryMatrix::quantize_activations_into(
                        &self.state_update_input,
                        &mut self.state_quantized_input,
                    )
                    .expect("state-update activation dimensions must match");
                    let cache_index = block * self.config.node_expert_groups + group;
                    self.inference_update_cache.as_ref().unwrap()[cache_index]
                        .matvec_quantized_into(
                            &self.state_quantized_input,
                            input_scale,
                            &mut self.state_update_candidate,
                        )
                        .expect("state-update cache dimensions must match");
                    self.inference_state_gate_cache.as_ref().unwrap()[cache_index]
                        .matvec_quantized_into(
                            &self.state_quantized_input,
                            input_scale,
                            &mut self.state_update_gate,
                        )
                        .expect("state-gate cache dimensions must match");
                }

                for dimension in 0..self.config.persistent_dim {
                    let (mut candidate_projected, mut gate_projected) = if use_packed_state {
                        (
                            self.state_update_candidate[dimension],
                            self.state_update_gate[dimension],
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    if !use_packed_state {
                        for hidden in 0..self.config.hidden_dim {
                            let weight_index = upd_offset
                                + dimension * (self.config.hidden_dim + self.config.persistent_dim)
                                + hidden;
                            let input = self.node_features[feature_offset + hidden];
                            candidate_projected += self.quantized_weight(
                                self.update_weights[weight_index],
                                self.update_scale,
                            ) * input;
                            gate_projected += self.quantized_weight(
                                self.state_gate_weights[weight_index],
                                self.state_gate_scale,
                            ) * input;
                        }
                        for persistent in 0..self.config.persistent_dim {
                            let weight_index = upd_offset
                                + dimension * (self.config.hidden_dim + self.config.persistent_dim)
                                + self.config.hidden_dim
                                + persistent;
                            let aggregate = self.aggregated[persistent_offset + persistent];
                            candidate_projected += self.quantized_weight(
                                self.update_weights[weight_index],
                                self.update_scale,
                            ) * aggregate;
                            gate_projected += self.quantized_weight(
                                self.state_gate_weights[weight_index],
                                self.state_gate_scale,
                            ) * aggregate;
                        }
                    }

                    let previous = self.persistent[persistent_offset + dimension];
                    let write_gate = sigmoid(gate_projected);
                    let update_rate = state_update_scale * write_gate;
                    let candidate = candidate_projected.tanh();
                    let next_val = (1.0 - update_rate) * previous + update_rate * candidate;
                    self.next_persistent[persistent_offset + dimension] = next_val;

                    self.fwd_projected[persistent_trace_offset + persistent_offset + dimension] =
                        candidate_projected;
                    self.fwd_write_gate[persistent_trace_offset + persistent_offset + dimension] =
                        write_gate;
                    self.fwd_candidate[persistent_trace_offset + persistent_offset + dimension] =
                        candidate;
                    self.fwd_next_persistent
                        [persistent_trace_offset + persistent_offset + dimension] = next_val;

                    let transient_offset = node * self.config.transient_dim + dimension.min(31);
                    if dimension < self.config.transient_dim {
                        let hidden = self.node_features[feature_offset + dimension];
                        let persistent = self.next_persistent[persistent_offset + dimension];
                        let hidden_ratio = self.transient_hidden_ratio;
                        self.transient[transient_offset] =
                            hidden_ratio * hidden + (1.0 - hidden_ratio) * persistent;
                    }
                }
            }
            self.persistent.copy_from_slice(&self.next_persistent);
        }
    }

    pub fn edge_count(&self) -> usize {
        self.graph.len()
    }

    pub fn graph_nodes(&self) -> usize {
        self.config.nodes
    }

    pub fn node_expert_groups(&self) -> usize {
        self.config.node_expert_groups
    }

    pub fn active_parameter_count(&self) -> usize {
        2 * self.tokenizer.vocab_size() * self.config.hidden_dim
            + self.readout_weights.len()
            + self.gate_weights.len()
            + self.message_weights.len()
            + self.update_weights.len()
            + self.state_gate_weights.len()
            + self.node_bias.len()
            + self.node_input_scale.len()
    }

    pub fn allocated_parameter_count(&self) -> usize {
        self.embeddings.len()
            + self.output_weights.len()
            + self.readout_weights.len()
            + self.gate_weights.len()
            + self.message_weights.len()
            + self.update_weights.len()
            + self.state_gate_weights.len()
            + self.node_bias.len()
            + self.node_input_scale.len()
    }

    pub fn save_checkpoint(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        if !path.to_ascii_lowercase().ends_with(".lala") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "checkpoint path must use the .lala extension",
            )
            .into());
        }
        let mut buffer = Vec::new();

        buffer.extend_from_slice(&(self.config.nodes as u32).to_le_bytes());
        buffer.extend_from_slice(&(self.config.max_degree as u32).to_le_bytes());
        buffer.extend_from_slice(&(self.config.max_edges as u32).to_le_bytes());
        buffer.extend_from_slice(&(self.config.hidden_dim as u32).to_le_bytes());
        buffer.extend_from_slice(&(self.config.persistent_dim as u32).to_le_bytes());
        buffer.extend_from_slice(&(self.config.transient_dim as u32).to_le_bytes());
        buffer.extend_from_slice(&(self.config.graph_blocks as u32).to_le_bytes());
        buffer.extend_from_slice(&NODE_EXPERT_GROUP_MARKER.to_le_bytes());
        buffer.extend_from_slice(&(self.config.node_expert_groups as u32).to_le_bytes());
        buffer.extend_from_slice(&(self.tokenizer.merges.len() as u32).to_le_bytes());
        for (left, right) in &self.tokenizer.merges {
            buffer.extend_from_slice(&left.to_le_bytes());
            buffer.extend_from_slice(&right.to_le_bytes());
        }
        buffer.extend_from_slice(&(self.tokenizer.pieces.len() as u32).to_le_bytes());
        for piece in &self.tokenizer.pieces {
            buffer.extend_from_slice(&(piece.len() as u32).to_le_bytes());
            buffer.extend_from_slice(piece);
        }
        buffer.extend_from_slice(&0x544f4b4eu32.to_le_bytes());
        buffer.extend_from_slice(&u32::from(self.tokenizer.has_eos).to_le_bytes());
        fn write_f32_vec(buffer: &mut Vec<u8>, data: &[f32]) {
            buffer.extend_from_slice(&(data.len() as u32).to_le_bytes());
            for value in data {
                buffer.extend_from_slice(&value.to_le_bytes());
            }
        }
        write_f32_vec(&mut buffer, &self.embeddings);
        write_f32_vec(&mut buffer, &self.gate_weights);
        write_f32_vec(&mut buffer, &self.message_weights);
        write_f32_vec(&mut buffer, &self.update_weights);
        buffer.extend_from_slice(&0x4c4d4850u32.to_le_bytes());
        write_f32_vec(&mut buffer, &self.output_weights);
        buffer.extend_from_slice(&0x4e4f4445u32.to_le_bytes());
        write_f32_vec(&mut buffer, &self.node_bias);
        buffer.extend_from_slice(&(self.adam_step as u32).to_le_bytes());
        write_f32_vec(&mut buffer, &self.bptt_embed_adam_first);
        write_f32_vec(&mut buffer, &self.bptt_embed_adam_second);
        write_f32_vec(&mut buffer, &self.bptt_gate_adam_first);
        write_f32_vec(&mut buffer, &self.bptt_gate_adam_second);
        write_f32_vec(&mut buffer, &self.bptt_message_adam_first);
        write_f32_vec(&mut buffer, &self.bptt_message_adam_second);
        write_f32_vec(&mut buffer, &self.bptt_update_adam_first);
        write_f32_vec(&mut buffer, &self.bptt_update_adam_second);
        write_f32_vec(&mut buffer, &self.bptt_output_adam_first);
        write_f32_vec(&mut buffer, &self.bptt_output_adam_second);
        buffer.extend_from_slice(&0x4e4f4445u32.to_le_bytes());
        write_f32_vec(&mut buffer, &self.bptt_node_bias_adam_first);
        write_f32_vec(&mut buffer, &self.bptt_node_bias_adam_second);
        buffer.extend_from_slice(&0x52444f55u32.to_le_bytes());
        write_f32_vec(&mut buffer, &self.readout_weights);
        write_f32_vec(&mut buffer, &self.bptt_readout_adam_first);
        write_f32_vec(&mut buffer, &self.bptt_readout_adam_second);
        buffer.extend_from_slice(&0x51415454u32.to_le_bytes());
        buffer.extend_from_slice(&u32::from(self.ternary_qat).to_le_bytes());
        buffer.extend_from_slice(&STATE_UPDATE_MARKER.to_le_bytes());
        buffer.extend_from_slice(&self.state_update_scale.to_le_bytes());
        buffer.extend_from_slice(&STATE_GATE_MARKER.to_le_bytes());
        write_f32_vec(&mut buffer, &self.state_gate_weights);
        write_f32_vec(&mut buffer, &self.bptt_state_gate_adam_first);
        write_f32_vec(&mut buffer, &self.bptt_state_gate_adam_second);
        buffer.extend_from_slice(&NODE_INPUT_SCALE_MARKER.to_le_bytes());
        write_f32_vec(&mut buffer, &self.node_input_scale);
        write_f32_vec(&mut buffer, &self.bptt_node_input_scale_adam_first);
        write_f32_vec(&mut buffer, &self.bptt_node_input_scale_adam_second);
        buffer.extend_from_slice(&TRANSIENT_MIX_MARKER.to_le_bytes());
        buffer.extend_from_slice(&self.transient_hidden_ratio.to_le_bytes());

        let mut checkpoint = Vec::with_capacity(LALA_MAGIC.len() + 8 + buffer.len());
        checkpoint.extend_from_slice(LALA_MAGIC);
        checkpoint.extend_from_slice(&(buffer.len() as u64).to_le_bytes());
        checkpoint.extend_from_slice(&buffer);
        std::fs::write(path, &checkpoint)?;
        Ok(())
    }

    pub fn load_checkpoint(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let is_legacy = path.to_ascii_lowercase().ends_with(".velocity");
        if !path.to_ascii_lowercase().ends_with(".lala") && !is_legacy {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "checkpoint path must use the .lala or .velocity extension",
            )
            .into());
        }
        let checkpoint = std::fs::read(path)?;
        let has_lala_header = checkpoint.len() >= LALA_MAGIC.len() + 8
            && &checkpoint[..LALA_MAGIC.len()] == LALA_MAGIC;
        let data = if has_lala_header {
            let payload_len = u64::from_le_bytes(
                checkpoint[LALA_MAGIC.len()..LALA_MAGIC.len() + 8]
                    .try_into()
                    .unwrap(),
            ) as usize;
            if payload_len != checkpoint.len() - LALA_MAGIC.len() - 8 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid .lala checkpoint payload length",
                )
                .into());
            }
            &checkpoint[LALA_MAGIC.len() + 8..]
        } else if is_legacy {
            &checkpoint[..]
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported checkpoint format; expected .lala or raw .velocity",
            )
            .into());
        };
        let mut cursor = std::io::Cursor::new(data);

        fn read_u32(
            cursor: &mut std::io::Cursor<&[u8]>,
        ) -> Result<u32, Box<dyn std::error::Error>> {
            let mut bytes = [0u8; 4];
            cursor.read_exact(&mut bytes)?;
            Ok(u32::from_le_bytes(bytes))
        }

        fn read_f32_vec(
            cursor: &mut std::io::Cursor<&[u8]>,
        ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let len = read_u32(cursor)? as usize;
            let mut data = vec![0.0; len];
            let mut bytes = vec![0u8; len * 4];
            cursor.read_exact(&mut bytes)?;
            for (i, value) in data.iter_mut().enumerate() {
                let offset = i * 4;
                *value = f32::from_le_bytes([
                    bytes[offset],
                    bytes[offset + 1],
                    bytes[offset + 2],
                    bytes[offset + 3],
                ]);
            }
            Ok(data)
        }

        let nodes = read_u32(&mut cursor)? as usize;
        let max_degree = read_u32(&mut cursor)? as usize;
        let max_edges = read_u32(&mut cursor)? as usize;
        let hidden_dim = read_u32(&mut cursor)? as usize;
        let persistent_dim = read_u32(&mut cursor)? as usize;
        let transient_dim = read_u32(&mut cursor)? as usize;
        let graph_blocks = read_u32(&mut cursor)? as usize;
        let node_expert_groups = {
            let position = cursor.position() as usize;
            if position + 4 <= data.len()
                && u32::from_le_bytes([
                    data[position],
                    data[position + 1],
                    data[position + 2],
                    data[position + 3],
                ]) == NODE_EXPERT_GROUP_MARKER
            {
                let _marker = read_u32(&mut cursor)?;
                read_u32(&mut cursor)? as usize
            } else {
                1
            }
        };
        if nodes == 0 || node_expert_groups == 0 || node_expert_groups > nodes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint has invalid node expert group dimensions",
            )
            .into());
        }

        let config = VelocityConfig {
            nodes,
            max_degree,
            max_edges,
            hidden_dim,
            persistent_dim,
            transient_dim,
            graph_blocks,
            node_expert_groups,
        };
        let merge_count = read_u32(&mut cursor)? as usize;
        let mut merges = Vec::with_capacity(merge_count);
        for _ in 0..merge_count {
            let mut bytes = [0u8; 2];
            cursor.read_exact(&mut bytes)?;
            let left = u16::from_le_bytes(bytes);
            cursor.read_exact(&mut bytes)?;
            let right = u16::from_le_bytes(bytes);
            merges.push((left, right));
        }

        let piece_count = read_u32(&mut cursor)? as usize;
        let mut pieces = Vec::with_capacity(piece_count);
        for _ in 0..piece_count {
            let piece_len = read_u32(&mut cursor)? as usize;
            let mut piece = vec![0u8; piece_len];
            cursor.read_exact(&mut piece)?;
            pieces.push(piece);
        }

        let has_tokenizer_metadata = {
            let position = cursor.position() as usize;
            position + 4 <= data.len()
                && u32::from_le_bytes([
                    data[position],
                    data[position + 1],
                    data[position + 2],
                    data[position + 3],
                ]) == 0x544f4b4e
        };
        let has_eos = if has_tokenizer_metadata {
            let _marker = read_u32(&mut cursor)?;
            read_u32(&mut cursor)? != 0
        } else {
            false
        };
        let tokenizer = ByteBpeTokenizer::from_checkpoint_parts(merges, pieces, has_eos);

        let embeddings = read_f32_vec(&mut cursor)?;
        let gate_weights = read_f32_vec(&mut cursor)?;
        let message_weights = read_f32_vec(&mut cursor)?;
        let update_weights = read_f32_vec(&mut cursor)?;
        let has_output_head = {
            let position = cursor.position() as usize;
            position + 4 <= data.len()
                && u32::from_le_bytes([
                    data[position],
                    data[position + 1],
                    data[position + 2],
                    data[position + 3],
                ]) == 0x4c4d4850
        };
        let output_weights = if has_output_head {
            let _marker = read_u32(&mut cursor)?;
            read_f32_vec(&mut cursor)?
        } else {
            embeddings.clone()
        };
        let mut node_bias = vec![0.0; nodes * hidden_dim];
        for node in 0..nodes {
            for dimension in 0..hidden_dim {
                let phase = (node * 31 + dimension * 17) as f32;
                node_bias[node * hidden_dim + dimension] = phase.sin() * 0.002;
            }
        }
        let has_node_bias = {
            let position = cursor.position() as usize;
            position + 4 <= data.len()
                && u32::from_le_bytes([
                    data[position],
                    data[position + 1],
                    data[position + 2],
                    data[position + 3],
                ]) == 0x4e4f4445
        };
        if has_node_bias {
            let _marker = read_u32(&mut cursor)?;
            node_bias = read_f32_vec(&mut cursor)?;
        }
        let mut node_input_scale = vec![1.0; nodes * hidden_dim];
        for node in 0..nodes {
            for dimension in 0..hidden_dim {
                node_input_scale[node * hidden_dim + dimension] = 1.0 + (node as f32) * 0.001;
            }
        }
        let adam_step = read_u32(&mut cursor)? as usize;
        let bptt_embed_adam_first = read_f32_vec(&mut cursor)?;
        let bptt_embed_adam_second = read_f32_vec(&mut cursor)?;
        let bptt_gate_adam_first = read_f32_vec(&mut cursor)?;
        let bptt_gate_adam_second = read_f32_vec(&mut cursor)?;
        let bptt_message_adam_first = read_f32_vec(&mut cursor)?;
        let bptt_message_adam_second = read_f32_vec(&mut cursor)?;
        let bptt_update_adam_first = read_f32_vec(&mut cursor)?;
        let bptt_update_adam_second = read_f32_vec(&mut cursor)?;
        let (bptt_output_adam_first, bptt_output_adam_second) =
            if (cursor.position() as usize) < data.len() {
                (read_f32_vec(&mut cursor)?, read_f32_vec(&mut cursor)?)
            } else {
                (
                    vec![0.0; output_weights.len()],
                    vec![0.0; output_weights.len()],
                )
            };
        let (bptt_node_bias_adam_first, bptt_node_bias_adam_second) = {
            let position = cursor.position() as usize;
            let has_moments = position + 4 <= data.len()
                && u32::from_le_bytes([
                    data[position],
                    data[position + 1],
                    data[position + 2],
                    data[position + 3],
                ]) == 0x4e4f4445;
            if has_moments {
                let _marker = read_u32(&mut cursor)?;
                (read_f32_vec(&mut cursor)?, read_f32_vec(&mut cursor)?)
            } else {
                (vec![0.0; nodes * hidden_dim], vec![0.0; nodes * hidden_dim])
            }
        };

        let graph = create_sparse_graph(nodes, max_degree);
        let graph_edge_count = graph.len();
        let persistent_len = nodes * persistent_dim;
        let transient_len = nodes * transient_dim;
        let feature_len = nodes * hidden_dim;
        let readout_len = hidden_dim * transient_len;
        let (readout_weights, bptt_readout_adam_first, bptt_readout_adam_second) = {
            let position = cursor.position() as usize;
            let has_readout = position + 4 <= data.len()
                && u32::from_le_bytes([
                    data[position],
                    data[position + 1],
                    data[position + 2],
                    data[position + 3],
                ]) == 0x52444f55;
            if has_readout {
                let _marker = read_u32(&mut cursor)?;
                let weights = read_f32_vec(&mut cursor)?;
                let first = read_f32_vec(&mut cursor)?;
                let second = read_f32_vec(&mut cursor)?;
                if weights.len() != readout_len
                    || first.len() != readout_len
                    || second.len() != readout_len
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "checkpoint readout dimensions do not match model configuration",
                    )
                    .into());
                }
                (weights, first, second)
            } else {
                (
                    legacy_readout_weights(&config),
                    vec![0.0; readout_len],
                    vec![0.0; readout_len],
                )
            }
        };
        let ternary_qat = {
            let position = cursor.position() as usize;
            let has_quantization_metadata = position + 4 <= data.len()
                && u32::from_le_bytes([
                    data[position],
                    data[position + 1],
                    data[position + 2],
                    data[position + 3],
                ]) == 0x51415454;
            if has_quantization_metadata {
                let _marker = read_u32(&mut cursor)?;
                read_u32(&mut cursor)? != 0
            } else {
                false
            }
        };
        let state_update_scale = {
            let position = cursor.position() as usize;
            let has_state_update_metadata = position + 4 <= data.len()
                && u32::from_le_bytes([
                    data[position],
                    data[position + 1],
                    data[position + 2],
                    data[position + 3],
                ]) == STATE_UPDATE_MARKER;
            if has_state_update_metadata {
                let _marker = read_u32(&mut cursor)?;
                f32::from_bits(read_u32(&mut cursor)?)
            } else {
                LEGACY_STATE_UPDATE_SCALE * graph_blocks as f32
            }
        };
        if !state_update_scale.is_finite()
            || !(0.0..=LEGACY_STATE_UPDATE_SCALE * graph_blocks as f32)
                .contains(&state_update_scale)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint has an invalid recurrent state update scale",
            )
            .into());
        }
        let update_weight_count = persistent_dim * (hidden_dim + persistent_dim);
        let state_gate_adam_len = graph_blocks * config.node_expert_groups * update_weight_count;
        if update_weights.len() != state_gate_adam_len
            || bptt_update_adam_first.len() != state_gate_adam_len
            || bptt_update_adam_second.len() != state_gate_adam_len
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint state-update dimensions do not match model configuration",
            )
            .into());
        }
        let (state_gate_weights, bptt_state_gate_adam_first, bptt_state_gate_adam_second) = {
            let position = cursor.position() as usize;
            let has_state_gate_metadata = position + 4 <= data.len()
                && u32::from_le_bytes([
                    data[position],
                    data[position + 1],
                    data[position + 2],
                    data[position + 3],
                ]) == STATE_GATE_MARKER;
            if has_state_gate_metadata {
                let _marker = read_u32(&mut cursor)?;
                let weights = read_f32_vec(&mut cursor)?;
                let first = read_f32_vec(&mut cursor)?;
                let second = read_f32_vec(&mut cursor)?;
                if weights.len() != state_gate_adam_len
                    || first.len() != state_gate_adam_len
                    || second.len() != state_gate_adam_len
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "checkpoint state-gate dimensions do not match model configuration",
                    )
                    .into());
                }
                (weights, first, second)
            } else {
                (
                    update_weights.clone(),
                    vec![0.0; state_gate_adam_len],
                    vec![0.0; state_gate_adam_len],
                )
            }
        };
        let (node_input_scale, bptt_node_input_scale_adam_first, bptt_node_input_scale_adam_second) = {
            let position = cursor.position() as usize;
            let has_node_input_scale = position + 4 <= data.len()
                && u32::from_le_bytes([
                    data[position],
                    data[position + 1],
                    data[position + 2],
                    data[position + 3],
                ]) == NODE_INPUT_SCALE_MARKER;
            if has_node_input_scale {
                let _marker = read_u32(&mut cursor)?;
                let scales = read_f32_vec(&mut cursor)?;
                let first = read_f32_vec(&mut cursor)?;
                let second = read_f32_vec(&mut cursor)?;
                let expected_len = nodes * hidden_dim;
                if scales.len() != expected_len
                    || first.len() != expected_len
                    || second.len() != expected_len
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "checkpoint node-input-scale dimensions do not match model configuration",
                    )
                    .into());
                }
                (scales, first, second)
            } else {
                (
                    node_input_scale,
                    vec![0.0; nodes * hidden_dim],
                    vec![0.0; nodes * hidden_dim],
                )
            }
        };
        let transient_hidden_ratio = {
            let position = cursor.position() as usize;
            let has_transient_mix = position + 4 <= data.len()
                && u32::from_le_bytes([
                    data[position],
                    data[position + 1],
                    data[position + 2],
                    data[position + 3],
                ]) == TRANSIENT_MIX_MARKER;
            if has_transient_mix {
                let _marker = read_u32(&mut cursor)?;
                f32::from_bits(read_u32(&mut cursor)?)
            } else {
                0.5
            }
        };
        if !transient_hidden_ratio.is_finite() || !(0.0..=1.0).contains(&transient_hidden_ratio) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint has an invalid transient hidden ratio",
            )
            .into());
        }
        let adam_len = VOCAB_SIZE * hidden_dim;

        let mut session = Self {
            config,
            graph,
            tokenizer,
            recent_tokens: Vec::with_capacity(64),
            output_weights,
            embeddings,
            readout_weights,
            node_bias,
            node_input_scale,
            transient_hidden_ratio,
            ternary_qat,
            state_update_scale,
            embedding_scale: 0.0,
            output_scale: 0.0,
            readout_scale: 0.0,
            update_scale: 0.0,
            state_gate_scale: 0.0,
            gate_scale: 0.0,
            message_scale: 0.0,
            inference_readout_cache: None,
            inference_output_cache: None,
            inference_update_cache: None,
            inference_state_gate_cache: None,
            packed_state_inference: false,
            state_update_input: vec![0.0; hidden_dim + persistent_dim],
            state_quantized_input: vec![0; hidden_dim + persistent_dim],
            state_update_candidate: vec![0.0; persistent_dim],
            state_update_gate: vec![0.0; persistent_dim],
            adam_step,
            cuda_training: false,
            persistent: vec![0.0; persistent_len],
            transient: vec![0.0; transient_len],
            edge_gates: vec![0.0; graph_edge_count],
            aggregated: vec![0.0; persistent_len],
            node_features: vec![0.0; feature_len],
            input_similarities: vec![0.0; graph_edge_count],
            next_persistent: vec![0.0; persistent_len],
            messages: vec![0.0; persistent_len],
            gate_weights,
            message_weights,
            update_weights,
            state_gate_weights,
            bptt_gate_grad: vec![0.0; graph_blocks * graph_edge_count],
            bptt_message_grad: vec![0.0; graph_blocks * graph_edge_count],
            bptt_update_grad: vec![0.0; state_gate_adam_len],
            bptt_state_gate_grad: vec![0.0; state_gate_adam_len],
            bptt_embed_grad: vec![0.0; adam_len],
            bptt_output_grad: vec![0.0; adam_len],
            bptt_readout_grad: vec![0.0; readout_len],
            bptt_node_bias_grad: vec![0.0; feature_len],
            bptt_node_input_scale_grad: vec![0.0; feature_len],
            bptt_gate_adam_first,
            bptt_gate_adam_second,
            bptt_message_adam_first,
            bptt_message_adam_second,
            bptt_update_adam_first,
            bptt_update_adam_second,
            bptt_state_gate_adam_first,
            bptt_state_gate_adam_second,
            bptt_embed_adam_first,
            bptt_embed_adam_second,
            bptt_output_adam_first,
            bptt_output_adam_second,
            bptt_readout_adam_first,
            bptt_readout_adam_second,
            bptt_node_bias_adam_first,
            bptt_node_bias_adam_second,
            bptt_node_input_scale_adam_first,
            bptt_node_input_scale_adam_second,
            pending_embedding_tokens: Vec::new(),
            fwd_token: usize::MAX,
            fwd_input: vec![0.0; hidden_dim],
            fwd_node_features: vec![0.0; feature_len],
            fwd_edge_gates: vec![0.0; graph_blocks * graph_edge_count],
            fwd_aggregated: vec![0.0; graph_blocks * persistent_len],
            fwd_persistent_before: vec![0.0; graph_blocks * persistent_len],
            fwd_next_persistent: vec![0.0; graph_blocks * persistent_len],
            fwd_projected: vec![0.0; graph_blocks * persistent_len],
            fwd_write_gate: vec![0.0; graph_blocks * persistent_len],
            fwd_candidate: vec![0.0; graph_blocks * persistent_len],
        };
        session.refresh_quantization_scales();
        session.reset();
        Ok(session)
    }

    pub fn set_tokenizer(&mut self, tokenizer: ByteBpeTokenizer) {
        assert!(
            tokenizer.vocab_size() <= VOCAB_SIZE,
            "tokenizer vocabulary exceeds model vocabulary"
        );
        let optimizer_len = tokenizer.vocab_size() * self.config.hidden_dim;
        self.bptt_embed_grad = vec![0.0; optimizer_len];
        self.bptt_embed_adam_first = vec![0.0; optimizer_len];
        self.bptt_embed_adam_second = vec![0.0; optimizer_len];
        self.bptt_output_grad = vec![0.0; optimizer_len];
        self.bptt_output_adam_first = vec![0.0; optimizer_len];
        self.bptt_output_adam_second = vec![0.0; optimizer_len];
        self.pending_embedding_tokens.clear();
        for token in 0..tokenizer.vocab_size() {
            let offset = token * self.config.hidden_dim;
            self.output_weights[offset..offset + self.config.hidden_dim]
                .copy_from_slice(&self.embeddings[offset..offset + self.config.hidden_dim]);
        }
        self.adam_step = 0;
        self.tokenizer = tokenizer;
        if self.ternary_qat {
            self.refresh_quantization_scales();
        }
    }

    pub fn enable_eos_token(&mut self) {
        if self.tokenizer.has_eos {
            return;
        }
        let token = self.tokenizer.pieces.len();
        self.tokenizer.has_eos = true;
        let active_len = self.tokenizer.vocab_size() * self.config.hidden_dim;
        let offset = token * self.config.hidden_dim;
        self.output_weights[offset..offset + self.config.hidden_dim]
            .copy_from_slice(&self.embeddings[offset..offset + self.config.hidden_dim]);
        self.bptt_embed_grad.resize(active_len, 0.0);
        self.bptt_embed_adam_first.resize(active_len, 0.0);
        self.bptt_embed_adam_second.resize(active_len, 0.0);
        self.bptt_output_adam_first.resize(active_len, 0.0);
        self.bptt_output_adam_second.resize(active_len, 0.0);
        if self.ternary_qat {
            self.refresh_quantization_scales();
        }
    }

    pub fn tokenizer_vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    pub fn tokenizer(&self) -> &ByteBpeTokenizer {
        &self.tokenizer
    }

    pub fn eos_token_id(&self) -> Option<usize> {
        self.tokenizer.eos_id()
    }

    pub fn encode_text(&self, text: &str) -> Vec<usize> {
        self.tokenizer.encode(text)
    }

    pub fn decode_bytes(&self, tokens: &[usize]) -> String {
        self.tokenizer.decode(tokens)
    }

    pub fn token_embedding(&mut self, token: usize) -> Vec<f32> {
        assert!(
            token < self.tokenizer.vocab_size(),
            "token is outside the active vocabulary"
        );
        let offset = token * self.config.hidden_dim;
        self.embeddings[offset..offset + self.config.hidden_dim]
            .iter()
            .map(|weight| self.quantized_weight(*weight, self.embedding_scale))
            .collect()
    }

    pub fn forward_token(&mut self, token: usize) {
        self.recent_tokens.push(token);
        if self.recent_tokens.len() > 64 {
            self.recent_tokens.remove(0);
        }
        self.fwd_token = token;
        let embedding = self.token_embedding(token);
        self.forward(&embedding);
    }

    pub fn prefill(&mut self, tokens: &[usize]) {
        for token in tokens {
            self.forward_token(*token);
        }
    }

    pub fn readout(&self) -> Vec<f32> {
        if let Some(matrix) = &self.inference_readout_cache {
            if let Ok(readout) = matrix.matvec_f32(&self.transient) {
                return readout;
            }
        }
        let mut readout = vec![0.0; self.config.hidden_dim];
        let input_dim = self.transient.len();
        if self.readout_weights.len() >= PARALLEL_MIN_WORK {
            self.readout_weights
                .par_chunks_exact(input_dim)
                .zip(readout.par_iter_mut())
                .for_each(|(weights, value)| {
                    *value = weights
                        .iter()
                        .zip(&self.transient)
                        .map(|(weight, state)| {
                            self.quantized_weight(*weight, self.readout_scale) * state
                        })
                        .sum();
                });
        } else {
            for (output_dimension, value) in readout.iter_mut().enumerate() {
                let weight_offset = output_dimension * input_dim;
                for input_dimension in 0..input_dim {
                    *value += self.quantized_weight(
                        self.readout_weights[weight_offset + input_dimension],
                        self.readout_scale,
                    ) * self.transient[input_dimension];
                }
            }
        }
        readout
    }

    pub fn logits(&self) -> Vec<f32> {
        let readout = self.readout();
        self.logits_from_readout(&readout, VOCAB_SIZE)
    }

    fn active_logits(&self) -> Vec<f32> {
        let readout = self.readout();
        self.active_logits_from_readout(&readout)
    }

    fn active_logits_from_readout(&self, readout: &[f32]) -> Vec<f32> {
        self.logits_from_readout(readout, self.tokenizer.vocab_size())
    }

    fn logits_from_readout(&self, readout: &[f32], vocab_size: usize) -> Vec<f32> {
        if vocab_size == self.tokenizer.vocab_size() {
            if let Some(matrix) = &self.inference_output_cache {
                if let Ok(logits) = matrix.matvec_f32(readout) {
                    return logits;
                }
            }
        }
        let weights = &self.output_weights[..vocab_size * self.config.hidden_dim];
        let ternary_qat = self.ternary_qat;
        let output_scale = self.output_scale;
        if weights.len() >= PARALLEL_MIN_WORK {
            weights
                .par_chunks_exact(self.config.hidden_dim)
                .map(|row| {
                    row.iter()
                        .zip(readout)
                        .map(|(weight, value)| {
                            if ternary_qat {
                                ternary_weight(*weight, output_scale) * value
                            } else {
                                weight * value
                            }
                        })
                        .sum()
                })
                .collect()
        } else {
            let mut logits = Vec::with_capacity(vocab_size);
            for token in 0..vocab_size {
                let offset = token * self.config.hidden_dim;
                let mut logit = 0.0;
                for dimension in 0..self.config.hidden_dim {
                    logit += readout[dimension]
                        * self.quantized_weight(
                            self.output_weights[offset + dimension],
                            self.output_scale,
                        );
                }
                logits.push(logit);
            }
            logits
        }
    }

    pub fn greedy_next_token(&self) -> usize {
        self.active_logits()
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(token, _)| token)
            .unwrap_or(0)
    }

    pub fn sample_next_token(&self, seed: u64, top_k: usize) -> usize {
        self.sample_next_token_with_temperature(seed, top_k, 1.0)
    }

    pub fn sample_next_token_with_temperature(
        &self,
        seed: u64,
        top_k: usize,
        temperature: f32,
    ) -> usize {
        let logits = self.active_logits();
        let min_logit = logits.iter().copied().fold(f32::INFINITY, f32::min);
        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let penalty_scale = (max_logit - min_logit).max(0.01);
        let limit = top_k.min(logits.len()).max(1);
        let mut ranked: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
        for (token, logit) in &mut ranked {
            let mut repetition_penalty = 0.0;
            for (distance, recent) in self.recent_tokens.iter().rev().take(16).enumerate() {
                if *recent == *token {
                    repetition_penalty += penalty_scale * 0.1 * (16 - distance) as f32 / 16.0;
                }
            }
            let context_len = self.recent_tokens.len();
            if context_len >= 3 {
                let prefix = &self.recent_tokens[context_len - 3..];
                for index in 3..context_len {
                    let previous = &self.recent_tokens[index - 3..index];
                    if previous == prefix && self.recent_tokens[index] == *token {
                        repetition_penalty += penalty_scale * 0.2;
                    }
                }
            }
            *logit -= repetition_penalty;
        }
        ranked.retain(|(token, _)| {
            self.tokenizer.eos_id() == Some(*token) || self.tokenizer.is_valid_utf8_piece(*token)
        });
        ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
        ranked.truncate(limit);
        if ranked.is_empty() {
            return 0;
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return ranked[0].0;
        }

        let max_logit = ranked[0].1;
        let mut total = 0.0;
        let mut weights = Vec::with_capacity(ranked.len());
        for (_, logit) in &ranked {
            let weight = ((logit - max_logit) / temperature).exp();
            weights.push(weight);
            total += weight;
        }

        let mut random = seed.max(1);
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        let threshold = (random as f64 / u64::MAX as f64) as f32 * total;
        let mut accumulated = 0.0;
        for ((token, _), weight) in ranked.iter().zip(weights) {
            accumulated += weight;
            if accumulated >= threshold {
                return *token;
            }
        }
        ranked[0].0
    }

    pub fn generate_bytes(&mut self, prompt: &str, count: usize, seed: u64) -> String {
        self.reset();
        let prompt_tokens = self.encode_text(prompt);
        self.prefill(&prompt_tokens);

        let mut generated = Vec::with_capacity(count);
        let mut random_seed = seed;
        for _ in 0..count {
            random_seed = random_seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1);
            let token = self.sample_next_token(random_seed, 40);
            if self.tokenizer.eos_id() == Some(token) {
                break;
            }
            generated.push(token);
            self.forward_token(token);
        }
        self.decode_bytes(&generated)
    }

    pub fn train_step(&mut self, target: usize, learning_rate: f32, weight_decay: f32) -> f32 {
        let future_gradient = vec![0.0; self.config.nodes * self.config.persistent_dim];
        let (loss, _) = self.train_step_with_state_gradient(Some(target), &future_gradient);
        self.apply_accumulated_gradients(learning_rate, weight_decay, 1);
        loss
    }

    fn train_step_with_state_gradient(
        &mut self,
        target: Option<usize>,
        future_state_gradient: &[f32],
    ) -> (f32, Vec<f32>) {
        if let Some(target) = target {
            assert!(
                target < self.tokenizer.vocab_size(),
                "training target is outside the active vocabulary"
            );
        }
        assert_eq!(
            future_state_gradient.len(),
            self.config.nodes * self.config.persistent_dim
        );

        let readout = self.readout();
        let logits = self.active_logits_from_readout(&readout);
        let vocab_size = self.tokenizer.vocab_size();

        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probabilities = vec![0.0; vocab_size];
        let mut normalizer = 0.0;
        for (token, logit) in logits.iter().enumerate() {
            let probability = (logit - max_logit).exp();
            probabilities[token] = probability;
            normalizer += probability;
        }
        for probability in &mut probabilities {
            *probability /= normalizer;
        }

        let loss = target
            .map(|target| -(probabilities[target].max(f32::MIN_POSITIVE)).ln())
            .unwrap_or(0.0);
        let hidden_dim = self.config.hidden_dim;
        let mut d_readout = vec![0.0; hidden_dim];
        let active_weight_count = vocab_size * hidden_dim;
        if active_weight_count >= PARALLEL_MIN_WORK {
            let rows_per_chunk = OUTPUT_PARALLEL_ROWS;
            let values_per_chunk = rows_per_chunk * hidden_dim;
            let output_weights = &self.output_weights[..active_weight_count];
            let output_gradients = &mut self.bptt_output_grad[..active_weight_count];
            let ternary_qat = self.ternary_qat;
            let output_scale = self.output_scale;
            let partial_readout_gradients: Vec<Vec<f32>> = output_gradients
                .par_chunks_mut(values_per_chunk)
                .zip(output_weights.par_chunks(values_per_chunk))
                .zip(probabilities.par_chunks(rows_per_chunk))
                .enumerate()
                .map(
                    |(chunk_index, ((gradient_chunk, weight_chunk), probability_chunk))| {
                        let mut partial = vec![0.0; hidden_dim];
                        for (row_index, probability) in probability_chunk.iter().enumerate() {
                            let token = chunk_index * rows_per_chunk + row_index;
                            let mut logit_gradient =
                                if target.is_some() { *probability } else { 0.0 };
                            if Some(token) == target {
                                logit_gradient -= 1.0;
                            }
                            let row_offset = row_index * hidden_dim;
                            for dimension in 0..hidden_dim {
                                gradient_chunk[row_offset + dimension] +=
                                    logit_gradient * readout[dimension];
                                let weight = weight_chunk[row_offset + dimension];
                                let effective_weight = if ternary_qat {
                                    ternary_weight(weight, output_scale)
                                } else {
                                    weight
                                };
                                partial[dimension] += logit_gradient * effective_weight;
                            }
                        }
                        partial
                    },
                )
                .collect();
            for partial in partial_readout_gradients {
                for (gradient, partial) in d_readout.iter_mut().zip(partial) {
                    *gradient += partial;
                }
            }
        } else {
            for token in 0..vocab_size {
                let mut logit_gradient = if target.is_some() {
                    probabilities[token]
                } else {
                    0.0
                };
                if Some(token) == target {
                    logit_gradient -= 1.0;
                }
                let offset = token * hidden_dim;
                for dimension in 0..hidden_dim {
                    self.bptt_output_grad[offset + dimension] +=
                        logit_gradient * readout[dimension];
                    d_readout[dimension] += logit_gradient
                        * self.quantized_weight(
                            self.output_weights[offset + dimension],
                            self.output_scale,
                        );
                }
            }
        }
        let transient_len = self.transient.len();
        let mut d_transient = vec![0.0; transient_len];
        if self.readout_weights.len() >= PARALLEL_MIN_WORK {
            let rows_per_chunk = READOUT_PARALLEL_ROWS;
            let values_per_chunk = rows_per_chunk * transient_len;
            let transient = &self.transient;
            let ternary_qat = self.ternary_qat;
            let readout_scale = self.readout_scale;
            let partial_transient_gradients: Vec<Vec<f32>> = self
                .readout_weights
                .par_chunks(values_per_chunk)
                .zip(self.bptt_readout_grad.par_chunks_mut(values_per_chunk))
                .zip(d_readout.par_chunks(rows_per_chunk))
                .map(|((weight_chunk, gradient_chunk), readout_gradient_chunk)| {
                    let mut partial = vec![0.0; transient_len];
                    for (row, readout_gradient) in
                        readout_gradient_chunk.iter().copied().enumerate()
                    {
                        let row_offset = row * transient_len;
                        for transient_index in 0..transient_len {
                            let weight_index = row_offset + transient_index;
                            gradient_chunk[weight_index] +=
                                readout_gradient * transient[transient_index];
                            let weight = weight_chunk[weight_index];
                            let effective_weight = if ternary_qat {
                                ternary_weight(weight, readout_scale)
                            } else {
                                weight
                            };
                            partial[transient_index] += readout_gradient * effective_weight;
                        }
                    }
                    partial
                })
                .collect();
            for partial in partial_transient_gradients {
                for (gradient, partial) in d_transient.iter_mut().zip(partial) {
                    *gradient += partial;
                }
            }
        } else {
            for dimension in 0..self.config.hidden_dim {
                let weight_offset = dimension * transient_len;
                for transient_index in 0..transient_len {
                    let weight_index = weight_offset + transient_index;
                    self.bptt_readout_grad[weight_index] +=
                        d_readout[dimension] * self.transient[transient_index];
                    d_transient[transient_index] += d_readout[dimension]
                        * self.quantized_weight(
                            self.readout_weights[weight_index],
                            self.readout_scale,
                        );
                }
            }
        }
        let mut d_next_persistent = future_state_gradient.to_vec();
        let mut d_node_features = vec![0.0; self.config.nodes * self.config.hidden_dim];
        for node in 0..self.config.nodes {
            let persistent_offset = node * self.config.persistent_dim;
            let feature_offset = node * self.config.hidden_dim;
            let transient_offset = node * self.config.transient_dim;
            for dimension in 0..self.config.persistent_dim {
                if dimension < self.config.transient_dim {
                    let dt = d_transient[transient_offset + dimension];
                    let hidden_ratio = self.transient_hidden_ratio;
                    d_next_persistent[persistent_offset + dimension] += (1.0 - hidden_ratio) * dt;
                    d_node_features[feature_offset + dimension] += hidden_ratio * dt;
                }
            }
        }

        let persistent_len = self.config.nodes * self.config.persistent_dim;
        let mut input_similarity_gradients = vec![0.0; self.graph.len()];
        let state_update_scale = self.state_update_scale / self.config.graph_blocks.max(1) as f32;
        for block in (0..self.config.graph_blocks).rev() {
            let persistent_trace_offset = block * persistent_len;
            let update_weight_count =
                self.config.persistent_dim * (self.config.hidden_dim + self.config.persistent_dim);
            let mut d_persistent_before = vec![0.0; self.config.nodes * self.config.persistent_dim];
            let mut d_aggregated = vec![0.0; self.config.nodes * self.config.persistent_dim];

            for node in 0..self.config.nodes {
                let persistent_offset = node * self.config.persistent_dim;
                let feature_offset = node * self.config.hidden_dim;
                let group = node * self.config.node_expert_groups / self.config.nodes;
                let upd_offset =
                    (block * self.config.node_expert_groups + group) * update_weight_count;
                for dimension in 0..self.config.persistent_dim {
                    let d_next = d_next_persistent[persistent_offset + dimension];
                    if d_next == 0.0 {
                        continue;
                    }
                    let trace_index = persistent_trace_offset + persistent_offset + dimension;
                    let r = self.fwd_write_gate[trace_index];
                    let c = self.fwd_candidate[trace_index];
                    let prev = self.fwd_persistent_before[trace_index];

                    let d_gate_projected = d_next * state_update_scale * (c - prev) * r * (1.0 - r);
                    let d_candidate_projected = d_next * state_update_scale * r * (1.0 - c * c);

                    for hidden in 0..self.config.hidden_dim {
                        let weight_index = upd_offset
                            + dimension * (self.config.hidden_dim + self.config.persistent_dim)
                            + hidden;
                        let input = self.fwd_node_features[feature_offset + hidden];
                        self.bptt_update_grad[weight_index] += d_candidate_projected * input;
                        self.bptt_state_gate_grad[weight_index] += d_gate_projected * input;
                        d_node_features[feature_offset + hidden] += d_candidate_projected
                            * self.quantized_weight(
                                self.update_weights[weight_index],
                                self.update_scale,
                            )
                            + d_gate_projected
                                * self.quantized_weight(
                                    self.state_gate_weights[weight_index],
                                    self.state_gate_scale,
                                );
                    }
                    for persistent in 0..self.config.persistent_dim {
                        let weight_index = upd_offset
                            + dimension * (self.config.hidden_dim + self.config.persistent_dim)
                            + self.config.hidden_dim
                            + persistent;
                        let aggregate = self.fwd_aggregated
                            [persistent_trace_offset + persistent_offset + persistent];
                        self.bptt_update_grad[weight_index] += d_candidate_projected * aggregate;
                        self.bptt_state_gate_grad[weight_index] += d_gate_projected * aggregate;
                        d_aggregated[persistent_offset + persistent] += d_candidate_projected
                            * self.quantized_weight(
                                self.update_weights[weight_index],
                                self.update_scale,
                            )
                            + d_gate_projected
                                * self.quantized_weight(
                                    self.state_gate_weights[weight_index],
                                    self.state_gate_scale,
                                );
                    }

                    d_persistent_before[persistent_offset + dimension] +=
                        d_next * (1.0 - state_update_scale * r);
                }
            }

            let gate_offset = block * self.config.max_edges;
            let msg_offset = block * self.config.max_edges;
            for (edge_index, edge) in self.graph.iter().enumerate() {
                let src_persistent = edge.src * self.config.persistent_dim;
                let dst_persistent = edge.dst * self.config.persistent_dim;
                let gate = self.fwd_edge_gates[gate_offset + edge_index];
                let mut gate_logit_gradient = 0.0;

                for dimension in 0..self.config.persistent_dim {
                    let da = d_aggregated[dst_persistent + dimension];
                    if da == 0.0 {
                        continue;
                    }
                    let src_index = persistent_trace_offset + src_persistent + dimension;
                    let src_value = self.fwd_persistent_before[src_index];
                    let message_weight = self.message_weights[msg_offset + edge_index];

                    self.bptt_message_grad[msg_offset + edge_index] += da * gate * src_value;
                    d_persistent_before[src_persistent + dimension] += da * gate * message_weight;
                    gate_logit_gradient += da * message_weight * src_value;
                }

                if gate_logit_gradient != 0.0 {
                    let preactivation_gradient = gate_logit_gradient * gate * (1.0 - gate);
                    self.bptt_gate_grad[gate_offset + edge_index] += preactivation_gradient;

                    for dimension in 0..self.config.persistent_dim {
                        let source_index = src_persistent + dimension;
                        let destination_index = dst_persistent + dimension;
                        let source =
                            self.fwd_persistent_before[persistent_trace_offset + source_index];
                        let destination =
                            self.fwd_persistent_before[persistent_trace_offset + destination_index];
                        d_persistent_before[source_index] +=
                            preactivation_gradient * 0.01 * destination;
                        d_persistent_before[destination_index] +=
                            preactivation_gradient * 0.01 * source;
                    }

                    input_similarity_gradients[edge_index] +=
                        preactivation_gradient / self.config.hidden_dim as f32;
                }
            }

            d_next_persistent = d_persistent_before;
        }

        for (edge_index, edge) in self.graph.iter().enumerate() {
            let similarity_gradient = input_similarity_gradients[edge_index];
            if similarity_gradient == 0.0 {
                continue;
            }
            let source_offset = edge.src * self.config.hidden_dim;
            let destination_offset = edge.dst * self.config.hidden_dim;
            for dimension in 0..self.config.hidden_dim {
                let source_index = source_offset + dimension;
                let destination_index = destination_offset + dimension;
                let source = self.fwd_node_features[source_index];
                let destination = self.fwd_node_features[destination_index];
                d_node_features[source_index] += similarity_gradient * destination;
                d_node_features[destination_index] += similarity_gradient * source;
            }
        }

        for node in 0..self.config.nodes {
            let feature_offset = node * self.config.hidden_dim;
            for dimension in 0..self.config.hidden_dim {
                let feature_index = feature_offset + dimension;
                let feature_gradient = d_node_features[feature_index];
                self.bptt_node_bias_grad[feature_index] += feature_gradient;
                self.bptt_node_input_scale_grad[feature_index] +=
                    feature_gradient * self.fwd_input[dimension];
            }
        }

        let embed_offset = if self.fwd_token < vocab_size {
            self.fwd_token * self.config.hidden_dim
        } else {
            0
        };
        if self.fwd_token < vocab_size {
            for dimension in 0..self.config.hidden_dim {
                let mut embedding_gradient = 0.0;
                for node in 0..self.config.nodes {
                    let feature_offset = node * self.config.hidden_dim;
                    let feature_index = feature_offset + dimension;
                    embedding_gradient +=
                        d_node_features[feature_index] * self.node_input_scale[feature_index];
                }
                self.bptt_embed_grad[embed_offset + dimension] += embedding_gradient;
            }
        }

        if self.fwd_token < vocab_size && !self.pending_embedding_tokens.contains(&self.fwd_token) {
            self.pending_embedding_tokens.push(self.fwd_token);
        }

        (loss, d_next_persistent)
    }

    fn apply_accumulated_gradients(
        &mut self,
        learning_rate: f32,
        weight_decay: f32,
        gradient_count: usize,
    ) {
        let vocab_size = self.tokenizer.vocab_size();
        let active_weight_count = vocab_size * self.config.hidden_dim;
        let scale = 1.0 / gradient_count.max(1) as f32;
        for gradient in [
            &mut self.bptt_embed_grad[..active_weight_count],
            &mut self.bptt_output_grad[..active_weight_count],
            &mut self.bptt_readout_grad,
            &mut self.bptt_node_bias_grad,
            &mut self.bptt_node_input_scale_grad,
            &mut self.bptt_gate_grad,
            &mut self.bptt_message_grad,
            &mut self.bptt_update_grad,
            &mut self.bptt_state_gate_grad,
        ] {
            for value in gradient {
                *value *= scale;
            }
        }

        clip_gradients(
            &mut [
                &mut self.bptt_embed_grad[..active_weight_count],
                &mut self.bptt_output_grad[..active_weight_count],
                &mut self.bptt_readout_grad,
                &mut self.bptt_node_bias_grad,
                &mut self.bptt_node_input_scale_grad,
                &mut self.bptt_gate_grad,
                &mut self.bptt_message_grad,
                &mut self.bptt_update_grad,
                &mut self.bptt_state_gate_grad,
            ],
            1.0,
        );

        let beta1: f32 = 0.9;
        let beta2: f32 = 0.999;
        let epsilon: f32 = 1e-8;
        self.adam_step += 1;
        let corrected_beta1 = 1.0 - beta1.powi(self.adam_step as i32);
        let corrected_beta2 = 1.0 - beta2.powi(self.adam_step as i32);
        #[cfg(feature = "cuda")]
        let cuda_training = self.cuda_training;
        let apply_one =
            |weight: &mut f32, gradient: &mut f32, first: &mut f32, second: &mut f32| {
                let first_moment = beta1 * *first + (1.0 - beta1) * *gradient;
                let second_moment = beta2 * *second + (1.0 - beta2) * *gradient * *gradient;
                *first = first_moment;
                *second = second_moment;
                let update = learning_rate * (first_moment / corrected_beta1)
                    / ((second_moment / corrected_beta2).sqrt() + epsilon);
                *weight *= 1.0 - learning_rate * weight_decay;
                *weight -= update;
                *gradient = 0.0;
            };
        let apply_adam =
            |weights: &mut [f32], grad: &mut [f32], first: &mut [f32], second: &mut [f32]| {
                #[cfg(feature = "cuda")]
                if cuda_training && weights.len() >= CUDA_ADAM_MIN_ELEMENTS {
                    if let Err(error) = cuda::adam_update(
                        weights,
                        grad,
                        first,
                        second,
                        learning_rate,
                        weight_decay,
                        beta1,
                        beta2,
                        epsilon,
                        corrected_beta1,
                        corrected_beta2,
                    ) {
                        panic!("CUDA Adam update failed: {error}");
                    }
                    return;
                }
                if weights.len() >= PARALLEL_MIN_WORK {
                    weights
                        .par_iter_mut()
                        .zip(grad.par_iter_mut())
                        .zip(first.par_iter_mut())
                        .zip(second.par_iter_mut())
                        .for_each(|(((weight, gradient), first), second)| {
                            apply_one(weight, gradient, first, second)
                        });
                } else {
                    for index in 0..weights.len() {
                        apply_one(
                            &mut weights[index],
                            &mut grad[index],
                            &mut first[index],
                            &mut second[index],
                        );
                    }
                }
            };

        for token in self.pending_embedding_tokens.drain(..) {
            let start = token * self.config.hidden_dim;
            let end = start + self.config.hidden_dim;
            apply_adam(
                &mut self.embeddings[start..end],
                &mut self.bptt_embed_grad[start..end],
                &mut self.bptt_embed_adam_first[start..end],
                &mut self.bptt_embed_adam_second[start..end],
            );
        }
        apply_adam(
            &mut self.output_weights[..active_weight_count],
            &mut self.bptt_output_grad[..active_weight_count],
            &mut self.bptt_output_adam_first[..active_weight_count],
            &mut self.bptt_output_adam_second[..active_weight_count],
        );
        apply_adam(
            &mut self.readout_weights,
            &mut self.bptt_readout_grad,
            &mut self.bptt_readout_adam_first,
            &mut self.bptt_readout_adam_second,
        );
        apply_adam(
            &mut self.node_bias,
            &mut self.bptt_node_bias_grad,
            &mut self.bptt_node_bias_adam_first,
            &mut self.bptt_node_bias_adam_second,
        );
        apply_adam(
            &mut self.node_input_scale,
            &mut self.bptt_node_input_scale_grad,
            &mut self.bptt_node_input_scale_adam_first,
            &mut self.bptt_node_input_scale_adam_second,
        );
        apply_adam(
            &mut self.gate_weights,
            &mut self.bptt_gate_grad,
            &mut self.bptt_gate_adam_first,
            &mut self.bptt_gate_adam_second,
        );
        apply_adam(
            &mut self.message_weights,
            &mut self.bptt_message_grad,
            &mut self.bptt_message_adam_first,
            &mut self.bptt_message_adam_second,
        );
        apply_adam(
            &mut self.update_weights,
            &mut self.bptt_update_grad,
            &mut self.bptt_update_adam_first,
            &mut self.bptt_update_adam_second,
        );
        apply_adam(
            &mut self.state_gate_weights,
            &mut self.bptt_state_gate_grad,
            &mut self.bptt_state_gate_adam_first,
            &mut self.bptt_state_gate_adam_second,
        );
        if self.ternary_qat {
            self.refresh_quantization_scales();
        }
    }

    fn train_pair_chunk(
        &mut self,
        pairs: &[(usize, usize)],
        learning_rate: f32,
        weight_decay: f32,
    ) -> f32 {
        let target_mask = vec![true; pairs.len()];
        self.train_pair_chunk_with_mask(pairs, &target_mask, learning_rate, weight_decay)
    }

    fn train_pair_chunk_with_mask(
        &mut self,
        pairs: &[(usize, usize)],
        target_mask: &[bool],
        learning_rate: f32,
        weight_decay: f32,
    ) -> f32 {
        assert_eq!(pairs.len(), target_mask.len());
        let mut traces = Vec::with_capacity(pairs.len());
        for (&(input, target), &has_target) in pairs.iter().zip(target_mask) {
            self.forward_token(input);
            traces.push((TrainingTrace::capture(self, target), has_target));
        }

        let mut future_state_gradient = vec![0.0; self.config.nodes * self.config.persistent_dim];
        let mut loss_sum = 0.0;
        let mut target_count = 0;
        for (trace, has_target) in traces.iter().rev() {
            trace.restore(self);
            let target = if *has_target {
                target_count += 1;
                Some(trace.target)
            } else {
                None
            };
            let (loss, previous_state_gradient) =
                self.train_step_with_state_gradient(target, &future_state_gradient);
            loss_sum += loss;
            future_state_gradient = previous_state_gradient;
        }
        if target_count > 0 {
            self.apply_accumulated_gradients(learning_rate, weight_decay, target_count);
        }
        loss_sum
    }

    pub fn train_bytes(
        &mut self,
        text: &str,
        epochs: usize,
        learning_rate: f32,
        weight_decay: f32,
    ) -> Vec<f32> {
        self.train_documents(text, epochs, learning_rate, weight_decay, None, None)
    }

    pub fn train_documents(
        &mut self,
        corpus: &str,
        epochs: usize,
        learning_rate: f32,
        weight_decay: f32,
        max_documents: Option<usize>,
        max_bytes_per_document: Option<usize>,
    ) -> Vec<f32> {
        let documents = split_documents_with_status(corpus, max_documents, max_bytes_per_document);
        let mut losses = Vec::with_capacity(epochs);

        for _ in 0..epochs {
            let mut epoch_loss = 0.0;
            let mut steps = 0;
            for document in &documents {
                self.reset();
                let tokens = self.encode_text(&document.text);
                let pairs =
                    document_next_token_pairs(&tokens, self.tokenizer.eos_id(), document.truncated);
                for chunk in pairs.chunks(TRUNCATED_BPTT_STEPS) {
                    epoch_loss += self.train_pair_chunk(chunk, learning_rate, weight_decay);
                    steps += chunk.len();
                }
            }
            self.reset();
            losses.push(if steps == 0 {
                0.0
            } else {
                epoch_loss / steps as f32
            });
        }

        losses
    }

    pub fn train_documents_seeded(
        &mut self,
        corpus: &str,
        epochs: usize,
        learning_rate: f32,
        weight_decay: f32,
        max_documents: Option<usize>,
        max_bytes_per_document: Option<usize>,
        seed: u64,
    ) -> Vec<f32> {
        self.train_documents_seeded_with_progress(
            corpus,
            epochs,
            learning_rate,
            weight_decay,
            max_documents,
            max_bytes_per_document,
            seed,
            |_, _, _| {},
        )
    }

    pub fn train_documents_seeded_with_progress<F>(
        &mut self,
        corpus: &str,
        epochs: usize,
        learning_rate: f32,
        weight_decay: f32,
        max_documents: Option<usize>,
        max_bytes_per_document: Option<usize>,
        seed: u64,
        mut on_document: F,
    ) -> Vec<f32>
    where
        F: FnMut(usize, usize, usize),
    {
        let mut documents =
            select_documents_with_status(corpus, max_documents, max_bytes_per_document, seed);
        let mut losses = Vec::with_capacity(epochs);

        for epoch in 0..epochs {
            shuffle_documents(&mut documents, seed.wrapping_add(epoch as u64));
            let mut epoch_loss = 0.0;
            let mut steps = 0;
            for (document_index, document) in documents.iter().enumerate() {
                self.reset();
                let tokens = self.encode_text(&document.text);
                let pairs =
                    document_next_token_pairs(&tokens, self.tokenizer.eos_id(), document.truncated);
                for chunk in pairs.chunks(TRUNCATED_BPTT_STEPS) {
                    epoch_loss += self.train_pair_chunk(chunk, learning_rate, weight_decay);
                    steps += chunk.len();
                }
                on_document(epoch + 1, document_index + 1, documents.len());
            }
            self.reset();
            losses.push(if steps == 0 {
                0.0
            } else {
                epoch_loss / steps as f32
            });
        }

        losses
    }

    pub fn train_response_only_documents_seeded_with_progress<F>(
        &mut self,
        corpus: &str,
        epochs: usize,
        learning_rate: f32,
        weight_decay: f32,
        max_documents: Option<usize>,
        max_bytes_per_document: Option<usize>,
        seed: u64,
        mut on_document: F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnMut(usize, usize, usize),
    {
        let mut documents =
            select_documents_with_status(corpus, max_documents, max_bytes_per_document, seed);
        if documents.is_empty() {
            return Err("response-only training corpus has no usable documents".to_string());
        }
        let mut losses = Vec::with_capacity(epochs);

        for epoch in 0..epochs {
            shuffle_documents(&mut documents, seed.wrapping_add(epoch as u64));
            let mut epoch_loss = 0.0;
            let mut steps = 0;
            for (document_index, document) in documents.iter().enumerate() {
                let examples = assistant_response_examples(
                    &self.tokenizer,
                    &document.text,
                    self.tokenizer.eos_id(),
                    document.truncated,
                )?;
                for (pairs, target_mask) in examples {
                    self.reset();
                    for (pair_chunk, mask_chunk) in pairs
                        .chunks(RESPONSE_ONLY_BPTT_STEPS)
                        .zip(target_mask.chunks(RESPONSE_ONLY_BPTT_STEPS))
                    {
                        epoch_loss += self.train_pair_chunk_with_mask(
                            pair_chunk,
                            mask_chunk,
                            learning_rate,
                            weight_decay,
                        );
                        steps += mask_chunk.iter().filter(|target| **target).count();
                    }
                }
                on_document(epoch + 1, document_index + 1, documents.len());
            }
            self.reset();
            if steps == 0 {
                return Err("response-only training found no assistant response tokens".to_string());
            }
            losses.push(epoch_loss / steps as f32);
        }

        Ok(losses)
    }

    pub fn evaluate_documents(
        &mut self,
        corpus: &str,
        max_documents: Option<usize>,
        max_bytes_per_document: Option<usize>,
    ) -> Option<f32> {
        let documents = split_documents_with_status(corpus, max_documents, max_bytes_per_document);
        let mut total_loss = 0.0;
        let mut steps = 0;

        for document in documents {
            self.reset();
            let tokens = self.encode_text(&document.text);
            for (input, target) in
                document_next_token_pairs(&tokens, self.tokenizer.eos_id(), document.truncated)
            {
                self.forward_token(input);
                total_loss += self.cross_entropy(target);
                steps += 1;
            }
        }

        self.reset();
        (steps > 0).then_some(total_loss / steps as f32)
    }

    pub fn evaluate_response_only_documents_seeded(
        &mut self,
        corpus: &str,
        max_documents: Option<usize>,
        max_bytes_per_document: Option<usize>,
        seed: u64,
    ) -> Result<Option<f32>, String> {
        let documents =
            select_documents_with_status(corpus, max_documents, max_bytes_per_document, seed);
        let mut total_loss = 0.0;
        let mut steps = 0;

        for document in documents {
            let examples = assistant_response_examples(
                &self.tokenizer,
                &document.text,
                self.tokenizer.eos_id(),
                document.truncated,
            )?;
            for (pairs, target_mask) in examples {
                self.reset();
                for ((input, target), has_target) in pairs.into_iter().zip(target_mask) {
                    self.forward_token(input);
                    if has_target {
                        total_loss += self.cross_entropy(target);
                        steps += 1;
                    }
                }
            }
        }

        self.reset();
        Ok((steps > 0).then_some(total_loss / steps as f32))
    }

    pub fn evaluate_documents_seeded(
        &mut self,
        corpus: &str,
        max_documents: Option<usize>,
        max_bytes_per_document: Option<usize>,
        seed: u64,
    ) -> Option<f32> {
        let documents =
            select_documents_with_status(corpus, max_documents, max_bytes_per_document, seed);
        let mut total_loss = 0.0;
        let mut steps = 0;

        for document in documents {
            self.reset();
            let tokens = self.encode_text(&document.text);
            for (input, target) in
                document_next_token_pairs(&tokens, self.tokenizer.eos_id(), document.truncated)
            {
                self.forward_token(input);
                total_loss += self.cross_entropy(target);
                steps += 1;
            }
        }

        self.reset();
        (steps > 0).then_some(total_loss / steps as f32)
    }

    fn cross_entropy(&self, target: usize) -> f32 {
        let logits = self.active_logits();
        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let normalizer: f32 = logits.iter().map(|logit| (logit - max_logit).exp()).sum();
        let target_probability = (logits[target] - max_logit).exp() / normalizer;
        -target_probability.max(f32::MIN_POSITIVE).ln()
    }
}

fn next_token_pairs(tokens: &[usize], eos: Option<usize>) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(usize, usize)> = tokens.windows(2).map(|pair| (pair[0], pair[1])).collect();
    if let (Some(last), Some(eos)) = (tokens.last(), eos) {
        pairs.push((*last, eos));
    }
    pairs
}

fn document_next_token_pairs(
    tokens: &[usize],
    eos: Option<usize>,
    truncated: bool,
) -> Vec<(usize, usize)> {
    next_token_pairs(tokens, if truncated { None } else { eos })
}

fn assistant_response_examples(
    tokenizer: &ByteBpeTokenizer,
    text: &str,
    eos: Option<usize>,
    truncated: bool,
) -> Result<Vec<(Vec<(usize, usize)>, Vec<bool>)>, String> {
    let assistant_marker = "アシスタント:";
    let user_marker = "ユーザー:";
    let mut response_ranges = Vec::new();
    let mut cursor = 0;

    while cursor < text.len() {
        let Some(marker_offset) = text[cursor..].find(assistant_marker) else {
            break;
        };
        let response_start = cursor + marker_offset + assistant_marker.len();
        let next_user = text[response_start..]
            .find(user_marker)
            .map(|offset| response_start + offset);
        let segment_end = next_user.unwrap_or(text.len());
        let response = text[response_start..segment_end].trim_end();
        let response_end = response_start + response.len();
        let is_complete = next_user.is_some() || !truncated;
        if response_start < response_end && is_complete {
            response_ranges.push((response_start, response_end));
        }
        match next_user {
            Some(next_user) => cursor = next_user,
            None => break,
        }
    }

    if response_ranges.is_empty() {
        return Err("response-only mode requires assistant replies in every document".to_string());
    }

    let mut examples = Vec::with_capacity(response_ranges.len());
    for (response_start, response_end) in response_ranges {
        let mut tokens = tokenizer.encode(&text[..response_start]);
        let prompt_token_count = tokens.len();
        tokens.extend(tokenizer.encode(&text[response_start..response_end]));
        let pairs = next_token_pairs(&tokens, eos);
        let mut target_mask = vec![false; pairs.len()];
        for token_index in prompt_token_count..tokens.len() {
            if token_index > 0 {
                target_mask[token_index - 1] = true;
            }
        }
        if pairs.len() > tokens.len().saturating_sub(1) {
            *target_mask.last_mut().unwrap() = true;
        }
        if target_mask.iter().any(|target| *target) {
            examples.push((pairs, target_mask));
        }
    }

    if examples.is_empty() {
        return Err("response-only mode found no assistant response targets".to_string());
    }
    Ok(examples)
}

#[cfg(test)]
pub(crate) fn split_documents(
    corpus: &str,
    max_documents: Option<usize>,
    max_bytes_per_document: Option<usize>,
) -> Vec<String> {
    split_documents_with_status(corpus, max_documents, max_bytes_per_document)
        .into_iter()
        .map(|document| document.text)
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TrainingDocument {
    text: String,
    truncated: bool,
}

fn split_documents_with_status(
    corpus: &str,
    max_documents: Option<usize>,
    max_bytes_per_document: Option<usize>,
) -> Vec<TrainingDocument> {
    let mut documents = Vec::new();
    let mut current = String::new();

    let push_document = |current: &mut String, documents: &mut Vec<TrainingDocument>| {
        if !current.is_empty() && max_documents.map_or(true, |limit| documents.len() < limit) {
            let (text, truncated) = match max_bytes_per_document {
                Some(limit) => {
                    let mut boundary = 0;
                    for (index, character) in current.char_indices() {
                        let end = index + character.len_utf8();
                        if end > limit {
                            break;
                        }
                        boundary = end;
                    }
                    (&current[..boundary], boundary < current.len())
                }
                None => (current.as_str(), false),
            };
            if !text.is_empty() {
                documents.push(TrainingDocument {
                    text: text.to_string(),
                    truncated,
                });
            }
        }
        current.clear();
    };

    for line in corpus.lines() {
        let line = line.trim();
        if line.is_empty() {
            push_document(&mut current, &mut documents);
            if max_documents.is_some_and(|limit| documents.len() >= limit) {
                break;
            }
        } else {
            if !current.is_empty() {
                current.push('\n');
            }
            current.push_str(line);
        }
    }
    push_document(&mut current, &mut documents);

    documents
}

pub(crate) fn select_documents(
    corpus: &str,
    max_documents: Option<usize>,
    max_bytes_per_document: Option<usize>,
    seed: u64,
) -> Vec<String> {
    select_documents_with_status(corpus, max_documents, max_bytes_per_document, seed)
        .into_iter()
        .map(|document| document.text)
        .collect()
}

fn select_documents_with_status(
    corpus: &str,
    max_documents: Option<usize>,
    max_bytes_per_document: Option<usize>,
    seed: u64,
) -> Vec<TrainingDocument> {
    let mut documents = split_documents_with_status(corpus, None, max_bytes_per_document);
    let mut rng = SeededRng::new(seed);

    if let Some(limit) = max_documents {
        if documents.len() > limit {
            let mut selected: Vec<TrainingDocument> = documents.drain(..limit).collect();
            for (offset, document) in documents.into_iter().enumerate() {
                let index = limit + offset;
                let replacement = rng.next_u64() as usize % (index + 1);
                if replacement < limit {
                    selected[replacement] = document;
                }
            }
            documents = selected;
        }
    }

    shuffle_documents_with_rng(&mut documents, &mut rng);
    documents
}

fn shuffle_documents<T>(documents: &mut [T], seed: u64) {
    let mut rng = SeededRng::new(seed);
    shuffle_documents_with_rng(documents, &mut rng);
}

fn shuffle_documents_with_rng<T>(documents: &mut [T], rng: &mut SeededRng) {
    for index in (1..documents.len()).rev() {
        let other = rng.next_u64() as usize % (index + 1);
        documents.swap(index, other);
    }
}

struct SeededRng {
    state: u64,
}

impl SeededRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        self.state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1_u32 << 24) as f32;
        min + (max - min) * unit
    }
}

fn clip_gradients(gradients: &mut [&mut [f32]], max_norm: f32) {
    let total_len: usize = gradients.iter().map(|gradient| gradient.len()).sum();
    let norm_squared: f64 = if total_len >= PARALLEL_MIN_WORK {
        let group_norms: Vec<f64> = gradients
            .par_iter_mut()
            .map(|gradient| {
                let chunk_norms: Vec<f64> = gradient
                    .par_chunks(65_536)
                    .map(|chunk| chunk.iter().map(|value| f64::from(*value).powi(2)).sum())
                    .collect();
                chunk_norms.into_iter().sum()
            })
            .collect();
        group_norms.into_iter().sum()
    } else {
        gradients
            .iter()
            .flat_map(|gradient| gradient.iter())
            .map(|value| f64::from(*value).powi(2))
            .sum()
    };
    let norm = norm_squared.sqrt();
    if norm > f64::from(max_norm) {
        let scale = f64::from(max_norm) / norm;
        for gradient in gradients {
            if gradient.len() >= PARALLEL_MIN_WORK {
                gradient.par_iter_mut().for_each(|value| {
                    *value = (f64::from(*value) * scale) as f32;
                });
            } else {
                for value in gradient.iter_mut() {
                    *value = (f64::from(*value) * scale) as f32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfm_state_import_rejects_wrong_value_count() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let path = std::env::temp_dir().join("lala-lfm-state-invalid.bin");
        std::fs::write(&path, 4u32.to_le_bytes()).unwrap();

        let error = session.import_lfm_state_weights(&path).unwrap_err();

        assert!(error.to_string().contains("expected"));
        std::fs::remove_file(path).unwrap();
    }

    fn zero_input() -> Vec<f32> {
        vec![0.0; HIDDEN_DIM]
    }

    fn determinant_3x3(matrix: [[f32; 3]; 3]) -> f32 {
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
            - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
            + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    }

    #[test]
    fn fresh_embedding_and_readout_initializations_are_not_low_rank() {
        let session = VelocitySession::new(VelocityConfig::default());
        let hidden_dim = session.config.hidden_dim;
        let readout_input_dim = session.config.nodes * session.config.transient_dim;
        let embedding_minor = std::array::from_fn(|row| {
            std::array::from_fn(|column| session.embeddings[row * hidden_dim + column])
        });
        let readout_minor = std::array::from_fn(|row| {
            std::array::from_fn(|column| session.readout_weights[row * readout_input_dim + column])
        });

        assert!(determinant_3x3(embedding_minor).abs() > 1e-8);
        assert!(determinant_3x3(readout_minor).abs() > 1e-8);
    }

    #[test]
    fn ternary_quantizer_uses_three_levels() {
        assert_eq!(ternary_weight(0.6, 1.0), 1.0);
        assert_eq!(ternary_weight(-0.6, 1.0), -1.0);
        assert_eq!(ternary_weight(0.4, 1.0), 0.0);
        assert_eq!(ternary_weight(-0.4, 1.0), 0.0);
    }

    #[test]
    fn ternary_qat_updates_and_round_trips_master_weights() {
        let path = std::env::temp_dir().join("lala_ternary_qat_checkpoint.lala");
        let path = path.to_string_lossy().into_owned();
        let corpus = "abababab\n\nabababab";
        let tokenizer = ByteBpeTokenizer::train(corpus, 512, None, None);
        let mut session = VelocitySession::new(VelocityConfig::default());
        session.set_tokenizer(tokenizer);
        session.set_ternary_qat(true);
        let before = session.output_weights.clone();

        let losses = session.train_documents(corpus, 1, 0.001, 0.0, None, None);

        assert!(losses[0].is_finite());
        assert_ne!(session.output_weights, before);
        assert!(session.ternary_qat_enabled());
        session.save_checkpoint(&path).unwrap();
        let loaded = VelocitySession::load_checkpoint(&path).unwrap();
        assert!(loaded.ternary_qat_enabled());
        assert_eq!(loaded.output_weights, session.output_weights);
        assert_eq!(loaded.readout_weights, session.readout_weights);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn creates_fixed_directed_sparse_graph() {
        let graph = create_sparse_graph(GRAPH_NODES, MAX_DEGREE);
        assert_eq!(graph.len(), MAX_EDGES);
        assert!(graph.iter().all(|edge| edge.src < GRAPH_NODES));
        assert!(graph.iter().all(|edge| edge.dst < GRAPH_NODES));
    }

    #[test]
    fn parameter_counts_report_active_and_allocated_vocab_rows() {
        let session = VelocitySession::new(VelocityConfig::default());
        let graph_parameters = session.gate_weights.len()
            + session.message_weights.len()
            + session.update_weights.len()
            + session.state_gate_weights.len()
            + session.node_bias.len()
            + session.node_input_scale.len();

        assert_eq!(
            session.active_parameter_count(),
            2 * session.tokenizer.vocab_size() * HIDDEN_DIM
                + session.readout_weights.len()
                + graph_parameters
        );
        assert_eq!(
            session.allocated_parameter_count(),
            2 * VOCAB_SIZE * HIDDEN_DIM + session.readout_weights.len() + graph_parameters
        );
    }

    #[test]
    fn session_resets_all_state() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        session.forward(&zero_input());
        session.reset();
        assert!(session.persistent.iter().all(|value| *value == 0.0));
        assert!(session.transient.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn forward_updates_persistent_and_transient_state() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let mut input = vec![0.0; HIDDEN_DIM];
        input[0] = 1.0;
        input[127] = -0.5;

        session.forward(&input);

        assert!(session.persistent.iter().any(|value| *value != 0.0));
        assert!(session.transient.iter().any(|value| *value != 0.0));
        assert!(
            session
                .edge_gates
                .iter()
                .all(|gate| (0.0..=1.0).contains(gate))
        );
    }

    #[test]
    fn node_features_start_with_distinct_node_biases() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        session.forward(&zero_input());
        let first = &session.node_features[..HIDDEN_DIM];
        let second = &session.node_features[HIDDEN_DIM..2 * HIDDEN_DIM];

        assert_ne!(first, second);
    }

    #[test]
    fn new_models_use_diverse_node_scales_and_balanced_state_updates() {
        let session = VelocitySession::new(VelocityConfig::default());
        assert_eq!(session.state_update_scale, 0.4);
        assert_eq!(session.transient_hidden_ratio, 0.2);
        assert!(
            session
                .node_input_scale
                .iter()
                .all(|scale| { (0.5..=1.5).contains(&scale.abs()) })
        );
        assert!(session.node_input_scale.iter().any(|scale| *scale < 0.0));
        assert!(session.node_input_scale.iter().any(|scale| *scale > 0.0));
    }

    #[test]
    fn state_update_scale_override_rejects_non_finite_values() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        assert!(session.set_state_update_scale(0.4).is_ok());
        assert!(session.set_state_update_scale(f32::NAN).is_err());
        assert!(session.set_state_update_scale(f32::INFINITY).is_err());
        assert!(session.set_state_update_scale(9.0).is_err());
        assert!(session.set_transient_hidden_ratio(0.2).is_ok());
        assert!(session.set_transient_hidden_ratio(f32::NAN).is_err());
        assert!(session.set_transient_hidden_ratio(1.1).is_err());
    }

    #[test]
    fn node_input_scales_receive_training_updates() {
        let corpus = "abababab";
        let tokenizer = ByteBpeTokenizer::train(corpus, 512, None, None);
        let mut session = VelocitySession::new(VelocityConfig::default());
        session.set_tokenizer(tokenizer);
        let before = session.node_input_scale.clone();

        session.train_documents(corpus, 1, 0.01, 0.0, None, None);

        assert_ne!(session.node_input_scale, before);
    }

    #[test]
    fn document_pairs_train_a_terminal_eos_target() {
        assert_eq!(
            document_next_token_pairs(&[11, 12, 13], Some(99), false),
            vec![(11, 12), (12, 13), (13, 99)]
        );
        assert_eq!(
            document_next_token_pairs(&[11, 12, 13], Some(99), true),
            vec![(11, 12), (12, 13)]
        );
    }

    #[test]
    fn response_only_mask_excludes_prompt_and_includes_reply_eos() {
        let mut tokenizer = ByteBpeTokenizer::default();
        tokenizer.has_eos = true;
        let text = "ユーザー:Q\nアシスタント:OK";
        let examples =
            assistant_response_examples(&tokenizer, text, tokenizer.eos_id(), false).unwrap();
        assert_eq!(examples.len(), 1);
        let (pairs, target_mask) = &examples[0];
        let answer_start = text.find("OK").unwrap();

        assert_eq!(target_mask.len(), pairs.len());
        assert!(target_mask[..answer_start - 1].iter().all(|target| !target));
        assert!(target_mask[answer_start - 1]);
        assert!(target_mask[answer_start]);
        assert!(target_mask.last().copied().unwrap());
        assert_eq!(target_mask.iter().filter(|target| **target).count(), 3);
    }

    #[test]
    fn response_only_mask_rejects_documents_without_assistant_replies() {
        let tokenizer = ByteBpeTokenizer::default();
        let text = "ユーザー:質問だけ";

        assert!(assistant_response_examples(&tokenizer, text, tokenizer.eos_id(), false).is_err());
    }

    #[test]
    fn response_only_backpropagates_through_long_user_context() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        session.enable_eos_token();
        let marker = "\u{1}";
        let marker_token = session.tokenizer.encode(marker)[0];
        let text = format!("ユーザー:{marker}{}\nアシスタント:A", "x".repeat(80));
        let response_start = text.find("A").unwrap();
        let prefix_tokens = session.tokenizer.encode(&text[..response_start]);
        let marker_position = prefix_tokens
            .iter()
            .position(|token| *token == marker_token)
            .unwrap();
        assert!(marker_position + TRUNCATED_BPTT_STEPS < prefix_tokens.len() - 1);
        assert!(prefix_tokens.len() - 1 <= RESPONSE_ONLY_BPTT_STEPS);

        let embedding_start = marker_token * session.config.hidden_dim;
        let before = session.embeddings
            [embedding_start..embedding_start + session.config.hidden_dim]
            .to_vec();
        session
            .train_response_only_documents_seeded_with_progress(
                &text,
                1,
                0.001,
                0.0,
                None,
                None,
                1,
                |_, _, _| {},
            )
            .unwrap();
        let after =
            &session.embeddings[embedding_start..embedding_start + session.config.hidden_dim];

        assert!(
            before
                .iter()
                .zip(after)
                .any(|(before, after)| before != after),
            "response loss did not update an input token outside the normal BPTT window"
        );
    }

    #[test]
    fn response_only_encoding_preserves_the_generation_prefix_at_bpe_boundaries() {
        let mut tokenizer = ByteBpeTokenizer::default();
        tokenizer.has_eos = true;
        tokenizer.merges.push((b':' as u16, b'A' as u16));
        tokenizer.pieces.push(b":A".to_vec());
        let text = "ユーザー:Q\nアシスタント:AOK";
        let prefix = "ユーザー:Q\nアシスタント:";
        let prefix_tokens = tokenizer.encode(prefix);
        let whole_document_tokens = tokenizer.encode(text);

        assert_ne!(&whole_document_tokens[..prefix_tokens.len()], prefix_tokens);

        let examples =
            assistant_response_examples(&tokenizer, text, tokenizer.eos_id(), false).unwrap();
        let (pairs, target_mask) = &examples[0];
        let encoded_example: Vec<usize> = std::iter::once(pairs[0].0)
            .chain(
                pairs
                    .iter()
                    .take(pairs.len() - 1)
                    .map(|(_, target)| *target),
            )
            .collect();

        assert_eq!(
            &encoded_example[..prefix_tokens.len()],
            prefix_tokens.as_slice()
        );
        assert!(
            target_mask[..prefix_tokens.len() - 1]
                .iter()
                .all(|target| !target)
        );
        assert!(target_mask[prefix_tokens.len() - 1]);
    }

    #[test]
    fn recurrent_state_retains_prefix_information_through_a_shared_suffix() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        session.forward_token(65);
        for _ in 0..20 {
            session.forward_token(120);
        }
        let first_state = session.persistent.clone();

        session.reset();
        session.forward_token(66);
        for _ in 0..20 {
            session.forward_token(120);
        }
        let max_difference = session
            .persistent
            .iter()
            .zip(first_state)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f32::max);

        assert!(
            max_difference > 1e-5,
            "shared suffix erased the difference between prompt prefixes: {max_difference}"
        );
    }

    #[test]
    fn enabling_eos_preserves_existing_weights() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let old_vocab = session.tokenizer_vocab_size();
        let old_embeddings = session.embeddings[..old_vocab * HIDDEN_DIM].to_vec();
        let old_output = session.output_weights[..old_vocab * HIDDEN_DIM].to_vec();

        session.enable_eos_token();

        assert_eq!(session.eos_token_id(), Some(old_vocab));
        assert_eq!(session.tokenizer_vocab_size(), old_vocab + 1);
        assert_eq!(
            &session.embeddings[..old_vocab * HIDDEN_DIM],
            old_embeddings
        );
        assert_eq!(
            &session.output_weights[..old_vocab * HIDDEN_DIM],
            old_output
        );
    }

    #[test]
    fn truncated_bptt_updates_one_optimizer_step_and_only_seen_input_rows() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let before_first = session.embeddings[65 * HIDDEN_DIM..66 * HIDDEN_DIM].to_vec();
        let before_second = session.embeddings[66 * HIDDEN_DIM..67 * HIDDEN_DIM].to_vec();
        let before_target_only = session.embeddings[67 * HIDDEN_DIM..68 * HIDDEN_DIM].to_vec();
        let before_node_bias = session.node_bias.clone();

        session.train_pair_chunk(&[(65, 66), (66, 67)], 0.001, 0.0);

        assert_eq!(session.adam_step, 1);
        assert_ne!(
            &session.embeddings[65 * HIDDEN_DIM..66 * HIDDEN_DIM],
            before_first
        );
        assert_ne!(
            &session.embeddings[66 * HIDDEN_DIM..67 * HIDDEN_DIM],
            before_second
        );
        assert_eq!(
            &session.embeddings[67 * HIDDEN_DIM..68 * HIDDEN_DIM],
            before_target_only
        );
        assert_ne!(session.node_bias, before_node_bias);
    }

    #[test]
    fn masked_context_steps_do_not_apply_optimizer_updates_without_reply_targets() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let embeddings_before = session.embeddings.clone();
        let output_before = session.output_weights.clone();

        session.train_pair_chunk_with_mask(&[(65, 66)], &[false], 0.001, 0.0);

        assert_eq!(session.adam_step, 0);
        assert_eq!(session.embeddings, embeddings_before);
        assert_eq!(session.output_weights, output_before);
    }

    #[test]
    fn second_token_replaces_transient_state() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let first = vec![1.0; HIDDEN_DIM];
        session.forward(&first);
        let first_transient = session.transient.clone();

        let second = vec![0.0; HIDDEN_DIM];
        session.forward(&second);

        assert_ne!(session.transient, first_transient);
    }

    #[test]
    fn state_write_gate_independently_controls_recurrent_updates() {
        let mut baseline = VelocitySession::new(VelocityConfig::default());
        let mut closed_gate = VelocitySession::new(VelocityConfig::default());
        baseline.state_update_scale = 1.0;
        closed_gate.state_update_scale = 1.0;
        closed_gate.state_gate_weights.fill(0.0);

        baseline.forward_token(65);
        closed_gate.forward_token(65);

        let max_difference = baseline
            .persistent
            .iter()
            .zip(closed_gate.persistent.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f32::max);
        assert!(
            max_difference > 1e-7,
            "separate state-write gate did not affect recurrent updates"
        );
    }

    #[test]
    fn utf8_text_round_trips_through_byte_encoding() {
        let session = VelocitySession::new(VelocityConfig::default());
        let text = "こんにちは";
        let tokens = session.encode_text(text);
        assert_eq!(session.decode_bytes(&tokens), text);
    }

    #[test]
    fn prefill_updates_state_and_produces_logits() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let prompt = session.encode_text("velocity");
        session.prefill(&prompt);

        let logits = session.logits();
        assert_eq!(logits.len(), VOCAB_SIZE);
        assert!(logits.iter().all(|logit| logit.is_finite()));
        assert!(session.persistent.iter().any(|value| *value != 0.0));
    }

    #[test]
    fn reset_clear_generation_state() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let prompt = session.encode_text("test");
        session.prefill(&prompt);
        session.reset();

        assert!(session.persistent.iter().all(|value| *value == 0.0));
        assert!(session.transient.iter().all(|value| *value == 0.0));
        assert!(session.edge_gates.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn forward_token_tracks_recent_generation_history() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        for token in 0..128 {
            session.forward_token(token);
        }

        assert_eq!(session.recent_tokens.len(), 64);
        assert_eq!(session.recent_tokens.first(), Some(&64));
        assert_eq!(session.recent_tokens.last(), Some(&127));
    }

    #[test]
    fn training_reports_finite_losses() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let losses = session.train_bytes("abababab", 3, 0.01, 0.1);

        assert_eq!(losses.len(), 3);
        assert!(losses.iter().all(|loss| loss.is_finite()));
        assert!(losses[2] < losses[0]);
    }

    #[test]
    fn adam_training_changes_embeddings() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let before = session.embeddings.clone();
        session.train_bytes("hello world", 2, 0.01, 0.1);

        assert_ne!(session.embeddings, before);
    }

    #[test]
    fn bptt_updates_graph_weights() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let gate_before = session.gate_weights.clone();
        let msg_before = session.message_weights.clone();
        let upd_before = session.update_weights.clone();
        let state_gate_before = session.state_gate_weights.clone();
        let readout_before = session.readout_weights.clone();

        session.train_bytes("abcabcabc", 2, 0.01, 0.1);

        assert_ne!(session.gate_weights, gate_before);
        assert_ne!(session.message_weights, msg_before);
        assert_ne!(session.update_weights, upd_before);
        assert_ne!(session.state_gate_weights, state_gate_before);
        assert_ne!(session.state_gate_weights, session.update_weights);
        assert_ne!(session.readout_weights, readout_before);
    }

    #[test]
    fn document_training_respects_story_and_byte_limits() {
        let corpus = "あいうえお\n\nかきくけこ\n\nさしすせそ";
        let documents = split_documents(corpus, Some(2), Some(6));

        assert_eq!(documents.len(), 2);
        assert!(
            documents
                .iter()
                .all(|document| document.as_bytes().len() <= 6)
        );
        assert!(
            split_documents_with_status(corpus, Some(2), Some(6))
                .iter()
                .all(|document| document.truncated)
        );
        assert!(
            split_documents_with_status(corpus, Some(2), None)
                .iter()
                .all(|document| !document.truncated)
        );
    }

    #[test]
    fn seeded_document_selection_samples_the_corpus_reproducibly() {
        let corpus = (0..100)
            .map(|index| format!("story {index}\n\n"))
            .collect::<String>();

        let first = select_documents(&corpus, Some(10), Some(32), 1234);
        let repeat = select_documents(&corpus, Some(10), Some(32), 1234);
        let other_seed = select_documents(&corpus, Some(10), Some(32), 5678);

        assert_eq!(first, repeat);
        assert_ne!(first, other_seed);
        assert_eq!(first.len(), 10);
        assert!(first.iter().any(|document| {
            document
                .strip_prefix("story ")
                .and_then(|story| story.parse::<usize>().ok())
                .is_some_and(|index| index >= 10)
        }));
    }

    #[test]
    fn gradient_clipping_limits_the_global_norm() {
        let mut first = [3.0, 4.0];
        let mut second = [0.0, 12.0];
        clip_gradients(&mut [&mut first, &mut second], 1.0);

        let norm = first
            .iter()
            .chain(second.iter())
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        assert!((first[0] - 3.0 / 13.0).abs() < 1e-6);
    }

    #[test]
    fn bpe_tokenizer_is_used_for_training_and_sampling() {
        let corpus = "こんにちはこんにちは\n\nこんにちはこんにちは";
        let tokenizer = ByteBpeTokenizer::train(corpus, 512, None, None);
        let mut session = VelocitySession::new(VelocityConfig::default());
        session.set_tokenizer(tokenizer);

        assert!(session.encode_text("こんにちは").len() < "こんにちは".len());
        let losses = session.train_documents(corpus, 1, 0.0003, 0.1, None, None);
        assert!(losses[0].is_finite());
        assert!(session.sample_next_token(42, 4) < session.tokenizer_vocab_size());
    }

    #[test]
    fn validation_evaluates_without_updating_weights() {
        let mut session = VelocitySession::new(VelocityConfig::default());
        let before = session.embeddings.clone();
        let loss = session.evaluate_documents("こんにちは。\n\nさようなら。", Some(2), Some(16));

        assert!(loss.is_some_and(f32::is_finite));
        assert_eq!(session.embeddings, before);
    }

    #[test]
    fn utf8_sampling_only_selects_complete_utf8_pieces() {
        let tokenizer = ByteBpeTokenizer::train("こんにちは", 512, None, None);
        let mut session = VelocitySession::new(VelocityConfig::default());
        session.set_tokenizer(tokenizer);

        for seed in [1, 42, 1_337, u64::MAX] {
            let token = session.sample_next_token_with_temperature(seed, 40, 0.8);
            assert!(session.tokenizer.is_valid_utf8_piece(token));
            session.forward_token(token);
        }
    }

    #[test]
    fn checkpoint_round_trip_preserves_training_and_tokenizer() {
        let path = std::env::temp_dir().join("lala_velocity_checkpoint_test.lala");
        let path = path.to_string_lossy().into_owned();
        let legacy_path = std::env::temp_dir().join("lala_velocity_checkpoint_test.velocity");
        let legacy_path = legacy_path.to_string_lossy().into_owned();
        let corpus = "abababab\n\nabababab";
        let tokenizer = ByteBpeTokenizer::train(corpus, 512, None, None);
        let mut config = VelocityConfig::default();
        config.hidden_dim += 16;
        let mut session = VelocitySession::new(config);
        session.set_tokenizer(tokenizer);
        session.train_documents(corpus, 2, 0.01, 0.1, None, None);
        session.save_checkpoint(&path).unwrap();
        let checkpoint = std::fs::read(&path).unwrap();
        let state_gate_metadata_len =
            8 + 4 + 3 * (4 + session.state_gate_weights.len() * std::mem::size_of::<f32>());
        let input_scale_metadata_len =
            4 + 3 * (4 + session.node_input_scale.len() * std::mem::size_of::<f32>());
        let legacy_payload_end =
            checkpoint.len() - state_gate_metadata_len - input_scale_metadata_len - 8;
        let mut legacy_payload = checkpoint[LALA_MAGIC.len() + 8..legacy_payload_end].to_vec();
        legacy_payload.drain(7 * 4..7 * 4 + 8);
        std::fs::write(&legacy_path, legacy_payload).unwrap();

        let loaded = VelocitySession::load_checkpoint(&path).unwrap();
        let legacy_loaded = VelocitySession::load_checkpoint(&legacy_path).unwrap();
        assert_eq!(loaded.state_update_scale, STATE_UPDATE_SCALE);
        assert_eq!(loaded.transient_hidden_ratio, TRANSIENT_HIDDEN_RATIO);
        assert_eq!(
            legacy_loaded.state_update_scale,
            LEGACY_STATE_UPDATE_SCALE * session.config.graph_blocks as f32
        );
        assert_eq!(legacy_loaded.transient_hidden_ratio, 0.5);
        assert_eq!(loaded.config.hidden_dim, session.config.hidden_dim);
        assert_eq!(loaded.embeddings, session.embeddings);
        assert_eq!(loaded.output_weights, session.output_weights);
        assert_eq!(loaded.readout_weights, session.readout_weights);
        assert_eq!(loaded.state_gate_weights, session.state_gate_weights);
        assert_eq!(
            loaded.bptt_state_gate_adam_first,
            session.bptt_state_gate_adam_first
        );
        assert_eq!(
            loaded.bptt_state_gate_adam_second,
            session.bptt_state_gate_adam_second
        );
        assert_eq!(
            loaded.bptt_readout_adam_first,
            session.bptt_readout_adam_first
        );
        assert_eq!(
            loaded.bptt_readout_adam_second,
            session.bptt_readout_adam_second
        );
        assert_eq!(loaded.node_bias, session.node_bias);
        assert_eq!(loaded.node_input_scale, session.node_input_scale);
        assert_eq!(
            loaded.bptt_node_input_scale_adam_first,
            session.bptt_node_input_scale_adam_first
        );
        assert_eq!(
            loaded.bptt_node_input_scale_adam_second,
            session.bptt_node_input_scale_adam_second
        );
        assert_eq!(
            loaded.tokenizer_vocab_size(),
            session.tokenizer_vocab_size()
        );
        assert_eq!(loaded.eos_token_id(), session.eos_token_id());
        assert_eq!(loaded.decode_bytes(&loaded.encode_text("abab")), "abab");
        assert_eq!(legacy_loaded.config.hidden_dim, session.config.hidden_dim);
        assert_eq!(legacy_loaded.embeddings, session.embeddings);
        assert_eq!(legacy_loaded.output_weights, session.output_weights);
        assert_eq!(
            legacy_loaded.state_gate_weights,
            legacy_loaded.update_weights
        );
        assert!(
            legacy_loaded
                .bptt_state_gate_adam_first
                .iter()
                .all(|value| *value == 0.0)
        );

        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(legacy_path);
    }

    #[test]
    fn grouped_state_experts_expand_train_and_round_trip() {
        let path = std::env::temp_dir().join("lala_grouped_state_checkpoint.lala");
        let path = path.to_string_lossy().into_owned();
        let corpus = "abababab\n\nabababab";
        let mut session = VelocitySession::new(VelocityConfig::default());
        let original_block_width = session.config.persistent_dim
            * (session.config.hidden_dim + session.config.persistent_dim);
        let original_weights = session.update_weights.clone();

        session.set_node_expert_groups(4).unwrap();

        assert_eq!(session.node_expert_groups(), 4);
        assert_eq!(session.update_weights.len(), original_weights.len() * 4);
        for block in 0..session.config.graph_blocks {
            let original_offset = block * original_block_width;
            let grouped_offset = block * 4 * original_block_width;
            assert_eq!(
                &session.update_weights[grouped_offset..grouped_offset + original_block_width],
                &original_weights[original_offset..original_offset + original_block_width]
            );
            for group in 1..4 {
                let group_start = grouped_offset + group * original_block_width;
                for (i, &w) in session.update_weights[group_start..group_start + original_block_width]
                    .iter()
                    .enumerate()
                {
                    let diff = (w - original_weights[original_offset + i]).abs();
                    assert!(diff < 0.01, "group {group} weight {i} diff {diff} exceeds noise tolerance");
                }
            }
        }

        let losses = session.train_documents(corpus, 1, 0.001, 0.0, None, None);
        assert!(losses[0].is_finite());
        assert_ne!(
            &session.update_weights[..original_block_width],
            &session.update_weights[original_block_width..2 * original_block_width]
        );
        session.save_checkpoint(&path).unwrap();
        let loaded = VelocitySession::load_checkpoint(&path).unwrap();
        assert_eq!(loaded.node_expert_groups(), 4);
        assert_eq!(loaded.update_weights, session.update_weights);
        assert_eq!(
            loaded.bptt_update_adam_first,
            session.bptt_update_adam_first
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn packed_state_inference_tracks_fp32_activation_ternary_path() {
        let config = VelocityConfig::default();
        let mut scalar = VelocitySession::new(config);
        let mut packed = VelocitySession::new(VelocityConfig::default());
        scalar.set_ternary_qat(true);
        packed.set_ternary_qat(true);
        packed.set_packed_state_inference(true);
        let input: Vec<f32> = (0..HIDDEN_DIM)
            .map(|index| (index as f32 * 0.031).sin())
            .collect();

        scalar.forward(&input);
        packed.forward(&input);

        assert!(packed.inference_update_cache.is_some());
        assert!(packed.inference_state_gate_cache.is_some());
        assert!(packed.persistent.iter().all(|value| value.is_finite()));
        assert!(
            scalar
                .persistent
                .iter()
                .zip(&packed.persistent)
                .map(|(expected, actual)| (expected - actual).abs())
                .fold(0.0_f32, f32::max)
                < 0.1
        );
    }

    #[test]
    fn legacy_checkpoint_gate_fallback_preserves_forward_behavior() {
        let path = std::env::temp_dir().join("lala_state_gate_checkpoint_test.lala");
        let path = path.to_string_lossy().into_owned();
        let legacy_path = std::env::temp_dir().join("lala_state_gate_checkpoint_test.velocity");
        let legacy_path = legacy_path.to_string_lossy().into_owned();
        let mut session = VelocitySession::new(VelocityConfig::default());
        session.state_update_scale = session.config.graph_blocks as f32;
        session.transient_hidden_ratio = 0.5;
        for node in 0..session.config.nodes {
            for dimension in 0..session.config.hidden_dim {
                session.node_input_scale[node * session.config.hidden_dim + dimension] =
                    1.0 + (node as f32) * 0.001;
            }
        }
        session.save_checkpoint(&path).unwrap();
        let checkpoint = std::fs::read(&path).unwrap();
        let state_gate_metadata_len =
            8 + 4 + 3 * (4 + session.state_gate_weights.len() * std::mem::size_of::<f32>());
        let input_scale_metadata_len =
            4 + 3 * (4 + session.node_input_scale.len() * std::mem::size_of::<f32>());
        let legacy_payload_end =
            checkpoint.len() - state_gate_metadata_len - input_scale_metadata_len - 8;
        std::fs::write(
            &legacy_path,
            &checkpoint[LALA_MAGIC.len() + 8..legacy_payload_end],
        )
        .unwrap();

        let mut current = VelocitySession::load_checkpoint(&path).unwrap();
        let mut legacy = VelocitySession::load_checkpoint(&legacy_path).unwrap();
        for node in 0..legacy.config.nodes {
            for dimension in 0..legacy.config.hidden_dim {
                assert_eq!(
                    legacy.node_input_scale[node * legacy.config.hidden_dim + dimension],
                    1.0 + (node as f32) * 0.001
                );
            }
        }
        let tokens = current.encode_text("ユーザー:こんにちは\nアシスタント:");
        current.prefill(&tokens);
        legacy.prefill(&tokens);

        assert_eq!(legacy.state_gate_weights, legacy.update_weights);
        assert_eq!(current.persistent, legacy.persistent);
        assert_eq!(current.logits(), legacy.logits());

        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(legacy_path);
    }
}
