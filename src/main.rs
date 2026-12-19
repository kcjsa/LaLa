use lala::{ByteBpeTokenizer, MAX_EDGES, VOCAB_SIZE, VelocityConfig, VelocitySession};
use std::collections::hash_map::RandomState;
use std::error::Error;
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::str::FromStr;
use std::time::Instant;

const DEFAULT_VALIDATION_STORIES: usize = 128;
const DEFAULT_VALIDATION_BYTES_PER_STORY: usize = 256;
const MAX_PARAMETER_COUNT: usize = 1_200_000_000;
const ONE_BILLION_MODEL_HIDDEN_DIM: usize = 30_000;
const MAX_SAFE_FP32_MODEL_PARAMETERS: usize = 1_100_000_000;

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let prompt = option(&args, "--prompt")?.unwrap_or("VELOCITY").to_string();
    let count = parse_option(&args, "--tokens", 16usize)?;
    let seed = match option(&args, "--seed")? {
        Some(value) => value.parse()?,
        None => random_seed(),
    };
    let epochs = parse_option(&args, "--epochs", 3usize)?;
    let learning_rate = parse_option(&args, "--lr", 0.0003f32)?;
    let weight_decay = parse_option(&args, "--decay", 0.1f32)?;
    let max_stories = parse_option(&args, "--max-stories", 8usize)?;
    let max_bytes_per_story = parse_option(&args, "--max-bytes-per-story", 64usize)?;
    let tokenizer_max_stories = parse_option(&args, "--tokenizer-max-stories", max_stories)?;
    let tokenizer_max_bytes_per_story = parse_option(
        &args,
        "--tokenizer-max-bytes-per-story",
        max_bytes_per_story,
    )?;
    let validation_stories =
        parse_option(&args, "--validation-stories", DEFAULT_VALIDATION_STORIES)?;
    let validation_bytes_per_story = parse_option(
        &args,
        "--validation-bytes-per-story",
        DEFAULT_VALIDATION_BYTES_PER_STORY,
    )?;
    let top_k = parse_option(&args, "--top-k", 40usize)?;
    let temperature = parse_option(&args, "--temperature", 1.0f32)?;
    let quantization = option(&args, "--quantization")?;
    let load_checkpoint = option(&args, "--load-checkpoint")?;
    let state_update_scale = option(&args, "--state-update-scale")?
        .map(str::parse::<f32>)
        .transpose()?;
    let transient_hidden_ratio = option(&args, "--transient-hidden-ratio")?
        .map(str::parse::<f32>)
        .transpose()?;
    let tokenizer_from_checkpoint = option(&args, "--tokenizer-from-checkpoint")?;
    let hidden_dim = option(&args, "--hidden-dim")?
        .map(str::parse::<usize>)
        .transpose()?;
    let node_expert_groups = option(&args, "--node-expert-groups")?
        .map(str::parse::<usize>)
        .transpose()?;
    let model_size = option(&args, "--model-size")?.unwrap_or("default");
    let dry_run = args.iter().any(|argument| argument == "--dry-run");
    let inference_packed_ternary = args
        .iter()
        .any(|argument| argument == "--inference-packed-ternary");
    if model_size != "default" && model_size != "1b" {
        return Err(invalid_input(
            "--model-size must be either default or 1b",
        ));
    }
    if hidden_dim.is_some() && model_size != "default" {
        return Err(invalid_input(
            "--model-size and --hidden-dim cannot be used together",
        ));
    }
    let custom_tokenizer_limits = option(&args, "--tokenizer-max-stories")?.is_some()
        || option(&args, "--tokenizer-max-bytes-per-story")?.is_some();
    let save_checkpoint = option(&args, "--save-checkpoint")?;
    let import_lfm_state_binary = option(&args, "--import-lfm-state-binary")?;
    let inline_corpus = option(&args, "--corpus")?;
    let train_file = option(&args, "--train-file")?;
    let validation_file = option(&args, "--validation-file")?;
    let backend = if dry_run {
        "cpu"
    } else {
        option(&args, "--backend")?.unwrap_or("cuda")
    };
    let chat = args.iter().any(|argument| argument == "--chat");
    let response_only = args.iter().any(|argument| argument == "--response-only");

    if inline_corpus.is_some() && train_file.is_some() {
        return Err(invalid_input(
            "use either --corpus or --train-file, not both",
        ));
    }
    if validation_file.is_some()
        && inline_corpus.is_none()
        && train_file.is_none()
        && load_checkpoint.is_none()
    {
        return Err(invalid_input(
            "--validation-file requires training data or --load-checkpoint",
        ));
    }
    if max_stories == 0 || max_bytes_per_story < 2 {
        return Err(invalid_input(
            "--max-stories must be positive and --max-bytes-per-story must be at least 2",
        ));
    }
    if tokenizer_max_stories == 0 || tokenizer_max_bytes_per_story < 2 {
        return Err(invalid_input(
            "--tokenizer-max-stories must be positive and --tokenizer-max-bytes-per-story must be at least 2",
        ));
    }
    if validation_stories == 0 || validation_bytes_per_story < 2 {
        return Err(invalid_input(
            "--validation-stories must be positive and --validation-bytes-per-story must be at least 2",
        ));
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err(invalid_input("--lr must be a positive finite number"));
    }
    if !weight_decay.is_finite() || weight_decay < 0.0 {
        return Err(invalid_input(
            "--decay must be a non-negative finite number",
        ));
    }
    if top_k == 0 {
        return Err(invalid_input("--top-k must be positive"));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(invalid_input(
            "--temperature must be a positive finite number",
        ));
    }
    if quantization.is_some_and(|mode| mode != "fp32" && mode != "ternary") {
        return Err(invalid_input(
            "--quantization must be either fp32 or ternary",
        ));
    }
    if backend != "cpu" && backend != "cuda" {
        return Err(invalid_input("--backend must be either cpu or cuda"));
    }
    #[cfg(not(feature = "cuda"))]
    if backend == "cuda" {
        return Err(invalid_input(
            "CUDA backend unavailable; rebuild with --features cuda",
        ));
    }
    if hidden_dim == Some(0) {
        return Err(invalid_input("--hidden-dim must be positive"));
    }
    if node_expert_groups == Some(0) {
        return Err(invalid_input("--node-expert-groups must be positive"));
    }
    if hidden_dim.is_some() && load_checkpoint.is_some() {
        return Err(invalid_input(
            "--hidden-dim can only be used for a new model; a checkpoint determines its dimensions",
        ));
    }
    if tokenizer_from_checkpoint.is_some() && load_checkpoint.is_some() {
        return Err(invalid_input(
            "--tokenizer-from-checkpoint cannot be combined with --load-checkpoint",
        ));
    }
    if let Some(path) = import_lfm_state_binary.as_deref() {
        if !std::path::Path::new(path).is_file() {
            return Err(invalid_input(
                "--import-lfm-state-binary file does not exist",
            ));
        }
    }
    if tokenizer_from_checkpoint.is_some() && custom_tokenizer_limits {
        return Err(invalid_input(
            "--tokenizer-from-checkpoint cannot be combined with tokenizer sampling limits",
        ));
    }
    if custom_tokenizer_limits && load_checkpoint.is_some() {
        return Err(invalid_input(
            "tokenizer sampling limits can only be used for a new model; a checkpoint already contains its tokenizer",
        ));
    }
    if let Some(path) = load_checkpoint {
        let extension = path.to_ascii_lowercase();
        if !extension.ends_with(".lala") && !extension.ends_with(".velocity") {
            return Err(invalid_input(
                "--load-checkpoint must use a .lala or .velocity checkpoint",
            ));
        }
    }
    if let Some(path) = save_checkpoint {
        if !path.to_ascii_lowercase().ends_with(".lala") {
            return Err(invalid_input(
                "--save-checkpoint must use a .lala checkpoint",
            ));
        }
    }

    #[cfg(feature = "cuda")]
    if backend == "cuda" {
        let cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin";
        if std::path::Path::new(cuda_bin).is_dir() {
            let current_path = std::env::var_os("PATH").unwrap_or_default();
            let mut paths = vec![std::ffi::OsString::from(cuda_bin)];
            paths.extend(std::env::split_paths(&current_path).map(|path| path.into_os_string()));
            unsafe {
                std::env::set_var("PATH", std::env::join_paths(paths)?);
            }
        }
        unsafe {
            std::env::set_var(
                "CUDARC_CUDA_ROOT",
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
            );
        }
        lala::cuda::verify_runtime()
            .map_err(|error| invalid_input(&format!("CUDA backend unavailable: {error}")))?;
        println!(
            "Backend: CUDA ({}; Adam updates on GPU)",
            lala::cuda::device_name().unwrap_or_else(|error| error)
        );
    }
    #[cfg(not(feature = "cuda"))]
    if backend == "cuda" {
        unreachable!();
    }
    if backend == "cpu" {
        println!("Backend: CPU (Rayon)");
    }

    println!("Seed: {seed} (reuse with --seed to reproduce)");
    if top_k == 1 {
        println!("Sampling: greedy (top-k 1; seed and temperature do not affect token choices)");
    }

    let training_corpus = match (inline_corpus, train_file) {
        (Some(text), None) => Some(text.to_string()),
        (None, Some(path)) => Some(fs::read_to_string(path)?),
        (None, None) => None,
        (Some(_), Some(_)) => unreachable!(),
    };
    let imported_tokenizer = tokenizer_from_checkpoint
        .map(|path| VelocitySession::load_checkpoint(path).map(|source| source.tokenizer().clone()))
        .transpose()?;

    let mut config = VelocityConfig::default();
    if let Some(hidden_dim) = hidden_dim {
        config.hidden_dim = hidden_dim;
    } else if model_size == "1b" {
        config.hidden_dim = ONE_BILLION_MODEL_HIDDEN_DIM;
    }
    if let Some(groups) = node_expert_groups {
        if groups > config.nodes {
            return Err(invalid_input(
                "--node-expert-groups cannot exceed the number of graph nodes",
            ));
        }
        config.node_expert_groups = groups;
    }
    if load_checkpoint.is_none() {
        let parameter_capacity = estimate_parameter_count(&config, VOCAB_SIZE)
            .ok_or_else(|| invalid_input("--hidden-dim is too large"))?;
        if parameter_capacity > MAX_PARAMETER_COUNT {
            return Err(invalid_input(
                "--hidden-dim would exceed the 1.2B allocated-parameter limit",
            ));
        }
        if dry_run {
            let fp32_bytes = parameter_capacity
                .checked_mul(4)
                .ok_or_else(|| invalid_input("model size overflow"))?;
            println!(
                "Model size preset: {}",
                if model_size == "1b" { "1B" } else { "default" }
            );
            println!(
                "Dry run: hidden dim {}, allocated parameters {}, weights {:.2} GB FP32",
                config.hidden_dim,
                parameter_capacity,
                fp32_bytes as f64 / 1_073_741_824.0,
            );
            println!(
                "Estimated training RAM: {:.2} GB (FP32 weights + Adam moments)",
                (fp32_bytes as f64 * 3.0) / 1_073_741_824.0,
            );
            println!(
                "Estimated checkpoint size: {:.2} GB (weights and Adam state)",
                (fp32_bytes as f64 * 3.0) / 1_073_741_824.0,
            );
            return Ok(());
        }
    }

    let mut session = match load_checkpoint {
        Some(path) => VelocitySession::load_checkpoint(path)?,
        None => VelocitySession::new(config),
    };
    if let Some(groups) = node_expert_groups {
        session
            .set_node_expert_groups(groups)
            .map_err(|error| invalid_input(&error.to_string()))?;
    }
    println!("Node expert groups: {}", session.node_expert_groups());
    let allocated_parameter_count = session.allocated_parameter_count();
    if allocated_parameter_count > MAX_SAFE_FP32_MODEL_PARAMETERS {
        println!(
            "Large-model warning: {} allocated parameters; expect substantial RAM/disk usage.",
            allocated_parameter_count
        );
        if backend == "cuda" {
            return Err(invalid_input(
                "models above 1.1B parameters are not supported on CUDA training with the 6GB GPU; use --backend cpu",
            ));
        }
    }
    if let Some(path) = import_lfm_state_binary {
        session
            .import_lfm_state_weights(std::path::Path::new(&path))
            .map_err(|error| invalid_input(&format!("failed to import LFM state weights: {error}")))?;
        println!("LFM state weights imported: {path}");
    }
    if let Some(scale) = state_update_scale {
        session
            .set_state_update_scale(scale)
            .map_err(|error| invalid_input(&error))?;
        println!("Recurrent state update scale: {scale}");
    }
    if let Some(ratio) = transient_hidden_ratio {
        session
            .set_transient_hidden_ratio(ratio)
            .map_err(|error| invalid_input(&error))?;
        println!("Transient hidden ratio: {ratio}");
    }
    #[cfg(feature = "cuda")]
    if backend == "cuda" {
        session.enable_cuda_training();
    }
    if let Some(tokenizer) = imported_tokenizer {
        session.set_tokenizer(tokenizer);
    } else if training_corpus.is_some() && load_checkpoint.is_none() {
        if let Some(corpus) = training_corpus.as_deref() {
            let tokenizer = ByteBpeTokenizer::train_seeded(
                corpus,
                VOCAB_SIZE,
                Some(tokenizer_max_stories),
                Some(tokenizer_max_bytes_per_story),
                seed,
            );
            session.set_tokenizer(tokenizer);
        }
    }
    if training_corpus.is_some() {
        session.enable_eos_token();
    }
    if let Some(mode) = quantization {
        let enable_ternary = mode == "ternary";
        if load_checkpoint.is_some() && enable_ternary != session.ternary_qat_enabled() {
            return Err(invalid_input(
                "quantization mode must match the loaded checkpoint; use --quantization ternary when creating a new ternary-QAT model",
            ));
        }
        if load_checkpoint.is_none() {
            session.set_ternary_qat(enable_ternary);
        }
    }
    println!(
        "VELOCITY-C32 prototype: {} nodes, {} directed edges",
        session.graph_nodes(),
        session.edge_count().min(MAX_EDGES)
    );
    println!("Tokenizer vocabulary: {}", session.tokenizer_vocab_size());
    if let Some(path) = tokenizer_from_checkpoint {
        println!("Tokenizer copied from checkpoint: {path}");
    }
    if training_corpus.is_some() && load_checkpoint.is_none() && tokenizer_from_checkpoint.is_none()
    {
        println!(
            "Tokenizer training sample: up to {} documents, {} bytes/document",
            tokenizer_max_stories, tokenizer_max_bytes_per_story
        );
    }
    println!(
        "Model parameters: {} active / {} allocated (FP32)",
        session.active_parameter_count(),
        session.allocated_parameter_count()
    );
    println!(
        "Training weights: {}",
        if session.ternary_qat_enabled() {
            "ternary QAT (FP32 master weights and Adam state)"
        } else {
            "FP32"
        }
    );

    if let Some(corpus) = training_corpus.as_deref() {
        if epochs == 0 {
            return Err(invalid_input("--epochs must be positive"));
        }
        println!(
            "Training corpus: {} bytes; sampling up to {} documents across the corpus, {} bytes/document",
            corpus.len(),
            max_stories,
            max_bytes_per_story
        );
        if response_only {
            println!("Training loss targets: assistant replies only");
        }
        let report_progress = |epoch, completed, total| {
            if completed % 8 == 0 || completed == total {
                println!("Epoch {epoch}/{epochs}: {completed}/{total} documents");
            }
        };
        let losses = if response_only {
            session
                .train_response_only_documents_seeded_with_progress(
                    corpus,
                    epochs,
                    learning_rate,
                    weight_decay,
                    Some(max_stories),
                    Some(max_bytes_per_story),
                    seed,
                    report_progress,
                )
                .map_err(|error| invalid_input(&error))?
        } else {
            session.train_documents_seeded_with_progress(
                corpus,
                epochs,
                learning_rate,
                weight_decay,
                Some(max_stories),
                Some(max_bytes_per_story),
                seed,
                report_progress,
            )
        };
        println!("Training losses: {losses:?}");
    }

    if let Some(path) = validation_file {
        let validation = fs::read_to_string(path)?;
        let validation_loss = if response_only {
            session
                .evaluate_response_only_documents_seeded(
                    &validation,
                    Some(validation_stories),
                    Some(validation_bytes_per_story),
                    0x7661_6C69_6461_7465,
                )
                .map_err(|error| invalid_input(&error))?
        } else {
            session.evaluate_documents_seeded(
                &validation,
                Some(validation_stories),
                Some(validation_bytes_per_story),
                0x7661_6C69_6461_7465,
            )
        };
        let loss = validation_loss
            .ok_or_else(|| invalid_input("validation file has no usable assistant responses"))?;
        if response_only {
            println!("Validation loss targets: assistant replies only");
        }
        println!(
            "Validation loss (fixed sample: up to {validation_stories} documents, {validation_bytes_per_story} bytes/document): {loss:.4}"
        );
    }

    let chat_prompt = if chat {
        format!("ユーザー:{prompt}\nアシスタント:")
    } else {
        prompt.clone()
    };
    let prompt_tokens = session.encode_text(&chat_prompt);
    if inference_packed_ternary {
        session.set_ternary_qat(true);
        println!("Inference weights: packed ternary");
    }
    session.set_packed_state_inference(true);
    println!(
        "Prompt tokens: {}; vocab: {}",
        prompt_tokens.len(),
        session.tokenizer_vocab_size()
    );
    let prefill_started = Instant::now();
    session.prefill(&prompt_tokens);
    let prefill_elapsed = prefill_started.elapsed();

    let mut generated_tokens = Vec::with_capacity(count);
    let mut random_seed = seed;
    let mut generated_text = None;
    let decode_started = Instant::now();
    for _ in 0..count {
        random_seed = random_seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1);
        let token = session.sample_next_token_with_temperature(random_seed, top_k, temperature);
        if session.eos_token_id() == Some(token) {
            break;
        }
        generated_tokens.push(token);
        if chat {
            let decoded = session.decode_bytes(&generated_tokens);
            if let Some(end) = chat_turn_boundary(&decoded) {
                generated_text = Some(decoded[..end].to_string());
                break;
            }
        }
        session.forward_token(token);
    }
    let decode_elapsed = decode_started.elapsed();
    let generated_text =
        generated_text.unwrap_or_else(|| session.decode_bytes(&generated_tokens));

    println!(
        "Prompt: {}",
        if chat {
            chat_prompt.as_str()
        } else {
            prompt.as_str()
        }
    );
    println!("Generated: {generated_text}");
    println!(
        "Inference: prefill {:.3}s ({} tok, {:.1} tok/s); decode {:.3}s ({} tok, {:.1} tok/s)",
        prefill_elapsed.as_secs_f64(),
        prompt_tokens.len(),
        prompt_tokens.len() as f64 / prefill_elapsed.as_secs_f64().max(f64::EPSILON),
        decode_elapsed.as_secs_f64(),
        generated_tokens.len(),
        generated_tokens.len() as f64 / decode_elapsed.as_secs_f64().max(f64::EPSILON),
    );
    if let Some(path) = save_checkpoint {
        let was_ternary = inference_packed_ternary;
        if was_ternary {
            session.set_ternary_qat(false);
        }
        session.save_checkpoint(path)?;
        println!("Checkpoint saved: {path}");
        if was_ternary {
            session.set_ternary_qat(true);
        }
    }
    Ok(())
}

fn random_seed() -> u64 {
    RandomState::new().build_hasher().finish()
}

fn chat_turn_boundary(text: &str) -> Option<usize> {
    ["\nユーザー:", "\nアシスタント:"]
        .iter()
        .filter_map(|marker| text.find(marker))
        .min()
}

fn estimate_parameter_count(config: &VelocityConfig, vocab_size: usize) -> Option<usize> {
    let token_weights = vocab_size.checked_mul(config.hidden_dim)?.checked_mul(2)?;
    let node_bias = config.nodes.checked_mul(config.hidden_dim)?;
    let node_input_scale = config.nodes.checked_mul(config.hidden_dim)?;
    let graph_edges = config.nodes.checked_mul(config.max_degree)?;
    let gate_and_message = graph_edges
        .checked_mul(config.graph_blocks)?
        .checked_mul(2)?;
    let update_weights = config
        .persistent_dim
        .checked_mul(config.hidden_dim.checked_add(config.persistent_dim)?)?
        .checked_mul(config.node_expert_groups)?
        .checked_mul(config.graph_blocks)?;
    let readout_weights = config
        .hidden_dim
        .checked_mul(config.nodes.checked_mul(config.transient_dim)?)?;

    token_weights
        .checked_add(node_bias)?
        .checked_add(node_input_scale)?
        .checked_add(gate_and_message)?
        .checked_add(update_weights)
        .and_then(|count| count.checked_add(update_weights))
        .and_then(|count| count.checked_add(readout_weights))
}

fn option<'a>(args: &'a [String], name: &str) -> Result<Option<&'a str>, Box<dyn Error>> {
    match args.iter().position(|argument| argument == name) {
        Some(index) => args
            .get(index + 1)
            .map(|value| Some(value.as_str()))
            .ok_or_else(|| invalid_input(&format!("{name} requires a value"))),
        None => Ok(None),
    }
}

fn parse_option<T>(args: &[String], name: &str, default: T) -> Result<T, Box<dyn Error>>
where
    T: FromStr,
    T::Err: Error + 'static,
{
    match option(args, name)? {
        Some(value) => Ok(value.parse()?),
        None => Ok(default),
    }
}

fn invalid_input(message: &str) -> Box<dyn Error> {
    Box::new(io::Error::new(io::ErrorKind::InvalidInput, message))
}

#[cfg(test)]
mod tests {
    use super::chat_turn_boundary;

    #[test]
    fn chat_generation_stops_before_the_next_role_header() {
        assert_eq!(
            chat_turn_boundary("返答です。\nユーザー:次の発言"),
            Some("返答です。".len())
        );
        assert_eq!(
            chat_turn_boundary("返答です。\nアシスタント:次の返答"),
            Some("返答です。".len())
        );
    }

    #[test]
    fn chat_generation_keeps_text_without_a_role_boundary() {
        assert_eq!(chat_turn_boundary("こんにちは。元気ですか？"), None);
    }
}

