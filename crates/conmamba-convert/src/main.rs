//! Converts the ConMamba-uk ONNX export (e.g. `onnx/model.int8w32.onnx` of
//! `Yehor/conmamba-uk-107m-long`) into Burn code with `burn-onnx`.
//!
//! Output, in `--out-dir`:
//! - `conmamba.rs`  : the generated `Model` (include it from the inference crate)
//! - `conmamba.bpk` : the weights in Burnpack format
//!
//! Before burn-onnx runs, the graph is rewritten (see [`rewrite`]) to replace the operators
//! burn-onnx 0.22 cannot import (`com.microsoft::MatMulNBits`, a `SplitToSequence` with a
//! runtime chunk size) by standard equivalents. The rewritten model is written to a staging
//! directory as `conmamba.onnx`, since burn-onnx names its outputs after the input file.
//!
//! After burn-onnx runs, the generated code is rewritten too (see [`ssd`]): the quadratic
//! Mamba-2 scan of every layer is replaced by the chunked, linear-time form.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use burn_onnx::{LoadStrategy, ModelGen};
use clap::Parser;
use onnx_ir::{Message, ModelProto};

mod rewrite;
mod ssd;

/// Name of the generated module: `<name>.rs` and `<name>.bpk`.
const MODEL_NAME: &str = "conmamba";

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// ONNX model to convert, e.g. model.int8w32.onnx
    /// (`hf download Yehor/conmamba-uk-107m-long onnx/model.int8w32.onnx --local-dir .`).
    #[arg(required_unless_present = "patch_code")]
    onnx: Option<PathBuf>,

    /// Keep the exported quadratic Mamba scan instead of the chunked one (slower; memory grows
    /// with the square of the length). For comparisons.
    #[arg(long)]
    quadratic_ssd: bool,

    /// Do not convert: apply the chunked-scan rewrite to already generated code, in place.
    #[arg(long, value_name = "FILE.rs", conflicts_with = "onnx")]
    patch_code: Option<PathBuf>,

    /// Directory for conmamba.rs and conmamba.bpk.
    #[arg(long, default_value = "model")]
    out_dir: PathBuf,

    /// Embed the weights in the generated source instead of writing a separate .bpk.
    #[arg(long)]
    embed_weights: bool,

    /// Also write the parsed ONNX graph as text (debugging aid).
    #[arg(long)]
    debug_graph: bool,

    /// Disable burn-onnx graph simplification (constant folding, CSE, ...).
    #[arg(long)]
    no_simplify: bool,

    /// Show burn-onnx progress (-v: info, -vv: debug). Default: warnings and errors only.
    #[arg(short, long, action = clap::ArgAction::Count)]
    verbose: u8,

    /// Also save the rewritten ONNX model (standard operators only, float weights) here,
    /// e.g. to compare it with the original in ONNX Runtime.
    #[arg(long)]
    save_rewritten: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();

    init_logging(args.verbose);

    if let Some(path) = &args.patch_code {
        return patch_code(path);
    }
    let onnx = args.onnx.as_deref().expect("clap requires it");
    let onnx = onnx
        .canonicalize()
        .with_context(|| format!("cannot open {}", onnx.display()))?;
    if !onnx.is_file() {
        bail!("{} is not a file", onnx.display());
    }

    std::fs::create_dir_all(&args.out_dir)
        .with_context(|| format!("cannot create {}", args.out_dir.display()))?;

    let staging = args.out_dir.join(".staging");
    let staged = stage_input(&onnx, &staging)?;
    let _cleanup = RemoveOnDrop(staging.clone());
    if let Some(path) = &args.save_rewritten {
        std::fs::copy(&staged, path).with_context(|| format!("cannot write {}", path.display()))?;
        eprintln!("rewritten ONNX saved to {}", path.display());
    }

    eprintln!(
        "converting {} -> {}",
        onnx.display(),
        args.out_dir.display()
    );
    let started = std::time::Instant::now();

    // ModelGen reports failures (unsupported ops, type inference errors) by panicking;
    // let the panic message reach the user but still clean up the staging directory.
    let result = std::panic::catch_unwind(|| {
        ModelGen::new()
            .input(staged.to_str().expect("staging path is valid UTF-8"))
            .out_dir(
                args.out_dir
                    .to_str()
                    .context("--out-dir must be valid UTF-8")
                    .unwrap(),
            )
            .load_strategy(if args.embed_weights {
                LoadStrategy::Embedded
            } else {
                LoadStrategy::File
            })
            .development(args.debug_graph)
            .simplify(!args.no_simplify)
            .run_from_cli();
    });
    if result.is_err() {
        bail!("burn-onnx failed to convert {}", onnx.display());
    }

    let rs = args.out_dir.join(format!("{MODEL_NAME}.rs"));
    let bpk = args.out_dir.join(format!("{MODEL_NAME}.bpk"));
    if !args.quadratic_ssd {
        patch_code(&rs)?;
    }
    eprintln!("done in {:.1?}", started.elapsed());
    eprintln!("  code:    {}", rs.display());
    if !args.embed_weights {
        eprintln!("  weights: {} ({} MB)", bpk.display(), file_mb(&bpk));
    }
    Ok(())
}

/// Rewrites the Mamba scans of the generated code at `path` (see [`ssd`]), in place.
fn patch_code(path: &Path) -> Result<()> {
    let code =
        std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    let (code, layers) =
        ssd::rewrite(&code).with_context(|| format!("cannot rewrite {}", path.display()))?;
    std::fs::write(path, code).with_context(|| format!("cannot write {}", path.display()))?;
    eprintln!("rewrote the Mamba scan of {layers} layers to the chunked form");
    Ok(())
}

/// Reads the model, applies the graph rewrites and writes it to `<staging>/conmamba.onnx`.
/// External-data files next to the model, if any, are linked alongside it.
fn stage_input(onnx: &Path, staging: &Path) -> Result<PathBuf> {
    let _ = std::fs::remove_dir_all(staging);
    std::fs::create_dir_all(staging)?;

    let bytes = std::fs::read(onnx).with_context(|| format!("cannot read {}", onnx.display()))?;
    let mut model = ModelProto::parse_from_bytes(&bytes).context("not an ONNX model")?;
    drop(bytes);
    let report = rewrite::rewrite(&mut model)?;
    eprintln!(
        "rewrote {} MatMulNBits -> MatMul, {} dynamic SplitToSequence -> Split, {} DFT dft_length, {} infinite Clip bounds, {} zero Conv biases",
        report.matmul_nbits,
        report.split_to_sequence,
        report.dft_length,
        report.clip_bounds,
        report.zero_conv_bias
    );
    let staged = staging.join(format!("{MODEL_NAME}.onnx"));
    std::fs::write(&staged, model.write_to_bytes()?)
        .with_context(|| format!("cannot write {}", staged.display()))?;

    // ONNX external data is referenced by relative file name from the model's directory.
    if let Some(dir) = onnx.parent() {
        for entry in std::fs::read_dir(dir)?.flatten() {
            let path = entry.path();
            let is_data = path
                .extension()
                .is_some_and(|e| e == "data" || e == "onnx_data" || e == "bin");
            if is_data && path.is_file() {
                link_or_copy(&path, &staging.join(entry.file_name()))?;
            }
        }
    }
    Ok(staged)
}

/// burn-onnx installs a DEBUG-level logger unless one is already set, so install ours first.
fn init_logging(verbose: u8) {
    use tracing_subscriber::filter::{LevelFilter, Targets};
    use tracing_subscriber::prelude::*;

    let level = match verbose {
        0 => LevelFilter::WARN,
        1 => LevelFilter::INFO,
        _ => LevelFilter::DEBUG,
    };
    // onnx-ir warns "Input ... not found, should only happen when peeking" whenever it looks
    // ahead past a node to fuse MatMul + Add into Linear; that is expected, so hide it by default.
    let peeking = if verbose == 0 {
        LevelFilter::ERROR
    } else {
        level
    };
    let filter = Targets::new()
        .with_default(level)
        .with_target("onnx_ir::graph_state", peeking);
    let _ = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .without_time()
                .with_writer(std::io::stderr)
                .with_filter(filter),
        )
        .try_init();
}

struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn link_or_copy(from: &Path, to: &Path) -> Result<()> {
    #[cfg(unix)]
    if std::os::unix::fs::symlink(from, to).is_ok() {
        return Ok(());
    }
    if std::fs::hard_link(from, to).is_ok() {
        return Ok(());
    }
    std::fs::copy(from, to)
        .map(|_| ())
        .with_context(|| format!("cannot copy {} to {}", from.display(), to.display()))
}

fn file_mb(path: &Path) -> u64 {
    std::fs::metadata(path)
        .map(|m| m.len() / 1_000_000)
        .unwrap_or(0)
}
