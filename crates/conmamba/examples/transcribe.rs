//! Transcribe a 16 kHz WAV file on the CPU:
//!
//! ```sh
//! cargo run --release -p conmamba --example transcribe -- conmamba.bpk audio.wav
//! ```

use conmamba::{ConMamba, Device, Tokenizer, Transcriber};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(weights), Some(audio)) = (args.next(), args.next()) else {
        anyhow::bail!("usage: transcribe <conmamba.bpk> <audio.wav>");
    };

    let device = Device::default();
    let model = ConMamba::from_file(&weights, &device)?;
    let transcriber = Transcriber::new(model, Tokenizer::embedded()?)?;

    let transcript = transcriber.transcribe_file(&audio)?;
    for s in &transcript.segments {
        let lang = s.language.map_or("--", |l| l.code());
        println!("[{:7.2} - {:7.2}] {lang}  {}", s.start, s.end, s.text);
    }
    Ok(())
}
