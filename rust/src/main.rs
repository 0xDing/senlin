use clap::{Parser, ValueEnum};
use senlin_tokenizer_rs::{Coverage, Tokenizer, Trainer};
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;

#[derive(Clone, Copy, ValueEnum)]
enum Alphabet {
    Release,
    Observed,
}

/// Encode UTF-8 from stdin as a JSON array of text IDs.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Read a JSON array of text IDs and write UTF-8.
    #[arg(long, conflicts_with = "train")]
    decode: bool,
    /// Use an external vocabulary in place of the embedded 0.3.0 vocabulary.
    #[arg(long, conflicts_with = "train")]
    vocab: Option<PathBuf>,
    /// Fit UTF-8 records from stdin and save the resulting vocabulary at PATH.
    #[arg(long, value_name = "PATH")]
    train: Option<PathBuf>,
    /// Cap on text IDs including the 2,112 fallback IDs.
    #[arg(long, requires = "train", default_value_t = 129732)]
    vocab_size: u32,
    #[arg(long, requires = "train", value_enum, default_value = "release")]
    coverage: Alphabet,
}

fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(path) = args.train {
        let mut trainer = Trainer::new();
        let mut input = io::stdin().lock();
        let mut line = String::new();
        while input.read_line(&mut line)? != 0 {
            trainer.feed(&line)?;
            line.clear();
        }
        let coverage = match args.coverage {
            Alphabet::Release => Coverage::Release,
            Alphabet::Observed => Coverage::Observed,
        };
        let t = trainer.train(args.vocab_size, coverage)?;
        t.save(path)?;
        eprintln!("{} text IDs, SHA-256 {}", t.vocab_size(), t.fingerprint());
        return Ok(());
    }
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let tokenizer = args
        .vocab
        .map(Tokenizer::from_file)
        .transpose()?
        .unwrap_or_default();
    let mut output = io::BufWriter::new(io::stdout().lock());
    if args.decode {
        let ids: Vec<u32> = serde_json::from_str(&input)?;
        output.write_all(tokenizer.decode(&ids)?.as_bytes())?;
    } else {
        serde_json::to_writer(&mut output, &tokenizer.encode(&input))?;
        writeln!(output)?;
    }
    output.flush()?;
    Ok(())
}

fn main() {
    if let Err(error) = run(Args::parse()) {
        eprintln!("senlin-tokenizer-rs: {error}");
        std::process::exit(2);
    }
}
