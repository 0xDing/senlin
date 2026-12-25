use crate::{invalid, Error, Tokenizer, DIRECT, SPAN};
use daachorse::CharwiseDoubleArrayAhoCorasick;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, LazyLock};

const DATA: &[u8] = include_bytes!("../../src/senlin_tokenizer/pieces.json");
const SHA256: [u8; 32] =
    hex_literal::hex!("f98e6500b38e52341f77257b210727169501c086533229733edb1bac36d8dfd5");
const SPECIALS: [&str; 7] = ["bos", "eos", "pad", "assistant", "system", "user", "tool"];

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Spec {
    pub version: u32,
    pub max_span: usize,
    pub escape_log_prior: f64,
    pub pieces: Vec<(String, f64)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_special_tokens: Vec<String>,
}

pub(crate) struct Vocabulary {
    pub singles: Vec<Option<u32>>,
    pub matcher: Option<CharwiseDoubleArrayAhoCorasick<u32>>,
    pub pieces: Vec<String>,
    pub scores: Vec<(f64, usize)>,
    pub unknown: f64,
    specials: Vec<String>,
    bytes: Vec<u8>,
}

static DEFAULT: LazyLock<Tokenizer> = LazyLock::new(|| {
    assert_eq!(Sha256::digest(DATA).as_slice(), SHA256);
    Tokenizer::load(DATA.to_vec()).expect("Invalid pinned vocabulary")
});

impl Tokenizer {
    pub fn new() -> Self {
        DEFAULT.clone()
    }

    pub fn from_file(file: impl AsRef<Path>) -> Result<Self, Error> {
        Self::load(std::fs::read(file)?)
    }

    pub(crate) fn from_spec(spec: &Spec) -> Result<Self, Error> {
        Self::load(serde_json::to_vec(spec)?)
    }

    fn load(bytes: Vec<u8>) -> Result<Self, Error> {
        let spec: Spec = serde_json::from_slice(&bytes)?;
        if spec.version != 1
            || !(1..=SPAN).contains(&spec.max_span)
            || spec.pieces.is_empty()
            || !spec.escape_log_prior.is_finite()
            || spec.escape_log_prior > 0.0
        {
            return Err(invalid(
                "Expected a v1 Unigram vocabulary with finite log priors and span 1..8",
            ));
        }
        let mut specials: Vec<String> = SPECIALS.iter().map(|s| s.to_string()).collect();
        specials.extend(spec.extra_special_tokens);
        if specials.iter().any(|s| s.trim().is_empty())
            || specials.iter().collect::<HashSet<_>>().len() != specials.len()
        {
            return Err(invalid("Special token names must be nonempty and unique"));
        }
        if spec.pieces.len() + specials.len() > (i32::MAX as u32 - DIRECT) as usize {
            return Err(invalid("Too many IDs for int32"));
        }
        let mut singles = vec![None; 0x110000];
        let mut tail = 0x110000usize - 0x800;
        let mut scores = Vec::with_capacity(spec.pieces.len());
        let mut multi = Vec::new();
        for (i, (s, p)) in spec.pieces.iter().enumerate() {
            let n = s.chars().count();
            if !(1..=spec.max_span).contains(&n) || !p.is_finite() || *p > 0.0 {
                return Err(invalid(format!("Invalid piece or score at index {i}")));
            }
            scores.push((*p, n));
            if n == 1 {
                let c = s.chars().next().unwrap();
                if singles[c as usize].replace(i as u32).is_some() {
                    return Err(invalid("Duplicate single character"));
                }
                tail -= 1;
            } else {
                multi.push((s, i as u32));
            }
        }
        if tail == 0 {
            return Err(invalid("No scalars left for escape prior"));
        }
        let matcher = if multi.is_empty() {
            None
        } else {
            Some(
                CharwiseDoubleArrayAhoCorasick::with_values(multi)
                    .map_err(|e| invalid(e.to_string()))?,
            )
        };
        Ok(Self(Arc::new(Vocabulary {
            singles,
            matcher,
            scores,
            specials,
            bytes,
            pieces: spec.pieces.into_iter().map(|(s, _)| s).collect(),
            unknown: spec.escape_log_prior - (tail as f64).ln(),
        })))
    }

    /// Writes atomically, retaining the original vocabulary bytes and their checksum.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        let path = path.as_ref();
        let mut out = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
        out.write_all(&self.0.bytes)?;
        out.as_file().sync_all()?;
        out.persist(path).map_err(|e| e.error)?;
        Ok(())
    }

    pub fn fingerprint(&self) -> String {
        Sha256::digest(&self.0.bytes)
            .iter()
            .map(|v| format!("{v:02x}"))
            .collect()
    }

    pub fn vocab_size(&self) -> u32 {
        DIRECT + self.0.pieces.len() as u32
    }

    pub fn model_vocab_size(&self) -> u32 {
        self.vocab_size() + self.0.specials.len() as u32
    }

    pub fn special_tokens(&self) -> impl Iterator<Item = (&str, u32)> {
        self.0
            .specials
            .iter()
            .map(String::as_str)
            .zip(self.vocab_size()..)
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special_tokens()
            .find_map(|(key, id)| (key == name).then_some(id))
    }

    pub fn with_special_tokens(&self, names: &[String]) -> Result<Self, Error> {
        let mut spec: Spec = serde_json::from_slice(&self.0.bytes)?;
        spec.extra_special_tokens.extend_from_slice(names);
        Self::from_spec(&spec)
    }
}
