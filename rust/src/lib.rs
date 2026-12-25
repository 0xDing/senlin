//! Unicode Unigram tokenizer. The built-in text IDs match senlin-tokenizer 0.3.0.
//!
//! ```
//! use senlin_tokenizer_rs::Tokenizer;
//! let t = Tokenizer::new();
//! assert_eq!(t.encode("新西兰𠮷"), [83297, 130, 2039]);
//! assert_eq!(t.decode(&[83297, 130, 2039]).unwrap(), "新西兰𠮷");
//! ```
use std::sync::Arc;

mod batch;
mod chat;
pub use batch::{Batch, BatchOptions, Example, Padding, Side};
pub use chat::{ChatTemplate, Content, Message};
mod trainer;
mod vocabulary;
pub use trainer::{Coverage, Trainer};
use vocabulary::Vocabulary;
#[cfg(feature = "python")]
mod python;

const LOW: u32 = 0x110000 >> 10;
const DIRECT: u32 = LOW + 1024;
const SPAN: usize = 8;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Decode(#[from] DecodeError),
    #[error("{0}")]
    Invalid(String),
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

#[derive(Clone, Copy)]
enum Step {
    Piece(u32),
    Escape(char),
}

/// Clones share the immutable vocabulary. Each encoding owns its search state.
#[derive(Clone)]
pub struct Tokenizer(Arc<Vocabulary>);

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer {
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let vocab = &self.0;
        let mut hits = vocab
            .matcher
            .iter()
            .flat_map(|m| m.find_overlapping_iter(text))
            .peekable();
        let mut path = Vec::with_capacity(text.chars().count());
        let mut best = [0.0; SPAN];
        for (offset, c) in text.char_indices() {
            let end = path.len() + 1;
            let (mut step, prior) = match vocab.singles[c as usize] {
                Some(i) => (Step::Piece(i), vocab.scores[i as usize].0),
                None => (Step::Escape(c), vocab.unknown),
            };
            let mut score = best[(end - 1) % SPAN] + prior;
            let mut width = 1;
            // Match offsets count UTF-8 bytes. Path lengths count Unicode scalars.
            let byte_end = offset + c.len_utf8();
            while let Some(hit) = hits.next_if(|m| m.end() == byte_end) {
                let index = hit.value();
                let (prior, n) = vocab.scores[index as usize];
                let candidate = best[(end - n) % SPAN] + prior;
                if candidate > score || (candidate == score && n > width) {
                    score = candidate;
                    width = n;
                    step = Step::Piece(index);
                }
            }
            best[end % SPAN] = score;
            path.push(step);
        }
        let mut ids = Vec::new();
        while let Some(step) = path.pop() {
            match step {
                Step::Piece(i) => {
                    ids.push(DIRECT + i);
                    path.truncate(path.len() + 1 - vocab.scores[i as usize].1);
                }
                Step::Escape(c) => {
                    ids.push(LOW + (c as u32 & 1023));
                    ids.push(c as u32 >> 10);
                }
            }
        }
        ids.reverse();
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, DecodeError> {
        self.decode_with_special_tokens(ids, false)
    }

    pub fn decode_with_special_tokens(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, DecodeError> {
        let mut decoder = Decoder::default();
        for &id in ids {
            decoder.consume(self, id, skip_special_tokens)?;
        }
        decoder.finish()
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum DecodeError {
    #[error("Invalid text ID")]
    InvalidId,
    #[error("Expected low bits of a Unicode scalar")]
    ExpectedLow,
    #[error("Invalid Unicode scalar")]
    InvalidScalar,
    #[error("Unexpected low bits of a Unicode scalar")]
    UnexpectedLow,
    #[error("Incomplete Unicode scalar")]
    Incomplete,
}

#[derive(Default)]
struct Decoder {
    text: String,
    high: Option<u32>,
}

impl Decoder {
    fn consume(
        &mut self,
        tokenizer: &Tokenizer,
        id: u32,
        skip_special_tokens: bool,
    ) -> Result<(), DecodeError> {
        if skip_special_tokens
            && (tokenizer.vocab_size()..tokenizer.model_vocab_size()).contains(&id)
        {
            return if self.high.is_some() {
                Err(DecodeError::ExpectedLow)
            } else {
                Ok(())
            };
        }
        if id >= tokenizer.vocab_size() {
            return Err(DecodeError::InvalidId);
        }
        if let Some(high) = self.high.take() {
            if !(LOW..DIRECT).contains(&id) {
                return Err(DecodeError::ExpectedLow);
            }
            let scalar = (high << 10) | (id - LOW);
            self.text
                .push(char::from_u32(scalar).ok_or(DecodeError::InvalidScalar)?);
        } else if id >= DIRECT {
            self.text
                .push_str(&tokenizer.0.pieces[(id - DIRECT) as usize]);
        } else if id < LOW {
            self.high = Some(id);
        } else {
            return Err(DecodeError::UnexpectedLow);
        }
        Ok(())
    }

    fn finish(self) -> Result<String, DecodeError> {
        if self.high.is_some() {
            return Err(DecodeError::Incomplete);
        }
        Ok(self.text)
    }
}
