use crate::{invalid, vocabulary::Spec, Error, Tokenizer, DIRECT, SPAN};
use std::collections::{BTreeMap, BTreeSet};
use tokenizers::models::unigram::{Unigram, UnigramTrainer};
use unicode_general_category::get_general_category;

#[derive(Debug, Clone, Copy)]
pub enum Coverage {
    /// Retain the single-character repertoire of the released 0.3.0 vocabulary.
    Release,
    /// Keep observed characters and ASCII for small or specialized vocabularies.
    Observed,
}

/// Accumulates a vocabulary fitting sample, not the entire pretraining corpus.
#[derive(Default)]
pub struct Trainer {
    blocks: BTreeMap<String, u32>,
    counts: BTreeMap<char, u64>,
    total: u64,
}

fn allowed(s: &str) -> bool {
    let mut class = None;
    for c in s.trim().chars() {
        if c.is_whitespace() {
            return false;
        }
        let kind = match get_general_category(c).abbreviation().as_bytes()[0] {
            b'L' | b'M' => 0,
            b'N' => 1,
            _ => 2,
        };
        if class.replace(kind).is_some_and(|old| old != kind) {
            return false;
        }
    }
    true
}

impl Trainer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn feed(&mut self, text: &str) -> Result<(), Error> {
        let mut block = String::new();
        for (i, c) in text.chars().enumerate() {
            *self.counts.entry(c).or_default() += 1;
            self.total += 1;
            if self.total > i32::MAX as u64 {
                return Err(invalid(
                    "Unigram fitting sample exceeds the suffix array index range",
                ));
            }
            // The upstream trainer reserves NUL as the sentence boundary.
            if c != '\0' {
                block.push(c);
            }
            if ((i + 1) % 256 == 0 || c == '\0') && !block.is_empty() {
                *self.blocks.entry(std::mem::take(&mut block)).or_default() += 1;
            }
        }
        if !block.is_empty() {
            *self.blocks.entry(block).or_default() += 1;
        }
        Ok(())
    }

    /// The requested size is a cap on text IDs, including both fallback ranges.
    pub fn train(self, vocab_size: u32, coverage: Coverage) -> Result<Tokenizer, Error> {
        if self.total + self.blocks.len() as u64 > i32::MAX as u64 {
            return Err(invalid(
                "Sample plus sentence separators exceeds the suffix array index range",
            ));
        }
        if self.total == 0 {
            return Err(invalid("Empty fitting sample"));
        }
        let mut alphabet: BTreeSet<char> = (0..128u8)
            .map(char::from)
            .chain(self.counts.keys().copied())
            .collect();
        if matches!(coverage, Coverage::Release) {
            let base = Tokenizer::new();
            alphabet.extend(
                base.0
                    .pieces
                    .iter()
                    .zip(&base.0.scores)
                    .filter(|(_, (_, n))| *n == 1)
                    .map(|(s, _)| s.chars().next().unwrap()),
            );
        }
        let floor = DIRECT + alphabet.len() as u32;
        if vocab_size < floor || vocab_size > i32::MAX as u32 - 7 {
            return Err(invalid(format!(
                "Text vocabulary must fit {floor} reserved and single-character IDs and use int32"
            )));
        }
        let budget = (vocab_size - floor) as usize;
        let mut fitted = BTreeMap::new();
        if budget > 0 && self.blocks.keys().any(|s| s.chars().count() > 1) {
            let mut trainer = UnigramTrainer::default();
            trainer.show_progress = false;
            trainer.unk_token = Some("<unk>".into());
            trainer.max_piece_length = SPAN;
            let pool = budget.saturating_mul(2).min(self.total as usize);
            trainer.vocab_size = (self.counts.len() + 1 + pool) as u32;
            let mut model = Unigram::default();
            trainer
                .do_train(self.blocks.into_iter().collect(), &mut model)
                .map_err(|e| invalid(e.to_string()))?;
            // If EM prunes every seed, the trainer can assign +inf to required
            // singles. Treat those as unfitted and use their observed counts below.
            fitted.extend(model.iter().skip(1).filter(|(_, p)| p.is_finite()).cloned());
        }
        let n = self.total as f64;
        let esc = 1.0 / (n + 2.0);
        let unseen = (0x110000 - 0x800 - self.counts.len()) as f64;
        let tail = (0x110000 - 0x800 - alphabet.len()) as f64;
        if tail == 0.0 {
            return Err(invalid("No scalars left for escape prior"));
        }
        let mut pieces = Vec::new();
        for c in alphabet {
            let key = c.to_string();
            let prior = fitted
                .remove(&key)
                .unwrap_or_else(|| match self.counts.get(&c) {
                    Some(&count) => {
                        ((count as f64 + 0.1) / (n + 0.1 * self.counts.len() as f64)).ln()
                    }
                    None => (esc / unseen).ln(),
                });
            pieces.push((key, prior));
        }
        let mut multi: Vec<_> = fitted
            .into_iter()
            .filter(|(s, _)| (2..=SPAN).contains(&s.chars().count()) && allowed(s))
            .collect();
        multi.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        pieces.extend(multi.into_iter().take(budget));
        let unknown = esc * tail / unseen;
        let norm = (pieces.iter().map(|(_, p)| p.exp()).sum::<f64>() + unknown).ln();
        for (_, p) in &mut pieces {
            *p -= norm;
        }
        Tokenizer::from_spec(&Spec {
            version: 1,
            max_span: SPAN,
            escape_log_prior: unknown.ln() - norm,
            pieces,
            extra_special_tokens: vec![],
        })
    }
}
