use crate::{invalid, DecodeError, Error, Tokenizer, DIRECT, LOW};
use rayon::prelude::*;
use serde::Deserialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Padding {
    #[default]
    None,
    Longest,
    MaxLength,
}

#[derive(Debug, Clone, Copy)]
pub struct BatchOptions {
    pub padding: Padding,
    pub padding_side: Side,
    pub max_length: Option<usize>,
    pub truncation: Option<Side>,
    pub add_special_tokens: bool,
    pub pack: bool,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            padding: Padding::None,
            padding_side: Side::Right,
            max_length: None,
            truncation: None,
            add_special_tokens: false,
            pack: false,
        }
    }
}

impl BatchOptions {
    fn limit(&self) -> Result<usize, Error> {
        if self.max_length.is_none()
            && (self.pack || self.padding == Padding::MaxLength || self.truncation.is_some())
        {
            return Err(invalid(
                "Packing, fixed padding and truncation require max_length",
            ));
        }
        let limit = self.max_length.unwrap_or(i32::MAX as usize);
        if limit == 0 || limit > i32::MAX as usize {
            return Err(invalid("max_length must be a positive int32"));
        }
        Ok(limit)
    }
}

#[derive(Debug, Clone)]
pub struct Example {
    pub ids: Vec<u32>,
    /// True at supervised target tokens, before the language model's causal shift.
    pub loss_mask: Vec<bool>,
}

#[derive(Default, Debug)]
pub struct Batch {
    pub input_ids: Vec<i32>,
    pub attention_mask: Vec<bool>,
    pub loss_mask: Vec<bool>,
    pub labels: Vec<i64>,
    pub position_ids: Vec<i32>,
    pub sequence_ids: Vec<i32>,
    /// Offsets into the physical, possibly padded buffers.
    pub row_offsets: Vec<i32>,
    /// Nonempty sequence boundaries after removing padding.
    pub cu_seqlens: Vec<i32>,
}

impl Batch {
    fn pad(&mut self, pad: i32, count: usize) {
        let end = self.input_ids.len() + count;
        self.input_ids.resize(end, pad);
        self.attention_mask.resize(end, false);
        self.loss_mask.resize(end, false);
        self.labels.resize(end, -100);
        self.position_ids.resize(end, 0);
        self.sequence_ids.resize(end, -1);
    }

    fn append(&mut self, seq: &Example, index: usize) {
        if seq.ids.is_empty() {
            return;
        }
        let start = self.input_ids.len();
        let end = start + seq.ids.len();
        self.input_ids.extend(seq.ids.iter().map(|&id| id as i32));
        self.attention_mask.resize(end, true);
        self.sequence_ids.resize(end, index as i32);
        self.position_ids.extend(0..seq.ids.len() as i32);
        self.loss_mask.extend_from_slice(&seq.loss_mask);
        self.loss_mask[start] = false;
        self.labels.extend(
            seq.ids
                .iter()
                .zip(&self.loss_mask[start..])
                .map(|(&id, &train)| if train { id as i64 } else { -100 }),
        );
        self.cu_seqlens
            .push(self.cu_seqlens.last().unwrap() + seq.ids.len() as i32);
    }
}

fn truncate(ids: &mut Vec<u32>, limit: usize, side: Side) {
    if ids.len() <= limit {
        return;
    }
    match side {
        Side::Right => {
            let end = limit - usize::from(limit > 0 && ids[limit - 1] < LOW);
            ids.truncate(end);
        }
        Side::Left => {
            let mut start = ids.len() - limit;
            if start < ids.len() && (LOW..DIRECT).contains(&ids[start]) {
                start += 1;
            }
            ids.drain(..start);
        }
    }
}

impl Tokenizer {
    pub fn encode_batch<S: AsRef<str> + Sync>(&self, texts: &[S]) -> Vec<Vec<u32>> {
        texts.par_iter().map(|s| self.encode(s.as_ref())).collect()
    }

    pub fn decode_batch(
        &self,
        ids: &[Vec<u32>],
        skip_special_tokens: bool,
    ) -> Result<Vec<String>, DecodeError> {
        ids.par_iter()
            .map(|row| self.decode_with_special_tokens(row, skip_special_tokens))
            .collect()
    }

    pub fn batch<S: AsRef<str> + Sync>(
        &self,
        texts: &[S],
        o: &BatchOptions,
    ) -> Result<Batch, Error> {
        let limit = o
            .limit()?
            .checked_sub(if o.add_special_tokens { 2 } else { 0 })
            .ok_or_else(|| invalid("Need two positions for BOS and EOS"))?;
        let bos = self.special_id("bos").unwrap();
        let eos = self.special_id("eos").unwrap();
        let examples: Vec<Example> = texts
            .par_iter()
            .map(|s| {
                let mut ids = self.encode(s.as_ref());
                if let Some(side) = o.truncation {
                    truncate(&mut ids, limit, side);
                }
                if o.add_special_tokens {
                    ids.insert(0, bos);
                    ids.push(eos);
                }
                Example {
                    loss_mask: vec![true; ids.len()],
                    ids,
                }
            })
            .collect();
        self.layout(examples, o)
    }

    /// Collation never retokenizes, truncates, or appends IDs to a supplied sequence.
    pub fn collate(&self, examples: Vec<Example>, o: &BatchOptions) -> Result<Batch, Error> {
        if o.truncation.is_some() || o.add_special_tokens {
            return Err(invalid(
                "Truncate and frame raw text before collating examples",
            ));
        }
        let pad = self.special_id("pad").unwrap();
        for e in &examples {
            if e.ids.len() != e.loss_mask.len() {
                return Err(invalid("Misaligned loss mask"));
            }
            if e.ids.contains(&pad) {
                return Err(invalid("Collation expects unpadded sequences"));
            }
            if e.ids
                .iter()
                .any(|&i| i < DIRECT || i >= self.model_vocab_size())
            {
                self.decode_with_special_tokens(&e.ids, true)?;
            }
        }
        self.layout(examples, o)
    }

    fn layout(&self, examples: Vec<Example>, o: &BatchOptions) -> Result<Batch, Error> {
        let limit = o.limit()?;
        let mut rows = Vec::new();
        let (mut start, mut len) = (0, 0);
        for (i, example) in examples.iter().enumerate() {
            let n = example.ids.len();
            if n > limit {
                return Err(invalid(format!(
                    "Example {i} needs {n} positions, max_length={limit}"
                )));
            }
            if i > start && (!o.pack || len + n > limit) {
                rows.push((start..i, len));
                start = i;
                len = 0;
            }
            len += n;
        }
        if !examples.is_empty() {
            rows.push((start..examples.len(), len));
        }
        let width = match o.padding {
            Padding::None => 0,
            Padding::MaxLength => limit,
            Padding::Longest => rows.iter().map(|(_, n)| *n).max().unwrap_or(0),
        };
        let cells = rows.iter().map(|(_, n)| width.max(*n) as u64).sum::<u64>();
        if cells > i32::MAX as u64 || examples.len() > i32::MAX as usize {
            return Err(invalid("Batch exceeds int32 capacity"));
        }
        let pad = self.special_id("pad").unwrap() as i32;
        let mut batch = Batch {
            row_offsets: vec![0],
            cu_seqlens: vec![0],
            input_ids: Vec::with_capacity(cells as usize),
            labels: Vec::with_capacity(cells as usize),
            attention_mask: Vec::with_capacity(cells as usize),
            loss_mask: Vec::with_capacity(cells as usize),
            sequence_ids: Vec::with_capacity(cells as usize),
            position_ids: Vec::with_capacity(cells as usize),
        };
        for (range, n) in rows {
            let extra = width.saturating_sub(n);
            if o.padding_side == Side::Left {
                batch.pad(pad, extra);
            }
            for i in range {
                batch.append(&examples[i], i);
            }
            if o.padding_side == Side::Right {
                batch.pad(pad, extra);
            }
            batch.row_offsets.push(batch.input_ids.len() as i32);
        }
        Ok(batch)
    }
}
