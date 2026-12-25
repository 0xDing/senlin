use crate::{
    invalid, Batch, BatchOptions, ChatTemplate, Content, Coverage, DecodeError, Decoder, Error,
    Example, Message, Padding, Side, Tokenizer, Trainer,
};
use numpy::PyArray1;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyInt},
};
use std::path::PathBuf;

#[pyclass(name = "Tokenizer", module = "senlin_tokenizer_rs._native", frozen)]
struct PyTokenizer(Tokenizer);

impl From<DecodeError> for PyErr {
    fn from(err: DecodeError) -> Self {
        PyValueError::new_err(err.to_string())
    }
}

impl From<Error> for PyErr {
    fn from(err: Error) -> Self {
        match err {
            Error::Io(e) => e.into(),
            other => PyValueError::new_err(other.to_string()),
        }
    }
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Options {
    padding: String,
    padding_side: String,
    max_length: Option<usize>,
    truncation: Option<String>,
    add_special_tokens: bool,
    pack: bool,
}

fn side(name: &str) -> Result<Side, Error> {
    match name {
        "left" => Ok(Side::Left),
        "right" => Ok(Side::Right),
        _ => Err(invalid("Side must be left or right")),
    }
}

impl Options {
    fn parse(self) -> Result<BatchOptions, Error> {
        Ok(BatchOptions {
            padding: match self.padding.as_str() {
                "none" => Padding::None,
                "longest" => Padding::Longest,
                "max_length" => Padding::MaxLength,
                _ => return Err(invalid("Unknown padding strategy")),
            },
            padding_side: side(&self.padding_side)?,
            max_length: self.max_length,
            truncation: self.truncation.as_deref().map(side).transpose()?,
            add_special_tokens: self.add_special_tokens,
            pack: self.pack,
        })
    }
}

fn output(py: Python<'_>, batch: Batch, arrays: bool) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    macro_rules! field {
        ($name:ident) => {
            if arrays {
                out.set_item(stringify!($name), PyArray1::from_vec(py, batch.$name))?;
            } else {
                out.set_item(stringify!($name), batch.$name)?;
            }
        };
    }
    field!(input_ids);
    field!(labels);
    field!(attention_mask);
    field!(loss_mask);
    field!(position_ids);
    field!(sequence_ids);
    field!(row_offsets);
    field!(cu_seqlens);
    Ok(out)
}

#[derive(FromPyObject)]
enum Body {
    Text(String),
    Ids(Vec<u32>),
}

fn text_id(value: &Bound<'_, PyAny>) -> PyResult<u32> {
    let token = value
        .cast_exact::<PyInt>()
        .map_err(|_| DecodeError::InvalidId)?;
    token
        .extract::<u32>()
        .map_err(|_| DecodeError::InvalidId.into())
}

fn id_row(row: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    row.try_iter()?.map(|id| text_id(&id?)).collect()
}

fn loss_bit(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    // Python bool is a subclass of int. Accept both, without truthy coercions.
    match value
        .cast::<PyInt>()
        .ok()
        .and_then(|v| v.extract::<u8>().ok())
    {
        Some(bit @ 0..=1) => Ok(bit == 1),
        _ => Err(PyValueError::new_err(
            "Expected booleans or 0/1 in loss_mask",
        )),
    }
}

type InputRow<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>);

#[pymethods]
impl PyTokenizer {
    #[new]
    fn new(py: Python<'_>) -> Self {
        Self(py.detach(Tokenizer::new))
    }

    #[staticmethod]
    fn from_file(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        Ok(Self(py.detach(|| Tokenizer::from_file(path))?))
    }

    #[staticmethod]
    fn train(
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        vocab_size: u32,
        coverage: &str,
    ) -> PyResult<Self> {
        let policy = match coverage {
            "release" => Coverage::Release,
            "observed" => Coverage::Observed,
            _ => {
                return Err(PyValueError::new_err(
                    "coverage must be release or observed",
                ))
            }
        };
        let mut trainer = Trainer::new();
        for text in texts.try_iter()? {
            trainer.feed(text?.extract::<&str>()?)?;
        }
        Ok(Self(py.detach(|| trainer.train(vocab_size, policy))?))
    }

    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        Ok(py.detach(|| self.0.save(path))?)
    }

    fn with_special_tokens(&self, py: Python<'_>, names: Vec<String>) -> PyResult<Self> {
        Ok(Self(py.detach(|| self.0.with_special_tokens(&names))?))
    }

    #[getter]
    fn vocab_size(&self) -> u32 {
        self.0.vocab_size()
    }
    #[getter]
    fn model_vocab_size(&self) -> u32 {
        self.0.model_vocab_size()
    }
    #[getter]
    fn fingerprint(&self) -> String {
        self.0.fingerprint()
    }
    #[getter]
    fn special_tokens(&self) -> std::collections::BTreeMap<&str, u32> {
        self.0.special_tokens().collect()
    }

    fn encode(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        py.detach(|| self.0.encode(text))
    }

    fn decode(&self, ids: &Bound<'_, PyAny>, skip_special_tokens: bool) -> PyResult<String> {
        let mut decoder = Decoder::default();
        for value in ids.try_iter()? {
            let id = text_id(&value?)?;
            decoder.consume(&self.0, id, skip_special_tokens)?;
        }
        Ok(decoder.finish()?)
    }

    fn encode_batch_ids(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<u32>> {
        py.detach(|| self.0.encode_batch(&texts))
    }

    fn decode_batch(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        skip_special_tokens: bool,
    ) -> PyResult<Vec<String>> {
        let rows = ids
            .try_iter()?
            .map(|row| id_row(&row?))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(py.detach(|| self.0.decode_batch(&rows, skip_special_tokens))?)
    }

    fn batch<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
        options: Options,
        arrays: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let o = options.parse()?;
        let batch = py.detach(|| self.0.batch(&texts, &o))?;
        output(py, batch, arrays)
    }

    fn collate<'py>(
        &self,
        py: Python<'py>,
        examples: Vec<InputRow<'py>>,
        options: Options,
        arrays: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let o = options.parse()?;
        let mut rows = Vec::with_capacity(examples.len());
        for (row, mask) in examples {
            let ids = id_row(&row)?;
            let loss_mask = match mask {
                Some(m) => m
                    .try_iter()?
                    .map(|bit| loss_bit(&bit?))
                    .collect::<PyResult<_>>()?,
                None => vec![true; ids.len()],
            };
            rows.push(Example { ids, loss_mask });
        }
        let batch = py.detach(|| self.0.collate(rows, &o))?;
        output(py, batch, arrays)
    }

    fn chat(
        &self,
        py: Python<'_>,
        messages: Vec<(String, Body)>,
        supervised_roles: Vec<String>,
        add_generation_prompt: bool,
        max_length: Option<usize>,
    ) -> PyResult<(Vec<u32>, Vec<bool>)> {
        let messages: Vec<_> = messages
            .into_iter()
            .map(|(role, body)| {
                let content = match body {
                    Body::Text(s) => Content::Text(s),
                    Body::Ids(ids) => Content::Ids(ids),
                };
                Message { role, content }
            })
            .collect();
        let template = ChatTemplate {
            supervised_roles,
            add_generation_prompt,
            max_length,
        };
        let example = py.detach(|| self.0.apply_chat_template(&messages, &template))?;
        Ok((example.ids, example.loss_mask))
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTokenizer>()
}
