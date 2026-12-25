use crate::{invalid, Error, Example, Tokenizer};

#[derive(Clone, Debug)]
pub enum Content {
    Text(String),
    /// Original text IDs sampled by the model, excluding the template EOS.
    Ids(Vec<u32>),
}

#[derive(Clone, Debug)]
pub struct Message {
    pub role: String,
    pub content: Content,
}
impl Message {
    pub fn text(role: &str, text: &str) -> Self {
        Self {
            role: role.into(),
            content: Content::Text(text.into()),
        }
    }
    pub fn ids(role: &str, ids: Vec<u32>) -> Self {
        Self {
            role: role.into(),
            content: Content::Ids(ids),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ChatTemplate {
    pub supervised_roles: Vec<String>,
    pub add_generation_prompt: bool,
    pub max_length: Option<usize>,
}

impl Default for ChatTemplate {
    fn default() -> Self {
        Self {
            supervised_roles: vec!["assistant".into()],
            add_generation_prompt: false,
            max_length: None,
        }
    }
}

impl Tokenizer {
    fn role_id(&self, role: &str) -> Result<u32, Error> {
        self.special_id(role)
            .filter(|_| !matches!(role, "bos" | "eos" | "pad"))
            .ok_or_else(|| invalid(format!("Unknown chat role {role:?}")))
    }

    /// Layout: BOS, then role + text + EOS per message, then optional assistant marker.
    pub fn apply_chat_template(
        &self,
        messages: &[Message],
        template: &ChatTemplate,
    ) -> Result<Example, Error> {
        for role in &template.supervised_roles {
            self.role_id(role)?;
        }
        let bos = self.special_id("bos").unwrap();
        let eos = self.special_id("eos").unwrap();
        let mut out = Example {
            ids: vec![bos],
            loss_mask: vec![false],
        };
        let mut turns = Vec::new();
        for (index, m) in messages.iter().enumerate() {
            if m.role == "system" {
                if index != 0 {
                    return Err(invalid("System message must be first"));
                }
            } else if m.role == "user" || turns.is_empty() {
                turns.push(out.ids.len());
            }
            out.ids.push(self.role_id(&m.role)?);
            out.loss_mask.push(false);
            match &m.content {
                Content::Text(text) => out.ids.extend(self.encode(text)),
                Content::Ids(ids) => {
                    self.decode(ids)?;
                    out.ids.extend_from_slice(ids);
                }
            }
            out.ids.push(eos);
            out.loss_mask
                .resize(out.ids.len(), template.supervised_roles.contains(&m.role));
        }
        if template.add_generation_prompt {
            out.ids.push(self.role_id("assistant")?);
            out.loss_mask.push(false);
        }
        if let Some(limit) = template.max_length {
            if out.ids.len() > limit {
                let start = turns.first().copied().unwrap_or(0);
                let end = turns
                    .into_iter()
                    .find(|&i| start + out.ids.len() - i <= limit)
                    .ok_or_else(|| {
                        invalid("System prefix and newest complete turn exceed max_length")
                    })?;
                out.ids.drain(start..end);
                out.loss_mask.drain(start..end);
            }
        }
        Ok(out)
    }
}
