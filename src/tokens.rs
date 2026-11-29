//! Text <-> token ids, token pieces for display, finding text in the context, and
//! chat formatting.

use std::ops::Range;
use std::path::Path;

use anyhow::{Result, anyhow};
use tokenizers::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Template {
    /// `<|im_start|>role ... <|im_end|>` (Qwen, SmolLM2). `think`: the vocabulary has
    /// `<think>` (Qwen3), so an empty think block is added to switch thinking off.
    ChatMl { think: bool },
    /// `<|start_header_id|>role<|end_header_id|>` (Llama 3).
    Llama3,
    /// `<｜User｜>...<｜Assistant｜>` (DeepSeek-R1 distills). Replies open with `<think>`.
    DeepSeek,
    /// No chat tokens: `role: message` lines.
    Plain,
}

pub struct Tok {
    inner: Tokenizer,
    pub template: Template,
    /// Ids that end generation (chat end-of-turn and end-of-text tokens in the vocabulary).
    pub eos: Vec<u32>,
    /// Whether `<think>` blocks are left for the model to fill (Qwen3).
    pub thinking: bool,
    /// Whether encoding with special tokens already adds a BOS token.
    adds_bos: bool,
}

/// DeepSeek's start of text.
pub const DS_BOS: &str = "<｜begin▁of▁sentence｜>";

/// DeepSeek's end of an assistant turn (also its end of text).
pub const DS_END: &str = "<｜end▁of▁sentence｜>";

const END_TOKENS: &[&str] = &[
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|eom_id|>",
    "</s>",
    "<|end|>",
    "<｜end▁of▁sentence｜>",
];

impl Tok {
    /// From tokenizer.json's bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let inner = Tokenizer::from_bytes(bytes).map_err(|e| anyhow!("loading tokenizer.json: {e}"))?;
        Ok(Self::new(inner))
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let inner = Tokenizer::from_file(path).map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        Ok(Self::new(inner))
    }

    pub fn new(inner: Tokenizer) -> Self {
        let has = |t: &str| inner.token_to_id(t).is_some();
        let template = if has("<｜Assistant｜>") {
            Template::DeepSeek
        } else if has("<|im_start|>") {
            Template::ChatMl { think: has("<think>") }
        } else if has("<|start_header_id|>") {
            Template::Llama3
        } else {
            Template::Plain
        };
        let eos = END_TOKENS.iter().filter_map(|t| inner.token_to_id(t)).collect();
        // DeepSeek-R1 distills were only trained to think: leave it on for them.
        let thinking = template == Template::DeepSeek;
        let adds_bos = inner.encode("", true).is_ok_and(|e| !e.get_ids().is_empty());
        Self { inner, template, eos, thinking, adds_bos }
    }

    /// Whether replies can carry `<think>` blocks (Qwen3, DeepSeek-R1 distills).
    pub fn can_think(&self) -> bool {
        matches!(self.template, Template::ChatMl { think: true } | Template::DeepSeek)
    }

    pub fn inner(&self) -> &Tokenizer {
        &self.inner
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// `add_special`: add BOS etc. as the tokenizer is configured to (only at the
    /// start of a context). Special tokens written in `text` are always recognised.
    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        let enc = self.inner.encode(text, add_special).map_err(|e| anyhow!("encode: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Decode, keeping special tokens visible.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner.decode(ids, false).map_err(|e| anyhow!("decode: {e}"))
    }

    /// Decode without special tokens.
    pub fn decode_clean(&self, ids: &[u32]) -> Result<String> {
        self.inner.decode(ids, true).map_err(|e| anyhow!("decode: {e}"))
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// The vocabulary entry, e.g. `Ġhello`.
    pub fn raw(&self, id: u32) -> String {
        self.inner.id_to_token(id).unwrap_or_else(|| format!("<{id}>"))
    }

    /// The text token `i` adds when decoded after the tokens before it. Decoding a
    /// short window handles byte-level pieces and SentencePiece's leading spaces.
    pub fn piece_at(&self, ids: &[u32], i: usize) -> Result<String> {
        let s = i.saturating_sub(6);
        let before = self.decode(&ids[s..i])?;
        let with = self.decode(&ids[s..=i])?;
        if let Some(rest) = with.strip_prefix(before.as_str()) {
            return Ok(rest.to_string());
        }
        // A multi-byte character completed by this token: drop the common prefix.
        let common = before
            .char_indices()
            .zip(with.chars())
            .take_while(|((_, a), b)| a == b)
            .last()
            .map(|((i, c), _)| i + c.len_utf8())
            .unwrap_or(0);
        Ok(with[common..].to_string())
    }

    pub fn pieces(&self, ids: &[u32]) -> Result<Vec<String>> {
        (0..ids.len()).map(|i| self.piece_at(ids, i)).collect()
    }

    /// Token ranges covering each occurrence of `needle` in the decoded context.
    pub fn find_all(&self, ids: &[u32], needle: &str) -> Result<Vec<Range<usize>>> {
        if needle.is_empty() {
            return Ok(vec![]);
        }
        let pieces = self.pieces(ids)?;
        let mut starts = Vec::with_capacity(pieces.len());
        let mut text = String::new();
        for p in &pieces {
            starts.push(text.len());
            text.push_str(p);
        }
        Ok(text
            .match_indices(needle)
            .map(|(b, m)| {
                let e = b + m.len();
                let first = starts.partition_point(|&s| s <= b).saturating_sub(1);
                let end = starts.partition_point(|&s| s < e);
                first..end
            })
            .collect())
    }

    /// Text that closes whatever turn is open at the end of `context`, adds a
    /// `role` turn with `msg`, and (if `reply`) opens the assistant's turn.
    pub fn turn(&self, role: &str, msg: &str, context: &[u32], reply: bool) -> Result<String> {
        let tail = self.decode(&context[context.len().saturating_sub(4)..])?;
        let mut s = String::new();
        match self.template {
            Template::ChatMl { think } => {
                if !context.is_empty() {
                    if tail.ends_with("<|im_end|>") {
                        s.push('\n');
                    } else if !tail.ends_with("<|im_end|>\n") {
                        s.push_str("<|im_end|>\n");
                    }
                }
                s += &format!("<|im_start|>{role}\n{msg}<|im_end|>\n");
                if reply {
                    s += "<|im_start|>assistant\n";
                    if think && !self.thinking {
                        s += "<think>\n\n</think>\n\n";
                    }
                }
            }
            Template::Llama3 => {
                if !context.is_empty() && !tail.ends_with("<|eot_id|>") {
                    s += "<|eot_id|>";
                }
                s += &format!("<|start_header_id|>{role}<|end_header_id|>\n\n{msg}<|eot_id|>");
                if reply {
                    s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
                }
            }
            Template::DeepSeek => {
                // The template writes BOS itself; add it unless encoding will.
                if context.is_empty() && !self.adds_bos {
                    s += DS_BOS;
                }
                // An assistant reply is closed with <｜end▁of▁sentence｜>; nothing else is.
                let text = self.decode(context)?;
                let last_user = text.rfind("<｜User｜>");
                let last_reply = text.rfind("<｜Assistant｜>");
                if last_reply > last_user && !tail.ends_with(DS_END) {
                    s += DS_END;
                }
                s += &match role {
                    "system" => msg.to_string(),
                    "assistant" => format!("<｜Assistant｜>{msg}{DS_END}"),
                    _ => format!("<｜User｜>{msg}"),
                };
                if reply {
                    s += "<｜Assistant｜>";
                    s += if self.thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" };
                }
            }
            Template::Plain => {
                if !context.is_empty() && !tail.ends_with('\n') {
                    s.push('\n');
                }
                s += &format!("{role}: {msg}\n");
                if reply {
                    s += "assistant:";
                }
            }
        }
        Ok(s)
    }

    /// A one-turn chat (prompt, optionally followed by the start of a reply), like
    /// `apply_chat_template(..., add_generation_prompt=True) + reply`.
    pub fn chat(&self, prompt: &str, reply: Option<&str>) -> Result<String> {
        Ok(self.turn("user", prompt, &[], true)? + reply.unwrap_or(""))
    }
}
