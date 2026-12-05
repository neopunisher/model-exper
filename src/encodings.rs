//! Every way to write a text as tokens of a model's vocabulary.
//!
//! A tokenizer turns a text into one sequence of tokens, but the model takes any
//! sequence of ids, and many of them spell the same bytes: " Chile" is one token, or
//! " Ch" + "ile", or six single characters. [`count`] counts them all by dynamic
//! programming over the text's bytes (the number of ways to write bytes i.. is the sum,
//! over tokens that match at i, of the ways to write what follows), split by how many
//! tokens they use. [`sample`] draws one uniformly from all of them.
//!
//! Special and added tokens (`<|im_end|>` and the like) are left out: they spell no text.

use std::collections::HashMap;

use anyhow::{Result, ensure};
use rand::Rng;

use crate::tokens::Tok;

/// The longest text counted, in bytes (the table by token count is bytes² entries).
pub const MAX_BYTES: usize = 2000;

/// GPT-2's byte-level alphabet: the character each byte is written as in the vocabulary.
fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let printable = |b: u32| (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    let mut shifted = 0;
    for b in 0..256u32 {
        out[b as usize] = if printable(b) {
            char::from_u32(b).unwrap()
        } else {
            shifted += 1;
            char::from_u32(255 + shifted).unwrap()
        };
    }
    out
}

/// A vocabulary by the bytes each token spells.
pub struct Vocab {
    by_bytes: HashMap<Vec<u8>, u32>,
    max_len: usize,
    /// Byte-level (GPT-2 style, "Ġ" for a space) rather than SentencePiece ("▁", "<0x20>").
    pub byte_level: bool,
}

impl Vocab {
    pub fn new(tok: &Tok) -> Vocab {
        let inner = tok.inner();
        let vocab = inner.get_vocab(false);
        let added = inner.get_added_tokens_decoder();
        let byte_level = vocab.contains_key("Ġ");
        let rev: HashMap<char, u8> = byte_chars().iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let mut by_bytes: HashMap<Vec<u8>, u32> = HashMap::new();
        for (s, &id) in &vocab {
            if added.contains_key(&id) {
                continue;
            }
            let bytes: Option<Vec<u8>> = if byte_level {
                s.chars().map(|c| rev.get(&c).copied()).collect()
            } else if let Some(h) = s.strip_prefix("<0x").and_then(|x| x.strip_suffix('>')) {
                u8::from_str_radix(h, 16).ok().map(|b| vec![b])
            } else {
                Some(s.replace('▁', " ").into_bytes())
            };
            if let Some(b) = bytes.filter(|b| !b.is_empty()) {
                // Two ids for one byte string (rare): keep the lower.
                let e = by_bytes.entry(b).or_insert(id);
                *e = (*e).min(id);
            }
        }
        let max_len = by_bytes.keys().map(Vec::len).max().unwrap_or(1);
        Vocab { by_bytes, max_len, byte_level }
    }

    pub fn len(&self) -> usize {
        self.by_bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_bytes.is_empty()
    }

    /// Tokens that match `b` at `i`: (id, length in bytes).
    fn at<'a>(&'a self, b: &'a [u8], i: usize) -> impl Iterator<Item = (u32, usize)> + 'a {
        (i + 1..=(i + self.max_len).min(b.len())).filter_map(move |j| self.by_bytes.get(&b[i..j]).map(|&id| (id, j - i)))
    }
}

#[derive(Clone, Debug)]
pub struct Ways {
    pub bytes: usize,
    /// How many token sequences spell the text (f64: it grows about exponentially).
    pub count: f64,
    /// The same, exactly, while it fits.
    pub exact: Option<u128>,
    /// `by_len[k]`: how many use exactly k tokens.
    pub by_len: Vec<f64>,
    pub fewest: usize,
    pub most: usize,
}

/// Count every way to write `text` with `v`'s tokens.
pub fn count(v: &Vocab, text: &str) -> Result<Ways> {
    let b = text.as_bytes();
    let n = b.len();
    ensure!(n > 0, "nothing to count");
    ensure!(n <= MAX_BYTES, "{n} bytes: at most {MAX_BYTES}");
    // ways[i][k]: the ways to write b[..i] in exactly k tokens.
    let mut ways = vec![vec![0f64; n + 1]; n + 1];
    let mut exact = vec![Some(0u128); n + 1];
    ways[0][0] = 1.0;
    exact[0] = Some(1);
    for i in 0..n {
        if exact[i] == Some(0) && ways[i].iter().all(|&x| x == 0.0) {
            continue;
        }
        for (_, l) in v.at(b, i) {
            let j = i + l;
            for k in 0..i + 1 {
                let w = ways[i][k];
                if w != 0.0 {
                    ways[j][k + 1] += w;
                }
            }
            exact[j] = match (exact[j], exact[i]) {
                (Some(a), Some(c)) => a.checked_add(c),
                _ => None,
            };
        }
    }
    let by_len = ways[n].clone();
    let count: f64 = by_len.iter().sum();
    ensure!(count > 0.0, "no way to write {text:?} with this vocabulary");
    let fewest = by_len.iter().position(|&x| x > 0.0).unwrap();
    let most = by_len.iter().rposition(|&x| x > 0.0).unwrap();
    Ok(Ways { bytes: n, count, exact: exact[n], by_len, fewest, most })
}

/// One way to write `text`, drawn uniformly from all of them.
pub fn sample(v: &Vocab, text: &str, rng: &mut impl Rng) -> Result<Vec<u32>> {
    let b = text.as_bytes();
    let n = b.len();
    ensure!(n > 0 && n <= MAX_BYTES, "0 to {MAX_BYTES} bytes");
    // after[i]: the ways to write b[i..].
    let mut after = vec![0f64; n + 1];
    after[n] = 1.0;
    for i in (0..n).rev() {
        after[i] = v.at(b, i).map(|(_, l)| after[i + l]).sum();
    }
    ensure!(after[0] > 0.0, "no way to write {text:?} with this vocabulary");
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let mut r = rng.random::<f64>() * after[i];
        let mut pick = None;
        for (id, l) in v.at(b, i) {
            if after[i + l] == 0.0 {
                continue;
            }
            pick = Some((id, l));
            r -= after[i + l];
            if r <= 0.0 {
                break;
            }
        }
        let (id, l) = pick.expect("a token that leads to the end");
        out.push(id);
        i += l;
    }
    Ok(out)
}

/// The bytes a token spells, as text for showing (lossy for partial characters).
pub fn shown(tok: &Tok, id: u32) -> String {
    tok.decode(&[id]).unwrap_or_default()
}
