//! Counting every way to write a text as tokens.

use std::collections::HashMap;
use std::str::FromStr;

use model_exper::encodings::{self, Vocab};
use rand::{SeedableRng, rngs::StdRng};
use tokenizers::Tokenizer;

/// A byte-level vocabulary (every byte, GPT-2 style) plus `extra` tokens, and a special one.
fn tok(extra: &[&str]) -> model_exper::Tok {
    let printable = |b: u32| (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    let mut vocab = serde_json::Map::new();
    let mut shifted = 0;
    for b in 0..256u32 {
        let ch = if printable(b) { char::from_u32(b).unwrap() } else { shifted += 1; char::from_u32(255 + shifted).unwrap() };
        vocab.insert(ch.to_string(), serde_json::json!(b));
    }
    for (i, e) in extra.iter().enumerate() {
        vocab.insert(e.to_string(), serde_json::json!(256 + i));
    }
    vocab.insert("<|end|>".into(), serde_json::json!(256 + extra.len()));
    let j = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [{"id": 256 + extra.len(), "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                  "vocab": vocab, "merges": []},
    });
    model_exper::Tok::new(Tokenizer::from_str(&j.to_string()).unwrap())
}

#[test]
fn counts_every_spelling() {
    let t = tok(&["ab", "bc", "abc", "Ġa"]);
    let v = Vocab::new(&t);
    assert!(v.byte_level);
    assert_eq!(v.len(), 256 + 4, "the special token spells nothing");
    // a|b|c, ab|c, a|bc, abc.
    let w = encodings::count(&v, "abc").unwrap();
    assert_eq!((w.exact, w.fewest, w.most), (Some(4), 1, 3));
    assert_eq!(&w.by_len[1..4], &[1.0, 2.0, 1.0]);
    // " " then any of abc's 4, or " a" then "bc" or "b|c".
    let w = encodings::count(&v, " abc").unwrap();
    assert_eq!(w.exact, Some(6));
    // Without extra tokens, one way: a byte each.
    let w = encodings::count(&Vocab::new(&tok(&[])), "hello").unwrap();
    assert_eq!((w.exact, w.fewest, w.most), (Some(1), 5, 5));
    // Multi-byte characters: each byte is a token.
    let w = encodings::count(&Vocab::new(&tok(&[])), "é").unwrap();
    assert_eq!((w.exact, w.most), (Some(1), 2));
    // A run of n letters with every pair a token: Fibonacci.
    let t = tok(&["aa"]);
    assert_eq!(encodings::count(&Vocab::new(&t), &"a".repeat(10)).unwrap().exact, Some(89));
    // Past u128, the f64 count goes on.
    let big = encodings::count(&Vocab::new(&t), &"a".repeat(400)).unwrap();
    assert!(big.exact.is_none() && big.count > 1e80);
}

#[test]
fn samples_uniformly_and_spell_the_text() {
    let t = tok(&["ab", "bc", "abc"]);
    let v = Vocab::new(&t);
    let mut rng = StdRng::seed_from_u64(1);
    let mut seen: HashMap<Vec<u32>, usize> = HashMap::new();
    for _ in 0..4000 {
        let ids = encodings::sample(&v, "abc", &mut rng).unwrap();
        assert_eq!(t.decode(&ids).unwrap(), "abc");
        *seen.entry(ids).or_default() += 1;
    }
    assert_eq!(seen.len(), 4);
    for (ids, n) in &seen {
        assert!((800..1200).contains(n), "{ids:?} drawn {n} of 4000");
    }
}
