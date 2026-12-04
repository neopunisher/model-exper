//! Shared by the integration tests: a byte-level tokenizer, a tiny random qwen3, and facts.
#![allow(dead_code)]

use model_exper::align;

pub fn byte_tok() -> model_exper::Tok {
    use std::str::FromStr;
    use tokenizers::Tokenizer;
    // Byte-level BPE with no merges: one token per byte, ids = byte values, spelled
    // with GPT-2's byte-to-unicode table.
    let printable = |b: u32| (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    let mut vocab = serde_json::Map::new();
    let mut shifted = 0;
    for b in 0..256u32 {
        let ch = if printable(b) {
            char::from_u32(b).unwrap()
        } else {
            shifted += 1;
            char::from_u32(255 + shifted).unwrap()
        };
        vocab.insert(ch.to_string(), serde_json::json!(b));
    }
    let j = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                  "vocab": vocab, "merges": []},
    });
    model_exper::Tok::new(Tokenizer::from_str(&j.to_string()).unwrap())
}

pub fn tiny() -> model_exper::Model {
    use candle_core::{DType, Device};
    use candle_nn::{VarBuilder, VarMap};
    let cfg: model_exper::Config = serde_json::from_str(
        r#"{"model_type":"qwen3","hidden_size":64,"intermediate_size":96,"num_hidden_layers":3,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":256,
            "rms_norm_eps":1e-6,"rope_theta":10000.0}"#,
    )
    .unwrap();
    let vm = VarMap::new();
    model_exper::Model::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap()
}

pub fn fact(subject: &str, answer: &str) -> align::Fact {
    align::Fact {
        relation: "capital".into(),
        subject: subject.into(),
        answers: vec![answer.into()],
        prompt: format!("The capital of {subject} is"),
        prefix: format!("The capital of {subject}"),
    }
}

