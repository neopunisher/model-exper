//! A Llama-family decoder (llama, mistral, qwen2, qwen3) with no hidden state.
//!
//! Unlike candle-transformers' models, which keep their KV cache inside each
//! attention layer, [`Model::forward`] takes the cache as an argument and hands the
//! updated keys/values back, so the caller decides what the model remembers. Every
//! intermediate tensor passes through the hooks at its [`Site`].

use std::path::Path;

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Embedding, Linear, RmsNorm, VarBuilder};

use crate::config::Config;
use crate::hooks::{Hook, HookCtx, Phase, Site};
use crate::kv::{KvCache, Slot};
use crate::rope::Rope;

pub struct ForwardOut {
    /// Hidden states after the final norm (and the `Final` hooks), (1, t, hidden).
    pub hidden: Tensor,
    /// Per layer: keys/values for past + new slots, each (1, kv_heads, past + t, head_dim).
    pub kv: Vec<(Tensor, Tensor)>,
}

type HookFn<'a> = dyn FnMut(Site, Tensor) -> Result<Tensor> + 'a;

struct Attention {
    layer: usize,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
}

fn linear(i: usize, o: usize, bias: bool, vb: VarBuilder) -> Result<Linear> {
    Ok(if bias { candle_nn::linear(i, o, vb)? } else { candle_nn::linear_no_bias(i, o, vb)? })
}

impl Attention {
    fn load(cfg: &Config, layer: usize, vb: VarBuilder) -> Result<Self> {
        let (h, hd) = (cfg.hidden_size, cfg.head_dim());
        let (nh, nkv) = (cfg.num_attention_heads, cfg.kv_heads());
        let bias = cfg.qkv_bias();
        let (q_norm, k_norm) = if cfg.qk_norm() {
            (
                Some(candle_nn::rms_norm(hd, cfg.rms_norm_eps, vb.pp("q_norm"))?),
                Some(candle_nn::rms_norm(hd, cfg.rms_norm_eps, vb.pp("k_norm"))?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            layer,
            q: linear(h, nh * hd, bias, vb.pp("q_proj"))?,
            k: linear(h, nkv * hd, bias, vb.pp("k_proj"))?,
            v: linear(h, nkv * hd, bias, vb.pp("v_proj"))?,
            o: linear(nh * hd, h, cfg.o_bias(), vb.pp("o_proj"))?,
            q_norm,
            k_norm,
            n_heads: nh,
            n_kv: nkv,
            head_dim: hd,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        past: Option<&(Tensor, Tensor)>,
        mask: Option<&Tensor>,
        hook: &mut HookFn<'_>,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        let (b, t, _) = x.dims3()?;
        let l = self.layer;
        let heads = |x: Tensor, n: usize| -> Result<Tensor> {
            Ok(x.reshape((b, t, n, self.head_dim))?.transpose(1, 2)?.contiguous()?)
        };
        let mut q = heads(self.q.forward(x)?, self.n_heads)?;
        let mut k = heads(self.k.forward(x)?, self.n_kv)?;
        let v = heads(self.v.forward(x)?, self.n_kv)?;
        if let Some(n) = &self.q_norm {
            q = n.forward(&q)?;
        }
        if let Some(n) = &self.k_norm {
            k = n.forward(&k)?;
        }
        let q = hook(Site::Q(l), candle_nn::rotary_emb::rope(&q, cos, sin)?)?;
        let k = hook(Site::K(l), candle_nn::rotary_emb::rope(&k, cos, sin)?)?;
        let v = hook(Site::V(l), v)?;
        let (k, v) = match past {
            Some((pk, pv)) => (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?),
            None => (k.contiguous()?, v.contiguous()?),
        };
        let len = k.dim(2)?;
        // Grouped-query attention without materialising repeated K/V: fold the
        // query heads that share a KV head into the row dimension.
        let rep = self.n_heads / self.n_kv;
        let q = q.reshape((b, self.n_kv, rep * t, self.head_dim))?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let att = (q.matmul(&k.t()?)? * scale)?.to_dtype(DType::F32)?;
        let att = match mask {
            Some(m) => att
                .reshape((b, self.n_kv, rep, t, len))?
                .broadcast_add(m)?
                .reshape((b, self.n_kv, rep * t, len))?,
            None => att,
        };
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let att = hook(Site::Pattern(l), att.reshape((b, self.n_heads, t, len))?)?;
        let att = att.reshape((b, self.n_kv, rep * t, len))?.to_dtype(v.dtype())?;
        let z = att
            .matmul(&v)?
            .reshape((b, self.n_heads, t, self.head_dim))?
            .transpose(1, 2)?
            .reshape((b, t, self.n_heads * self.head_dim))?;
        let z = hook(Site::Heads(l), z)?;
        let out = hook(Site::AttnOut(l), self.o.forward(&z)?)?;
        Ok((out, (k, v)))
    }
}

struct Mlp {
    layer: usize,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn load(cfg: &Config, layer: usize, vb: VarBuilder) -> Result<Self> {
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
        Ok(Self {
            layer,
            gate: candle_nn::linear_no_bias(h, i, vb.pp("gate_proj"))?,
            up: candle_nn::linear_no_bias(h, i, vb.pp("up_proj"))?,
            down: candle_nn::linear_no_bias(i, h, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor, hook: &mut HookFn<'_>) -> Result<Tensor> {
        let g = candle_nn::ops::silu(&self.gate.forward(x)?)?;
        let n = hook(Site::Neurons(self.layer), (g * self.up.forward(x)?)?)?;
        hook(Site::MlpOut(self.layer), self.down.forward(&n)?)
    }
}

struct Block {
    layer: usize,
    attn: Attention,
    mlp: Mlp,
    ln1: RmsNorm,
    ln2: RmsNorm,
}

impl Block {
    fn load(cfg: &Config, layer: usize, vb: VarBuilder) -> Result<Self> {
        let (h, eps) = (cfg.hidden_size, cfg.rms_norm_eps);
        Ok(Self {
            layer,
            attn: Attention::load(cfg, layer, vb.pp("self_attn"))?,
            mlp: Mlp::load(cfg, layer, vb.pp("mlp"))?,
            ln1: candle_nn::rms_norm(h, eps, vb.pp("input_layernorm"))?,
            ln2: candle_nn::rms_norm(h, eps, vb.pp("post_attention_layernorm"))?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        past: Option<&(Tensor, Tensor)>,
        mask: Option<&Tensor>,
        hook: &mut HookFn<'_>,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        let (a, kv) = self.attn.forward(&self.ln1.forward(x)?, cos, sin, past, mask, hook)?;
        let x = hook(Site::ResidMid(self.layer), (x + a)?)?;
        let m = self.mlp.forward(&self.ln2.forward(&x)?, hook)?;
        Ok((hook(Site::Resid(self.layer), (x + m)?)?, kv))
    }
}

pub struct Model {
    pub cfg: Config,
    embed: Embedding,
    blocks: Vec<Block>,
    norm: RmsNorm,
    lm_head: Linear,
    pub rope: Rope,
    device: Device,
    dtype: DType,
}

impl Model {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        cfg.validate()?;
        let m = vb.pp("model");
        let embed = candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, m.pp("embed_tokens"))?;
        let blocks = (0..cfg.num_hidden_layers)
            .map(|i| Block::load(cfg, i, m.pp(format!("layers.{i}"))))
            .collect::<Result<Vec<_>>>()?;
        let norm = candle_nn::rms_norm(cfg.hidden_size, cfg.rms_norm_eps, m.pp("norm"))?;
        let lm_head = if cfg.tie_word_embeddings || !vb.contains_tensor("lm_head.weight") {
            Linear::new(embed.embeddings().clone(), None)
        } else {
            candle_nn::linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?
        };
        Ok(Self {
            cfg: cfg.clone(),
            embed,
            blocks,
            norm,
            lm_head,
            rope: Rope::new(cfg, vb.device()),
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    /// Load from a directory holding config.json and *.safetensors.
    pub fn load(dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let cfg = Config::from_file(dir.join("config.json"))?;
        let files = crate::load::safetensor_files(dir)?;
        // SAFETY: the weight files are memory-mapped and must not change while loaded.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files, dtype, device)? };
        Self::new(&cfg, vb).with_context(|| format!("building model from {}", dir.display()))
    }

    /// Build from bytes already in memory (config.json's text and one safetensors
    /// file), for builds without a filesystem such as WebAssembly.
    pub fn from_bytes(config_json: &str, weights: Vec<u8>, device: &Device, dtype: DType) -> Result<Self> {
        let cfg: Config = serde_json::from_str(config_json).context("parsing config.json")?;
        let vb = VarBuilder::from_buffered_safetensors(weights, dtype, device)?;
        Self::new(&cfg, vb).context("building model from bytes")
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn n_layers(&self) -> usize {
        self.blocks.len()
    }

    pub fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    /// The input embedding matrix, (vocab, hidden).
    pub fn embedding_matrix(&self) -> &Tensor {
        self.embed.embeddings()
    }

    /// The unembedding (lm_head) matrix, (vocab, hidden).
    pub fn unembedding_matrix(&self) -> &Tensor {
        self.lm_head.weight()
    }

    /// Column `neuron` of block `layer`'s down_proj: what that MLP neuron writes into
    /// the residual stream when it fires at 1, (hidden,).
    pub fn neuron_write_vector(&self, layer: usize, neuron: usize) -> Result<Tensor> {
        let w = self.blocks.get(layer).context("no such layer")?.mlp.down.weight();
        Ok(w.narrow(1, neuron, 1)?.squeeze(1)?)
    }

    /// Input embeddings for tokens, (n, hidden).
    pub fn embed(&self, ids: &[u32]) -> Result<Tensor> {
        let ids = Tensor::from_slice(ids, ids.len(), &self.device)?;
        Ok(self.embed.forward(&ids)?)
    }

    /// Input embeddings for rows: the token's embedding, or the slot's own `embed`.
    pub fn embed_rows(&self, rows: &[Slot]) -> Result<Tensor> {
        let ids: Vec<u32> = rows.iter().map(|s| s.token).collect();
        let emb = self.embed(&ids)?;
        if rows.iter().all(|s| s.embed.is_none()) {
            return Ok(emb);
        }
        let parts = rows
            .iter()
            .enumerate()
            .map(|(i, s)| match &s.embed {
                Some(e) => Ok(e.to_dtype(self.dtype)?.reshape((1, self.cfg.hidden_size))?),
                None => Ok(emb.narrow(0, i, 1)?),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(&parts, 0)?)
    }

    /// Run new rows through the model on top of `cache` (which is not modified).
    ///
    /// `embeds` is (t, hidden) or (1, t, hidden); `rows` gives each row's position,
    /// origin and visibility (whether later rows in this call may attend to it;
    /// cached slots use their own flag).
    pub fn forward(
        &self,
        embeds: &Tensor,
        rows: &[Slot],
        cache: &KvCache,
        phase: Phase,
        hooks: &mut [&mut dyn Hook],
    ) -> Result<ForwardOut> {
        let t = rows.len();
        ensure!(t > 0, "nothing to run");
        ensure!(cache.n_layers() == self.blocks.len(), "cache has the wrong number of layers");
        let h = if embeds.rank() == 2 { embeds.unsqueeze(0)? } else { embeds.clone() };
        ensure!(h.dim(1)? == t, "embeds have {} rows, expected {t}", h.dim(1)?);
        let first_slot = cache.len();
        let mut hook = |site: Site, mut x: Tensor| -> Result<Tensor> {
            if hooks.is_empty() {
                return Ok(x);
            }
            let ctx = HookCtx { site, phase, first_slot, rows };
            for hk in hooks.iter_mut() {
                x = hk.activation(&ctx, x)?;
            }
            Ok(x)
        };
        let mut h = hook(Site::Embed, h)?;
        let pos: Vec<f64> = rows.iter().map(|s| s.pos as f64).collect();
        let (cos, sin) = self.rope.cos_sin(&pos, self.dtype)?;
        let visible: Vec<bool> = rows.iter().map(|s| s.visible).collect();
        let mask = attention_mask(cache.slots(), &visible, &self.device)?;
        let mut kv = Vec::with_capacity(self.blocks.len());
        for (i, block) in self.blocks.iter().enumerate() {
            let (out, layer_kv) = block.forward(&h, &cos, &sin, cache.layer(i), mask.as_ref(), &mut hook)?;
            h = out;
            kv.push(layer_kv);
        }
        let hidden = hook(Site::Final, self.norm.forward(&h)?)?;
        Ok(ForwardOut { hidden, kv })
    }

    /// Next-token logits from a final-normed hidden state, (hidden,).
    pub fn logits(&self, hidden: &Tensor) -> Result<Vec<f32>> {
        let l = self.lm_head.forward(&hidden.unsqueeze(0)?)?.squeeze(0)?;
        Ok(l.to_dtype(DType::F32)?.to_vec1()?)
    }

    /// Logit lens: read a raw residual-stream vector, (hidden,), as if it were the last layer.
    pub fn lens(&self, resid: &Tensor) -> Result<Vec<f32>> {
        let h = self.norm.forward(&resid.to_dtype(self.dtype)?.unsqueeze(0)?)?.squeeze(0)?;
        self.logits(&h)
    }
}

/// Additive mask, (t, past + t): -inf where a row may not look.
fn attention_mask(past: &[Slot], visible: &[bool], device: &Device) -> Result<Option<Tensor>> {
    let (p, t) = (past.len(), visible.len());
    if t == 1 && past.iter().all(|s| s.visible) {
        return Ok(None);
    }
    let l = p + t;
    let mut m = vec![0f32; t * l];
    for i in 0..t {
        let row = &mut m[i * l..(i + 1) * l];
        for (j, s) in past.iter().enumerate() {
            if !s.visible {
                row[j] = f32::NEG_INFINITY;
            }
        }
        for j in 0..t {
            if j > i || (j < i && !visible[j]) {
                row[p + j] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Some(Tensor::from_vec(m, (t, l), device)?))
}
