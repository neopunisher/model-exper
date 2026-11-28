//! Rotary position embeddings for arbitrary (even negative) positions.
//!
//! RoPE rotates each (i, i + d/2) pair of a query/key by `pos * inv_freq[i]`.
//! Rotations compose, so a key cached at position `p` can be moved to `p + delta`
//! by rotating it again by `delta`. That is what lets [`crate::kv::KvCache`]
//! delete or insert slots without recomputing everything after them.

use std::f64::consts::PI;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};

use crate::config::Config;

#[derive(Debug, Clone)]
pub struct Rope {
    inv_freq: Vec<f64>,
    device: Device,
}

impl Rope {
    pub fn new(cfg: &Config, device: &Device) -> Self {
        let dim = cfg.head_dim();
        let theta = cfg.rope_theta();
        let mut inv: Vec<f64> = (0..dim / 2)
            .map(|i| 1.0 / theta.powf(2.0 * i as f64 / dim as f64))
            .collect();
        if let Some(s) = cfg.rope_scaling() {
            match s.kind() {
                "llama3" => {
                    let factor = s.factor.unwrap_or(8.0);
                    let lo = s.low_freq_factor.unwrap_or(1.0);
                    let hi = s.high_freq_factor.unwrap_or(4.0);
                    let old = s.original_max_position_embeddings.unwrap_or(8192) as f64;
                    let (lo_wl, hi_wl) = (old / lo, old / hi);
                    for f in inv.iter_mut() {
                        let wl = 2.0 * PI / *f;
                        if wl > lo_wl {
                            *f /= factor;
                        } else if wl >= hi_wl {
                            let smooth = (old / wl - lo) / (hi - lo);
                            *f = (1.0 - smooth) * *f / factor + smooth * *f;
                        }
                    }
                }
                "linear" => {
                    let factor = s.factor.unwrap_or(1.0);
                    inv.iter_mut().for_each(|f| *f /= factor);
                }
                other => eprintln!("warning: rope scaling {other:?} not implemented, using plain RoPE"),
            }
        }
        Self { inv_freq: inv, device: device.clone() }
    }

    pub fn half_dim(&self) -> usize {
        self.inv_freq.len()
    }

    /// cos/sin tables, shape (positions.len(), head_dim / 2), for candle's `rope` kernel.
    pub fn cos_sin(&self, positions: &[f64], dtype: DType) -> Result<(Tensor, Tensor)> {
        let n = positions.len();
        let half = self.inv_freq.len();
        let mut cos = Vec::with_capacity(n * half);
        let mut sin = Vec::with_capacity(n * half);
        for &p in positions {
            for &f in &self.inv_freq {
                let a = p * f;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        let cos = Tensor::from_vec(cos, (n, half), &self.device)?.to_dtype(dtype)?;
        let sin = Tensor::from_vec(sin, (n, half), &self.device)?.to_dtype(dtype)?;
        Ok((cos, sin))
    }

    /// Rotate `x` (batch, heads, t, head_dim) by the angles of `positions` (len t).
    pub fn rotate(&self, x: &Tensor, positions: &[f64]) -> Result<Tensor> {
        let (cos, sin) = self.cos_sin(positions, x.dtype())?;
        Ok(candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)?)
    }
}
