//! An editable KV cache.
//!
//! Each cache slot is one context position: its keys/values in every layer plus a
//! [`Slot`] record (token, RoPE position, visibility). Keys are stored already
//! rotated, as the attention needs them; when a slot moves to another position its
//! keys are rotated again by the difference (see [`crate::rope`]).
//!
//! Every edit makes new tensors rather than writing in place, so cloning a cache is
//! cheap (tensors are reference counted) and a clone is an independent snapshot.

use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use candle_core::Tensor;

use crate::rope::Rope;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// Fed in as text.
    Prompt,
    /// Sampled by the model.
    Generated,
    /// Inserted or substituted by an edit.
    Inserted,
    /// A custom input embedding rather than a vocabulary token.
    Soft,
}

#[derive(Clone, Debug)]
pub struct Slot {
    /// The token (for a soft slot: the token shown for it).
    pub token: u32,
    /// RoPE position the cached keys are rotated to.
    pub pos: i64,
    /// Hidden slots stay in the cache but no later token attends to them.
    pub visible: bool,
    pub origin: Origin,
    /// Input embedding used instead of the token's own, (hidden,).
    pub embed: Option<Tensor>,
}

/// What happens to positions after a deletion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Reposition {
    /// Slots after the hole move back so positions stay contiguous.
    #[default]
    Compact,
    /// Slots keep their positions; the model sees a gap.
    KeepGaps,
}

#[derive(Clone, Debug)]
pub struct KvCache {
    /// Per layer: keys and values, each (1, kv_heads, len, head_dim).
    layers: Vec<Option<(Tensor, Tensor)>>,
    slots: Vec<Slot>,
}

fn cat_seq(parts: Vec<Tensor>) -> Result<Tensor> {
    let parts: Vec<Tensor> = parts.into_iter().filter(|t| t.dim(2).unwrap_or(0) > 0).collect();
    ensure!(!parts.is_empty(), "nothing to concatenate");
    Ok(Tensor::cat(&parts, 2)?)
}

impl KvCache {
    pub fn new(n_layers: usize) -> Self {
        Self { layers: vec![None; n_layers], slots: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn slots(&self) -> &[Slot] {
        &self.slots
    }

    pub fn tokens(&self) -> Vec<u32> {
        self.slots.iter().map(|s| s.token).collect()
    }

    /// Keys and values of layer `i`, each (1, kv_heads, len, head_dim).
    pub fn layer(&self, i: usize) -> Option<&(Tensor, Tensor)> {
        self.layers.get(i).and_then(|l| l.as_ref())
    }

    /// The position the next appended token gets.
    pub fn next_pos(&self) -> i64 {
        self.slots.last().map(|s| s.pos + 1).unwrap_or(0)
    }

    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(|(k, v)| (k.elem_count() + v.elem_count()) * k.dtype().size_in_bytes())
            .sum()
    }

    fn check(&self, r: &Range<usize>) -> Result<()> {
        if r.start > r.end || r.end > self.len() {
            bail!("range {}..{} is outside the context (0..{})", r.start, r.end, self.len());
        }
        Ok(())
    }

    /// Store the result of a forward pass: full per-layer K/V and the new slots.
    pub(crate) fn commit(&mut self, kv: Vec<(Tensor, Tensor)>, new: Vec<Slot>) -> Result<()> {
        ensure!(kv.len() == self.layers.len(), "layer count mismatch");
        let len = self.slots.len() + new.len();
        for (i, (k, v)) in kv.into_iter().enumerate() {
            ensure!(k.dim(2)? == len, "layer {i}: K has {} slots, expected {len}", k.dim(2)?);
            self.layers[i] = Some((k, v));
        }
        self.slots.extend(new);
        Ok(())
    }

    /// Keep the first `n` slots.
    pub fn truncate(&mut self, n: usize) -> Result<()> {
        if n >= self.len() {
            return Ok(());
        }
        for layer in self.layers.iter_mut() {
            *layer = match layer.take() {
                Some((k, v)) if n > 0 => {
                    Some((k.narrow(2, 0, n)?.contiguous()?, v.narrow(2, 0, n)?.contiguous()?))
                }
                _ => None,
            };
        }
        self.slots.truncate(n);
        Ok(())
    }

    /// Keep only the slots at `keep` (ascending indices), in that order.
    pub fn retain(&mut self, keep: &[usize]) -> Result<()> {
        ensure!(keep.windows(2).all(|w| w[0] < w[1]), "retain wants ascending unique indices");
        if let Some(&last) = keep.last() {
            ensure!(last < self.len(), "slot {last} is outside the context");
        }
        if keep.is_empty() {
            self.layers.iter_mut().for_each(|l| *l = None);
            self.slots.clear();
            return Ok(());
        }
        for layer in self.layers.iter_mut().flatten() {
            let idx: Vec<u32> = keep.iter().map(|&i| i as u32).collect();
            let idx = Tensor::from_vec(idx, keep.len(), layer.0.device())?;
            *layer = (layer.0.index_select(&idx, 2)?, layer.1.index_select(&idx, 2)?);
        }
        self.slots = keep.iter().map(|&i| self.slots[i].clone()).collect();
        Ok(())
    }

    /// Delete slots. With [`Reposition::Compact`] everything after the hole moves
    /// back to close it (keys re-rotated).
    pub fn remove(&mut self, r: Range<usize>, rep: Reposition, rope: &Rope) -> Result<()> {
        self.check(&r)?;
        if r.is_empty() {
            return Ok(());
        }
        let shift = (rep == Reposition::Compact && r.end < self.len())
            .then(|| self.slots[r.start].pos - self.slots[r.end].pos);
        let keep: Vec<usize> = (0..r.start).chain(r.end..self.len()).collect();
        self.retain(&keep)?;
        if let Some(d) = shift {
            self.shift(r.start..self.len(), d, rope)?;
        }
        Ok(())
    }

    /// Give slots `start..start + positions.len()` new positions, re-rotating their keys.
    pub fn set_positions(&mut self, start: usize, positions: &[i64], rope: &Rope) -> Result<()> {
        let n = positions.len();
        self.check(&(start..start + n))?;
        let deltas: Vec<f64> = positions
            .iter()
            .zip(&self.slots[start..start + n])
            .map(|(&p, s)| (p - s.pos) as f64)
            .collect();
        if deltas.iter().all(|&d| d == 0.0) {
            return Ok(());
        }
        let mut tables: Option<(Tensor, Tensor)> = None;
        for layer in self.layers.iter_mut().flatten() {
            let k = &layer.0;
            let len = k.dim(2)?;
            let seg = k.narrow(2, start, n)?.contiguous()?;
            if tables.is_none() {
                tables = Some(rope.cos_sin(&deltas, seg.dtype())?);
            }
            let (cos, sin) = tables.as_ref().context("rope tables")?;
            let rotated = candle_nn::rotary_emb::rope(&seg, cos, sin)?;
            layer.0 = cat_seq(vec![
                k.narrow(2, 0, start)?,
                rotated,
                k.narrow(2, start + n, len - start - n)?,
            ])?;
        }
        for (s, &p) in self.slots[start..start + n].iter_mut().zip(positions) {
            s.pos = p;
        }
        Ok(())
    }

    /// Move slots in `r` by `delta` positions.
    pub fn shift(&mut self, r: Range<usize>, delta: i64, rope: &Rope) -> Result<()> {
        self.check(&r)?;
        let positions: Vec<i64> = self.slots[r.clone()].iter().map(|s| s.pos + delta).collect();
        self.set_positions(r.start, &positions, rope)
    }

    pub fn set_visible(&mut self, r: Range<usize>, visible: bool) -> Result<()> {
        self.check(&r)?;
        self.slots[r].iter_mut().for_each(|s| s.visible = visible);
        Ok(())
    }

    /// Insert `src`'s slots `src_range` before slot `at`. Slots from `at` on move
    /// so that they follow the inserted ones.
    pub fn insert_from(
        &mut self,
        at: usize,
        src: &KvCache,
        src_range: Range<usize>,
        rope: &Rope,
    ) -> Result<()> {
        ensure!(at <= self.len(), "insert point {at} is past the end ({})", self.len());
        src.check(&src_range)?;
        ensure!(src.n_layers() == self.n_layers(), "layer count mismatch");
        let n = src_range.len();
        if n == 0 {
            return Ok(());
        }
        if at < self.len() {
            let d = src.slots[src_range.end - 1].pos + 1 - self.slots[at].pos;
            if d != 0 {
                self.shift(at..self.len(), d, rope)?;
            }
        }
        let len = self.len();
        for (dst, s) in self.layers.iter_mut().zip(&src.layers) {
            let (sk, sv) = s.as_ref().context("source cache is empty")?;
            let nk = sk.narrow(2, src_range.start, n)?;
            let nv = sv.narrow(2, src_range.start, n)?;
            *dst = Some(match dst.take() {
                None => (nk.contiguous()?, nv.contiguous()?),
                Some((k, v)) => (
                    cat_seq(vec![k.narrow(2, 0, at)?, nk, k.narrow(2, at, len - at)?])?,
                    cat_seq(vec![v.narrow(2, 0, at)?, nv, v.narrow(2, at, len - at)?])?,
                ),
            });
        }
        self.slots.splice(at..at, src.slots[src_range].iter().cloned());
        Ok(())
    }

    /// Keys/values of `layer` for slots in `r`, each (1, kv_heads, r.len(), head_dim).
    pub fn segment(&self, layer: usize, r: Range<usize>) -> Result<(Tensor, Tensor)> {
        self.check(&r)?;
        let (k, v) = self.layer(layer).context("layer is empty")?;
        Ok((k.narrow(2, r.start, r.len())?, v.narrow(2, r.start, r.len())?))
    }

    /// Rewrite the keys/values of `layer` for slots in `r` directly. `f` gets the
    /// current segment and must return tensors of the same shape. Keys are the
    /// rotated keys at the slots' current positions.
    pub fn map_kv(
        &mut self,
        layer: usize,
        r: Range<usize>,
        f: impl FnOnce(&Tensor, &Tensor) -> Result<(Tensor, Tensor)>,
    ) -> Result<()> {
        let (k_seg, v_seg) = self.segment(layer, r.clone())?;
        let (nk, nv) = f(&k_seg, &v_seg)?;
        ensure!(nk.dims() == k_seg.dims() && nv.dims() == v_seg.dims(), "map_kv changed shapes");
        let (k, v) = self.layers[layer].take().context("layer is empty")?;
        let len = k.dim(2)?;
        let tail = len - r.end;
        self.layers[layer] = Some((
            cat_seq(vec![k.narrow(2, 0, r.start)?, nk.to_dtype(k.dtype())?, k.narrow(2, r.end, tail)?])?,
            cat_seq(vec![v.narrow(2, 0, r.start)?, nv.to_dtype(v.dtype())?, v.narrow(2, r.end, tail)?])?,
        ));
        Ok(())
    }
}
