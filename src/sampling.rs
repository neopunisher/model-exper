//! Turning logits into a token.

use rand::{Rng, SeedableRng, rngs::StdRng};

#[derive(Clone, Debug)]
pub struct Sampler {
    /// 0 = greedy.
    pub temperature: f32,
    /// Nucleus sampling; 1 = off.
    pub top_p: f32,
    /// 0 = off.
    pub top_k: usize,
    /// 1 = off.
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    rng: StdRng,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    pub fn greedy() -> Self {
        Self { temperature: 0.0, ..Self::new(0) }
    }

    pub fn reseed(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);
    }

    /// Divide positive / multiply negative logits of recently seen tokens.
    pub fn penalize(&self, logits: &mut [f32], recent: &[u32]) {
        if self.repeat_penalty == 1.0 {
            return;
        }
        let mut seen = recent.to_vec();
        seen.sort_unstable();
        seen.dedup();
        for t in seen {
            if let Some(x) = logits.get_mut(t as usize) {
                *x = if *x >= 0.0 { *x / self.repeat_penalty } else { *x * self.repeat_penalty };
            }
        }
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 {
            return argmax(logits);
        }
        let probs = softmax(logits, self.temperature);
        let mut cand: Vec<usize> = if self.top_k == 0 && self.top_p >= 1.0 {
            (0..probs.len()).collect()
        } else {
            // The far tail can never survive top-p/top-k; skip sorting it.
            let mut c: Vec<usize> = (0..probs.len()).filter(|&i| probs[i] > 1e-9).collect();
            c.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
            if self.top_k > 0 {
                c.truncate(self.top_k);
            }
            if self.top_p < 1.0 {
                let mut acc = 0.0;
                if let Some(cut) = c.iter().position(|&i| {
                    acc += probs[i];
                    acc >= self.top_p
                }) {
                    c.truncate(cut + 1);
                }
            }
            c
        };
        if cand.is_empty() {
            cand.push(argmax(logits) as usize);
        }
        let total: f32 = cand.iter().map(|&i| probs[i]).sum();
        let mut r = self.rng.random::<f32>() * total;
        for &i in &cand {
            r -= probs[i];
            if r <= 0.0 {
                return i as u32;
            }
        }
        *cand.last().unwrap() as u32
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

pub fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    let t = if temperature > 0.0 { temperature } else { 1.0 };
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|&l| ((l - max) / t).exp()).collect();
    let sum: f32 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= sum);
    p
}

/// Total probability (temperature 1) of the tokens in `ids`, e.g. the stop tokens.
pub fn prob_of(logits: &[f32], ids: &[u32]) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return 0.0;
    }
    let total: f32 = logits.iter().map(|&l| (l - max).exp()).sum();
    let mut seen = ids.to_vec();
    seen.sort_unstable();
    seen.dedup();
    seen.iter().filter_map(|&i| logits.get(i as usize)).map(|&l| (l - max).exp()).sum::<f32>() / total
}

/// The k most likely tokens with their probabilities (temperature 1).
pub fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let p = softmax(logits, 1.0);
    let mut idx: Vec<usize> = (0..p.len()).collect();
    let k = k.min(idx.len());
    if k == 0 {
        return vec![];
    }
    idx.select_nth_unstable_by(k - 1, |&a, &b| p[b].total_cmp(&p[a]));
    idx.truncate(k);
    idx.sort_unstable_by(|&a, &b| p[b].total_cmp(&p[a]));
    idx.into_iter().map(|i| (i as u32, p[i])).collect()
}

/// The k largest raw scores (no softmax), e.g. for "which tokens does this direction push up".
pub fn top_scores(scores: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    let k = k.min(idx.len());
    if k == 0 {
        return vec![];
    }
    idx.select_nth_unstable_by(k - 1, |&a, &b| scores[b].total_cmp(&scores[a]));
    idx.truncate(k);
    idx.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    idx.into_iter().map(|i| (i as u32, scores[i])).collect()
}
