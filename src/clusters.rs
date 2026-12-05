//! Clusters of the canonical key space, sampling from them, and moving points around.
//!
//! The known subjects' points ([`crate::atlas::Atlas`]) are grouped by spherical k-means:
//! cosine about the points' centre, the same measure the map's nearest subjects use. A
//! cluster is labelled by its commonest relation and its most central subjects.
//!
//! Each cluster also gets a Gaussian in the full space: its members' mean, their top
//! principal directions with each one's spread, and one spread for every other
//! direction. Samples from it are points no model produced; carried into a model with
//! [`crate::canonical::View::from_canonical`] and swapped into a prompt, they show what
//! "a random member of the class" means to that model.
//!
//! The map's axes are orthonormal, so moving a point by (dx, dy) on the map moves it by
//! dx·axis₁ + dy·axis₂ in the full space and leaves every other direction as it was
//! ([`moved_to`]). Two points that look close on the map can still be far apart in the
//! other 253 directions.

use anyhow::{Result, ensure};
use nalgebra::{DMatrix, DVector};
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::align;
use crate::atlas::Atlas;

/// How many principal directions each cluster's Gaussian keeps.
const RANK: usize = 8;

#[derive(Clone, Debug)]
pub struct Cluster {
    /// Members (atlas entry indices), most central first.
    pub members: Vec<usize>,
    /// (relation, members of it), commonest first.
    pub relations: Vec<(String, usize)>,
    /// "capital: Spain, Italy": the commonest relation and the two most central subjects.
    pub label: String,
    /// Its members' mean point (raw canonical coordinates).
    pub mean: DVector<f64>,
    /// (dim, r) top principal directions of its members about the mean, and the spread
    /// (standard deviation) along each; `resid` along every other direction.
    pub basis: DMatrix<f64>,
    pub sd: DVector<f64>,
    pub resid: f64,
    /// Root-mean-square distance of its members from the mean.
    pub spread: f64,
}

#[derive(Clone, Debug)]
pub struct Clusters {
    pub clusters: Vec<Cluster>,
    /// Each atlas entry's cluster.
    pub assign: Vec<usize>,
    /// Unit directions of the cluster means about the atlas centre (dim, k): what a
    /// point is assigned by.
    pub dirs: DMatrix<f64>,
    pub centre: DVector<f64>,
    /// Mean cosine of each point to its cluster's direction.
    pub cohesion: f64,
}

fn unit(v: DVector<f64>) -> DVector<f64> {
    let n = v.norm().max(1e-30);
    v / n
}

/// A standard normal draw (Box-Muller).
pub fn normal(rng: &mut StdRng) -> f64 {
    let (u1, u2): (f64, f64) = (rng.random::<f64>().max(1e-300), rng.random());
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Spherical k-means on the columns of `u` (unit vectors): (assignments, directions,
/// total cosine). k-means++ starts, `restarts` of them, the best kept.
fn kmeans(u: &DMatrix<f64>, k: usize, seed: u64, restarts: usize) -> (Vec<usize>, DMatrix<f64>, f64) {
    let n = u.ncols();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut best: Option<(Vec<usize>, DMatrix<f64>, f64)> = None;
    for _ in 0..restarts {
        // k-means++ on 1 - cosine.
        let mut cents: Vec<DVector<f64>> = vec![u.column(rng.random_range(0..n)).into_owned()];
        while cents.len() < k {
            let d: Vec<f64> = (0..n).map(|j| cents.iter().map(|c| 1.0 - c.dot(&u.column(j))).fold(f64::INFINITY, f64::min).max(0.0)).collect();
            let total: f64 = d.iter().sum();
            let mut r = rng.random::<f64>() * total;
            let mut pick = n - 1;
            for (j, x) in d.iter().enumerate() {
                r -= x;
                if r <= 0.0 {
                    pick = j;
                    break;
                }
            }
            cents.push(u.column(pick).into_owned());
        }
        let mut c = DMatrix::from_columns(&cents);
        let mut assign = vec![usize::MAX; n];
        for _ in 0..100 {
            let sims = c.transpose() * u; // (k, n)
            let next: Vec<usize> = (0..n).map(|j| sims.column(j).argmax().0).collect();
            let changed = next != assign;
            assign = next;
            for q in 0..k {
                let mut s = DVector::zeros(u.nrows());
                let mut m = 0;
                for j in (0..n).filter(|&j| assign[j] == q) {
                    s += u.column(j);
                    m += 1;
                }
                // An empty cluster takes the point worst served by its own.
                if m == 0 {
                    let far = (0..n).min_by(|&a, &b| sims[(assign[a], a)].total_cmp(&sims[(assign[b], b)])).unwrap();
                    s = u.column(far).into_owned();
                }
                c.set_column(q, &unit(s));
            }
            if !changed {
                break;
            }
        }
        let score: f64 = (0..n).map(|j| c.column(assign[j]).dot(&u.column(j))).sum();
        if best.as_ref().is_none_or(|b| score > b.2) {
            best = Some((assign, c, score));
        }
    }
    best.unwrap()
}

impl Clusters {
    /// `k` clusters of the atlas's points; the same `seed` gives the same clusters.
    pub fn fit(atlas: &Atlas, k: usize, seed: u64) -> Result<Clusters> {
        let n = atlas.entries.len();
        ensure!(k >= 2 && k <= n / 3, "k must be between 2 and {}", n / 3);
        let centre = atlas.centre.clone();
        let u = DMatrix::from_columns(&(0..n).map(|j| unit(atlas.points.column(j) - &centre)).collect::<Vec<_>>());
        let (assign, dirs, score) = kmeans(&u, k, seed, 8);
        // Number the clusters by size, largest first.
        let mut order: Vec<usize> = (0..k).collect();
        let size = |q: usize| assign.iter().filter(|&&a| a == q).count();
        order.sort_by_key(|&q| std::cmp::Reverse(size(q)));
        let renum: Vec<usize> = (0..k).map(|q| order.iter().position(|&o| o == q).unwrap()).collect();
        let assign: Vec<usize> = assign.iter().map(|&a| renum[a]).collect();
        let dirs = DMatrix::from_columns(&order.iter().map(|&q| dirs.column(q).into_owned()).collect::<Vec<_>>());

        let mut clusters = Vec::with_capacity(k);
        for q in 0..k {
            let mut members: Vec<usize> = (0..n).filter(|&j| assign[j] == q).collect();
            members.sort_by(|&a, &b| dirs.column(q).dot(&u.column(b)).total_cmp(&dirs.column(q).dot(&u.column(a))));
            let mut relations: Vec<(String, usize)> = Vec::new();
            for &j in &members {
                let r = &atlas.entries[j].relation;
                match relations.iter_mut().find(|(x, _)| x == r) {
                    Some(x) => x.1 += 1,
                    None => relations.push((r.clone(), 1)),
                }
            }
            relations.sort_by(|a, b| b.1.cmp(&a.1));
            let top = distinct_subjects(atlas, &members, 2);
            let label = format!("{}: {}", relations.first().map_or("", |r| r.0.as_str()), top.join(", "));
            let pts = DMatrix::from_columns(&members.iter().map(|&j| atlas.points.column(j).into_owned()).collect::<Vec<_>>());
            let (mean, centred) = align::center(&pts);
            let m = members.len();
            let r = RANK.min(m.saturating_sub(1)).max(1);
            let basis = align::principal(&centred, r);
            let r = basis.ncols();
            let denom = (m.max(2) - 1) as f64;
            let sd = DVector::from_iterator(r, (0..r).map(|i| (basis.column(i).transpose() * &centred).norm() / denom.sqrt()));
            let total = centred.norm_squared() / denom;
            let resid = ((total - sd.norm_squared()).max(0.0) / (atlas.dim - r).max(1) as f64).sqrt();
            let spread = (centred.norm_squared() / m as f64).sqrt();
            clusters.push(Cluster { members, relations, label, mean, basis, sd, resid, spread });
        }
        Ok(Clusters { clusters, assign, dirs, centre, cohesion: score / n as f64 })
    }

    /// The cluster `p` falls in (nearest direction by cosine about the centre) and that cosine.
    pub fn of(&self, p: &DVector<f64>) -> (usize, f64) {
        let sims = self.dirs.transpose() * unit(p - &self.centre);
        let (q, s) = sims.argmax();
        (q, s)
    }

    /// A draw from cluster `q`'s Gaussian, its spread scaled by `temp` (1: as fitted).
    pub fn sample(&self, q: usize, temp: f64, rng: &mut StdRng) -> DVector<f64> {
        let c = &self.clusters[q];
        let dim = c.mean.len();
        let along = DVector::from_iterator(c.sd.len(), c.sd.iter().map(|s| s * normal(rng)));
        let mut p = &c.basis * along;
        if c.resid > 0.0 {
            // Noise off the principal directions only.
            let z = DVector::from_fn(dim, |_, _| normal(rng) * c.resid);
            let off = &z - &c.basis * (c.basis.transpose() * &z);
            p += off;
        }
        &c.mean + p * temp
    }
}

/// The first `k` different subjects among `members` (a country appears once per relation).
pub fn distinct_subjects(atlas: &Atlas, members: &[usize], k: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for &j in members {
        let s = &atlas.entries[j].subject;
        if !out.contains(s) {
            out.push(s.clone());
            if out.len() == k {
                break;
            }
        }
    }
    out
}

/// Move `p` by (dx, dy, dz) along a map's orthonormal `axes` (3, dim); every direction
/// off the map is left as it was.
pub fn moved(axes: &DMatrix<f64>, p: &DVector<f64>, d: [f64; 3]) -> DVector<f64> {
    p + axes.transpose() * DVector::from_row_slice(&d)
}

/// `p` moved to land on map coordinates `to` (only the axes given; the rest unchanged).
pub fn moved_to(axes: &DMatrix<f64>, centre: &DVector<f64>, p: &DVector<f64>, to: &[f64]) -> DVector<f64> {
    let now = axes * (p - centre);
    let mut d = [0.0; 3];
    for (i, t) in to.iter().enumerate().take(3) {
        d[i] = t - now[i];
    }
    moved(axes, p, d)
}

/// A unit direction of random noise in the full space.
pub fn random_direction(dim: usize, rng: &mut StdRng) -> DVector<f64> {
    unit(DVector::from_fn(dim, |_, _| normal(rng)))
}
