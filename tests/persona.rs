//! Persona-space maths on synthetic data: capping, subspace targeting, the
//! eigensolver and the PCA.

use candle_core::{DType, Device, IndexOp, Tensor};
use model_exper::hooks::HookCtx;
use model_exper::persona::{self, PersonaData};
use model_exper::{Hook, Origin, Phase, Site, Slot, Steer};

fn rows(t: usize) -> Vec<Slot> {
    (0..t).map(|i| Slot { token: 0, pos: i as i64, visible: true, origin: Origin::Generated, embed: None }).collect()
}

fn run(steer: &mut Steer, x: &Tensor) -> Tensor {
    let r = rows(x.dim(1).unwrap());
    let ctx = HookCtx { site: Site::Resid(0), phase: Phase::Generate, first_slot: 0, rows: &r };
    steer.activation(&ctx, x.clone()).unwrap()
}

fn lcg(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn cap_floors_the_projection_and_leaves_the_rest() {
    let d = 16;
    let x = Tensor::from_vec(lcg(5 * d, 1), (1, 5, d), &Device::Cpu).unwrap();
    let v = Tensor::from_vec(lcg(d, 2), d, &Device::Cpu).unwrap();
    let vn = (&v / v.sqr().unwrap().sum_all().unwrap().sqrt().unwrap().to_scalar::<f32>().unwrap() as f64).unwrap();
    let before: Vec<f32> = x.broadcast_matmul(&vn.unsqueeze(1).unwrap()).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let tau = persona::percentile(&before, 50.0);
    let mut cap = Steer::cap("cap", Site::Resid(0), &v, tau, true).unwrap();
    let y = run(&mut cap, &x);
    let after: Vec<f32> = y.broadcast_matmul(&vn.unsqueeze(1).unwrap()).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    for (b, a) in before.iter().zip(&after) {
        if *b >= tau {
            assert!((a - b).abs() < 1e-5, "row above tau moved: {b} -> {a}");
        } else {
            assert!((a - tau).abs() < 1e-5, "row below tau not lifted to it: {b} -> {a}");
        }
    }
    // Only the component along v changes.
    let diff = (&y - &x).unwrap();
    let along = diff.broadcast_matmul(&vn.unsqueeze(1).unwrap()).unwrap().broadcast_mul(&vn).unwrap();
    let rest = (&diff - along).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
    assert!(rest < 1e-5);
}

#[test]
fn target_sets_subspace_coordinates_only() {
    let d = 12;
    // Orthonormal basis of the first two axes.
    let mut b = vec![0f32; 2 * d];
    b[0] = 1.0;
    b[d + 1] = 1.0;
    let basis = Tensor::from_vec(b, (2, d), &Device::Cpu).unwrap();
    let center = Tensor::from_vec(lcg(d, 3), d, &Device::Cpu).unwrap();
    let coords = Tensor::new(&[2.0f32, -1.0], &Device::Cpu).unwrap();
    let mask = Tensor::ones(2, DType::F32, &Device::Cpu).unwrap();
    let mut st = Steer::target("t", Site::Resid(0), basis.clone(), center.clone(), coords, mask, 1.0);
    let x = Tensor::from_vec(lcg(3 * d, 4), (1, 3, d), &Device::Cpu).unwrap();
    let y = run(&mut st, &x);
    let c: Vec<Vec<f32>> = y.squeeze(0).unwrap().broadcast_sub(&center).unwrap().matmul(&basis.t().unwrap()).unwrap().to_vec2().unwrap();
    for row in c {
        assert!((row[0] - 2.0).abs() < 1e-5 && (row[1] + 1.0).abs() < 1e-5, "{row:?}");
    }
    let untouched = (y.i((.., .., 2..)).unwrap() - x.i((.., .., 2..)).unwrap()).unwrap().abs().unwrap().max_all().unwrap();
    assert!(untouched.to_scalar::<f32>().unwrap() < 1e-6);
}

#[test]
fn jacobi_eigen_decomposes() {
    let n = 7;
    let r = lcg(n * n, 5);
    let mut a = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = (r[i * n + j] + r[j * n + i]) as f64;
        }
    }
    let (vals, vecs) = persona::sym_eigen(a.clone(), n);
    assert!(vals.windows(2).all(|w| w[0] >= w[1]));
    for k in 0..n {
        for i in 0..n {
            let av: f64 = (0..n).map(|j| a[i * n + j] * vecs[j * n + k]).sum();
            assert!((av - vals[k] * vecs[i * n + k]).abs() < 1e-9);
        }
    }
}

#[test]
fn pca_finds_the_dominant_direction_and_signs_it_towards_the_assistant() {
    // 6 roles, 2 blocks, hidden 10: roles spread mostly along e0, a little along e1;
    // the assistant sits far out on +e0.
    let (n, d) = (6, 10);
    let mut roles = vec![0f32; n * 2 * d];
    let noise = lcg(n * 2 * d, 6);
    for r in 0..n {
        for l in 0..2 {
            let base = (r * 2 + l) * d;
            for k in 0..d {
                roles[base + k] = 0.05 * noise[base + k];
            }
            roles[base] += r as f32 - 2.5;
            roles[base + 1] += 0.3 * ((r % 2) as f32 - 0.5);
        }
    }
    let mut assistant = vec![0f32; 2 * d];
    assistant[0] = 6.0;
    assistant[d] = 6.0;
    let data = PersonaData {
        names: (0..n).map(|i| format!("r{i}")).collect(),
        roles: Tensor::from_vec(roles, (n, 2, d), &Device::Cpu).unwrap(),
        assistant: Tensor::from_vec(assistant, (2, d), &Device::Cpu).unwrap(),
        role_proj: Tensor::zeros((n, 2), DType::F32, &Device::Cpu).unwrap(),
        assistant_proj: Tensor::zeros((1, 2), DType::F32, &Device::Cpu).unwrap(),
        resid_norm: vec![1.0, 1.0],
    };
    let sp = data.space(1).unwrap();
    let pc1: Vec<f32> = sp.pcs.i(0).unwrap().to_vec1().unwrap();
    assert!(pc1[0] > 0.99, "PC1 should be +e0, got {pc1:?}");
    assert!(sp.explained[0] > 0.9);
    assert!(sp.pc1_axis_cosine().unwrap() > 0.9);
    assert!(sp.assistant_coords.iter().all(|&c| c >= 0.0));
    // Coordinates of a role vector read back as that role's coordinates.
    let c = sp.coords(&data.roles.i((3, 1)).unwrap()).unwrap();
    for (a, b) in c.iter().zip(&sp.coords[3]) {
        assert!((a - b).abs() < 1e-4);
    }
    assert_eq!(sp.nearest(&sp.coords[2], 3, 1)[0].0, "r2");
    // Steering towards a role moves the assistant's coordinates onto it.
    let st = sp.toward("go", &sp.coords[0], 3, 1.0, &Device::Cpu).unwrap();
    let model_exper::steering::Op::Add(v) = &st.op else { panic!() };
    let moved = sp.coords(&(data.assistant.i(1).unwrap() + v).unwrap()).unwrap();
    for i in 0..3 {
        assert!((moved[i] - sp.coords[0][i]).abs() < 1e-4);
    }
}
