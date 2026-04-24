use rayon::prelude::*;
use std::slice;

#[repr(C, align(32))]
#[derive(Clone, Default)]
pub struct ParamState {
    pub m: f32,
    pub v: f32,
    pub g1: f32,
    pub g2: f32,
    pub g3: f32,
    pub g4: f32,
    pub g5: f32,
    pub _pad: f32,
}

pub struct HocrOptimizer {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub weight_decay: f32,
    pub eps: f32,
    pub step_count: usize,
}

pub struct OptimizerState {
    pub states: Vec<ParamState>,
}

impl HocrOptimizer {
    pub fn new(lr: f32, beta1: f32, beta2: f32, weight_decay: f32, eps: f32) -> Self {
        Self { lr, beta1, beta2, weight_decay, eps, step_count: 0 }
    }

    pub fn init_state(param_size: usize) -> OptimizerState {
        OptimizerState {
            states: vec![ParamState::default(); param_size],
        }
    }

    pub fn step(&mut self, params: &mut [f32], grads: &[f32], state: &mut OptimizerState) {
        self.step_count += 1;
        let t = self.step_count as f32;
        
        let inv_bc1 = 1.0 / (1.0 - self.beta1.powf(t));
        let inv_bc2 = 1.0 / (1.0 - self.beta2.powf(t));

        let lr = self.lr;
        let wd = self.weight_decay;
        let beta1 = self.beta1;
        let beta2 = self.beta2;
        let eps = self.eps;

        let t0 = 1.7166667_f32;
        let t1 = -2.7083333_f32;
        let t2 = 1.3333333_f32;
        let t3 = -0.4166667_f32;
        let t4 = 0.0833333_f32;
        let t5 = -0.0083333_f32;

        params.par_iter_mut()
            .zip(grads.par_iter())
            .zip(state.states.par_iter_mut())
            .for_each(|((p, &g), s)| {
                if wd > 0.0 {
                    *p = (-lr * wd).mul_add(*p, *p); 
                }

                let d4 = g - 4.0 * s.g1 + 6.0 * s.g2 - 4.0 * s.g3 + s.g4;
                let d5 = g - 5.0 * s.g1 + 10.0 * s.g2 - 10.0 * s.g3 + 5.0 * s.g4 - s.g5;
                
                let chaos = (d4.abs() + d5.abs()) / (g.abs() + eps);
                let dampening = 1.0 / (1.0 + chaos);

                let mut taylor = t5.mul_add(s.g5, t4 * s.g4);
                taylor = t3.mul_add(s.g3, taylor);
                taylor = t2.mul_add(s.g2, taylor);
                taylor = t1.mul_add(s.g1, taylor);
                taylor = t0.mul_add(g, taylor);
                
                let g_pred = g + dampening * taylor;

                s.m = beta1.mul_add(s.m, (1.0 - beta1) * g_pred);
                let diff = g_pred - s.m;
                s.v = beta2.mul_add(s.v, (1.0 - beta2).mul_add(diff * diff, eps * eps));

                let m_hat = beta1.mul_add(s.m, (1.0 - beta1) * g_pred) * inv_bc1;
                let v_hat = (s.v * inv_bc2).sqrt() + eps;
                
                *p = (-lr).mul_add(m_hat / v_hat, *p);

                s.g5 = s.g4;
                s.g4 = s.g3;
                s.g3 = s.g2;
                s.g2 = s.g1;
                s.g1 = g;
            });
    }
}

// --- C ABI WRAPPER FOR PYTHON ctypes ---
#[no_mangle]
pub extern "C" fn hocr_new(lr: f32, beta1: f32, beta2: f32, weight_decay: f32, eps: f32) -> *mut HocrOptimizer {
    Box::into_raw(Box::new(HocrOptimizer::new(lr, beta1, beta2, weight_decay, eps)))
}

#[no_mangle]
pub extern "C" fn hocr_free(ptr: *mut HocrOptimizer) {
    if !ptr.is_null() {
        unsafe { let _ = Box::from_raw(ptr); }
    }
}

#[no_mangle]
pub extern "C" fn state_new(param_size: usize) -> *mut OptimizerState {
    Box::into_raw(Box::new(HocrOptimizer::init_state(param_size)))
}

#[no_mangle]
pub extern "C" fn state_free(ptr: *mut OptimizerState) {
    if !ptr.is_null() {
        unsafe { let _ = Box::from_raw(ptr); }
    }
}

#[no_mangle]
pub extern "C" fn hocr_step(
    opt: *mut HocrOptimizer, 
    params_ptr: *mut f32, 
    grads_ptr: *const f32, 
    state: *mut OptimizerState, 
    size: usize
) {
    unsafe {
        let opt_ref = &mut *opt;
        let state_ref = &mut *state;
        let params_slice = slice::from_raw_parts_mut(params_ptr, size);
        let grads_slice = slice::from_raw_parts(grads_ptr, size);
        opt_ref.step(params_slice, grads_slice, state_ref);
    }
}
