//! Validation-only link roots. The inspection workflow never executes this bin.
//! Taking opaque function addresses retains the real implementations without
//! evaluating a scientific input, allocating a BEEF state, or printing output.
use qe_rs::xc::beefun::{
    beef_set_type_, beeflocalcorr_, beeflocalcorrpot_, beeflocalcorrpotspin_, beeflocalcorrspin_,
    beefsetmode_, beefx_, beefxpot_,
};
use std::hint::black_box;

fn main() {
    black_box(beefx_ as *const ());
    black_box(beeflocalcorr_ as *const ());
    black_box(beefxpot_ as *const ());
    black_box(beeflocalcorrpot_ as *const ());
    black_box(beeflocalcorrspin_ as *const ());
    black_box(beeflocalcorrpotspin_ as *const ());
    black_box(beefsetmode_ as *const ());
    black_box(beef_set_type_::<std::io::Stdout> as *const ());
}
