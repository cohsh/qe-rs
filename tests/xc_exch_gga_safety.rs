use qe_rs::xc::exch_gga::pbex;

#[test]
fn pbex_rejects_undefined_source_table_indices_before_calculation() {
    // These are Rust-only safety cases; invoking the Fortran body with these
    // selectors would access DATA tables outside their declared bounds.
    for iflag in [i32::MIN, -1, 0, 10, i32::MAX] {
        for (rho, grho) in [(1.0, 1.0), (0.0, -0.0), (f64::NAN, f64::INFINITY)] {
            let error = pbex(rho, grho, iflag).unwrap_err();
            assert_eq!(error.routine, "pbex");
            assert_eq!(error.argument, "iflag");
            assert_eq!(error.value, iflag);
            assert_eq!((error.lower, error.upper), (1, 9));
        }
    }
}
