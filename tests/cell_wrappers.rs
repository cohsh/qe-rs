use qe_rs::cell::{CellOutputEvent, latgen, remake_cell};

const I: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[test]
fn latgen_reports_fatal_errors_after_the_original_mutations() {
    let mut a = I;
    let mut cell = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let error = latgen(8, &mut cell, &mut a).unwrap_err();
    assert_eq!(
        (error.routine, error.message, error.code),
        ("latgen", "wrong celldm(2)", 8)
    );
    assert_eq!(a, [[0.0; 3]; 3]);
    assert_eq!(cell[0], 2.0);
}

#[test]
fn successful_minus_thirteen_keeps_the_original_warning() {
    let mut a = I;
    let mut cell = [2.0, 1.2, 1.4, 0.0, 0.3, 0.0];
    let output = latgen(-13, &mut cell, &mut a).unwrap();
    assert_eq!(output.messages.len(), 1);
    assert_eq!(output.messages[0].routine, "latgen");
    assert_eq!(
        output.messages[0].message,
        "BEWARE: axis for ibrav=-13 changed, see documentation!"
    );
}

#[test]
fn zero_ibrav_negative_parameter_is_an_upstream_warning_not_fatal() {
    let mut a = I;
    let mut cell = [-2.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let output = latgen(0, &mut cell, &mut a).unwrap();
    assert_eq!(output.omega, 0.0);
    assert_eq!(output.messages[0].message, "wrong celldm(1)");
    assert_eq!(a[0][0], -2.0);
}

#[test]
fn free_cell_remake_preserves_vectors_and_undefined_output() {
    let mut a = I;
    let output = remake_cell(0, 3.0, &mut a);
    assert_eq!(a, I);
    assert_eq!(output.new_alat, None);
    assert_eq!(output.discrepancy, None);
    assert_eq!(
        output.events,
        [CellOutputEvent::GlobalStdout(
            "WARNING! With ibrav=0, cell_dofree='ibrav' has no effect. \n".into()
        )]
    );
}

#[test]
fn remake_preserves_normalized_cubic_cell_and_reports_new_units() {
    let mut a = I.map(|v| v.map(|x| x * 2.0));
    let original = a;
    let output = remake_cell(1, 3.0, &mut a);
    assert_eq!(a, original);
    assert_eq!(output.new_alat, Some(6.0));
    assert_eq!(output.discrepancy, Some([0.0; 3]));
    assert!(output.error.is_none());
    assert_eq!(
        output.events.last(),
        Some(&CellOutputEvent::DefaultStdout(
            "Discrepancy in bohr =     0.000000    0.000000    0.000000\n".into()
        ))
    );
}

#[test]
fn failed_remake_retains_pre_error_output_without_inventing_new_alat() {
    let mut a = I;
    let output = remake_cell(99, 1.0, &mut a);
    assert_eq!(output.error.unwrap().code, 99);
    assert!(matches!(&output.events[0], CellOutputEvent::Info(m) if m.routine == "at2celldm"));
    assert_eq!(output.new_alat, None);
    assert_eq!(a, [[0.0; 3]; 3]);
}

#[test]
fn fortran_fields_overflow_to_asterisks() {
    let mut a = I.map(|v| v.map(|x| x * 1.0e10));
    let output = remake_cell(1, 1.0, &mut a);
    assert!(output.events.iter().any(|event| matches!(event, CellOutputEvent::GlobalStdout(line) if line == " celldm(1) = ***************\n")));
}
