use qe_rs::fortran::{Complex64, FArray, FChar};
use qe_rs::upf::xmltools::{XmlError, XmlTools, i2c, l2c, r2c, xml_protect};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct File(PathBuf);
impl File {
    fn new(bytes: &[u8]) -> Self {
        let p = std::env::temp_dir().join(format!(
            "qe-rs-xml-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&p, bytes).unwrap();
        Self(p)
    }
}
impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn reader(bytes: &[u8]) -> (File, XmlTools) {
    let f = File::new(bytes);
    let mut x = XmlTools::new();
    assert_ne!(x.xml_open_file(&f.0), -1);
    (f, x)
}
#[test]
fn attributes_and_scalar_records() {
    let (_f, mut x) = reader(b"<A i=' -17 ' r=\"1.25D+2\" l='TRUE' c=' ab cd '/>\n<B> 41 </B>\n");
    assert_eq!(x.xmlr_opentag(b"A", true).unwrap(), -1);
    assert_eq!(x.get_i_attr(b"i").unwrap(), -17);
    assert_eq!(x.get_r_attr(b"r").unwrap(), 125.0);
    assert!(x.get_l_attr(b"l").unwrap());
    assert_eq!(x.get_c_attr::<8>(b"c").as_bytes(), b"ab cd   ");
    let mut v = None;
    assert_eq!(x.readtag_i_option(b"B", &mut v, true).unwrap(), 0);
    assert_eq!(v, Some(41));
    assert_eq!(x.level(), 0);
}
#[test]
fn retry_codes_and_small_real_vector_quirk() {
    let (_f, mut x) = reader(b"<X>1 2 3</X>\n<Y/>\n");
    assert_eq!(x.xmlr_opentag(b"Y", true).unwrap(), -1);
    let mut a = FArray::from_vec([3], [1], vec![9.; 3]).unwrap();
    assert_eq!(x.readtag_rv(b"X", &mut a, true).unwrap(), -10);
    assert_eq!(a.as_defined_slice().unwrap(), [0.; 3]);
    assert_eq!(x.xmlr_opentag(b"Y", true).unwrap(), -1);
    assert_eq!(x.xmlr_opentag(b"Y", true).unwrap(), -11);
}
#[test]
fn array_column_order_and_interleaved_complex() {
    let (_f, mut x) = reader(b"<R>\n1 2 3 4 5 6 7 8\n</R>\n<Z>\n1 -2 3 -4\n</Z>\n");
    let mut a = FArray::uninitialized([2, 2, 2], [1; 3]).unwrap();
    assert_eq!(x.readtag_rt(b"R", &mut a, true).unwrap(), 0);
    assert_eq!(*a.get([2, 1, 2]).unwrap(), 6.);
    let mut z = FArray::uninitialized([1, 2], [1; 2]).unwrap();
    assert_eq!(x.readtag_zm(b"Z", &mut z, true).unwrap(), 0);
    assert_eq!(
        z.as_defined_slice().unwrap(),
        [Complex64 { re: 1., im: -2. }, Complex64 { re: 3., im: -4. }]
    );
}
#[test]
fn partial_array_assignment_preserves_undefinedness() {
    let (_f, mut x) = reader(b"<R>\n1, ,3 /\n</R>\n");
    let mut a = FArray::from_vec([4], [1], vec![9.; 4]).unwrap();
    assert_eq!(x.readtag_rv(b"R", &mut a, true).unwrap(), 0);
    assert_eq!(a.defined(), [true, false, true, false]);
    assert_eq!(a.data()[0], 1.);
    assert_eq!(a.data()[2], 3.);
}
#[test]
fn option_scalar_null_is_undefined() {
    let (_f, mut x) = reader(b"<A>/</A>\n<B r='/'/>\n");
    let mut a = Some(99);
    assert_eq!(x.readtag_i_option(b"A", &mut a, true).unwrap(), 0);
    assert_eq!(a, None);
    x.xmlr_opentag(b"B", true).unwrap();
    assert_eq!(x.get_r_attr_option(b"r").unwrap(), None);
}

#[test]
fn attribute_endfile_is_runtime_failure_and_null_is_not_zero() {
    let (_f, mut x) = reader(b"<A i='\t' r='\t' l='\t' n='/'/>\n");
    x.xmlr_opentag(b"A", true).unwrap();
    assert_eq!(x.get_i_attr_option(b"i"), Err(XmlError::ReadRuntime(-1)));
    assert_eq!(x.get_r_attr_option(b"r"), Err(XmlError::ReadRuntime(-1)));
    assert_eq!(x.get_l_attr_option(b"l"), Err(XmlError::ReadRuntime(-1)));
    assert!(x.take_messages().is_empty());
    assert_eq!(x.get_i_attr_option(b"n").unwrap(), None);
    assert!(matches!(
        x.get_i_attr(b"n"),
        Err(XmlError::UndefinedReferenceDomain(_))
    ));
    assert_eq!(x.get_i_attr(b"absent").unwrap(), 0);
}
#[test]
fn internal_attribute_endfile_byte_retains_runtime_path() {
    let (_f, mut x) = reader(b"<A i='\xff' r='\xff' l='\xff'/>\n");
    x.xmlr_opentag(b"A", true).unwrap();
    assert_eq!(x.get_i_attr_option(b"i"), Err(XmlError::ReadRuntime(-1)));
    assert_eq!(x.get_r_attr_option(b"r"), Err(XmlError::ReadRuntime(-1)));
    assert_eq!(x.get_l_attr_option(b"l"), Err(XmlError::ReadRuntime(-1)));
    assert!(x.take_messages().is_empty());
}
#[test]
fn text_concatenation_and_truncation() {
    let (_f, mut x) = reader(b"<A> first\n second \nthird</A>\n");
    let mut a = FChar::<9>::blank();
    assert_eq!(x.readtag_c(b"A", &mut a, true).unwrap(), 0);
    assert_eq!(a.as_bytes(), b"firstseco");
}
#[test]
fn no_ierr_does_not_retry() {
    let (_f, mut x) = reader(b"<A/>\n");
    assert_eq!(x.xmlr_opentag(b"A", false).unwrap(), -1);
    assert_eq!(x.xmlr_opentag(b"A", false).unwrap(), 1);
    assert_eq!(x.take_messages().len(), 1);
    assert_eq!(x.xmlr_opentag(b"A", true), Err(XmlError::ReadRuntime(5001)));
    x.rewind().unwrap();
    assert_eq!(x.xmlr_opentag(b"A", true).unwrap(), -1);
}
#[test]
fn line_and_level_bounds() {
    let long = [vec![b' '; 1025], b"<A/>\n".to_vec()].concat();
    let (_f, mut x) = reader(&long);
    assert_eq!(x.xmlr_opentag(b"A", true).unwrap(), 3);
    let bytes = b"<A>\n".repeat(10);
    let (_f, mut x) = reader(&bytes);
    for _ in 0..9 {
        assert_eq!(x.xmlr_opentag(b"A", true).unwrap(), 0);
    }
    assert_eq!(x.xmlr_opentag(b"A", true).unwrap(), 4);
    assert_eq!(x.level(), 10);
}
#[test]
fn second_file_retains_first_cursor_and_restores_level() {
    let (f, mut x) = reader(b"<A>\n<B/>\n</A>\n");
    assert_eq!(x.xmlr_opentag(b"A", true).unwrap(), 0);
    let g = File::new(b"<X/>\n");
    assert_ne!(x.xml_open_file(&g.0), -1);
    let h = File::new(b"");
    assert_eq!(x.xml_open_file(&h.0), -1);
    assert_eq!(x.xmlr_opentag(b"X", true).unwrap(), -1);
    x.xml_closefile().unwrap();
    assert_eq!(x.level(), 1);
    assert_eq!(x.xmlr_opentag(b"B", true).unwrap(), -1);
    assert_eq!(x.xmlr_closetag(None, true).unwrap(), 0);
    x.xml_closefile().unwrap();
    drop(f);
}
#[test]
fn original_malformed_closetag_nontermination_is_safe_error() {
    let (_f, mut x) = reader(b"<A>\n</A x>\n");
    x.xmlr_opentag(b"A", true).unwrap();
    assert!(matches!(
        x.xmlr_closetag(None, true),
        Err(XmlError::UndefinedReferenceDomain(_))
    ));
}
#[test]
fn writer_attributes_indentation_empty_and_process() {
    let (f, mut x) = reader(b"old content\nrest\n");
    x.add_c_attr(b"version", b"1.0");
    x.writetag_c(b"xml", b"?", true).unwrap();
    x.xmlw_opentag(b"A", true, false).unwrap();
    x.add_i_attr(b"n", 3);
    x.writetag_c(b"B", b"", true).unwrap();
    x.writetag_c(b"C", b"text", true).unwrap();
    x.xmlw_closetag(None, false).unwrap();
    x.xml_closefile().unwrap();
    assert_eq!(
        std::fs::read(&f.0).unwrap(),
        b"<?xml version=\"1.0\"?>\n<A>\n  <B n=\"3\"/>\n  <C>text</C>\n</A>\n"
    );
}
#[test]
fn a_write_makes_its_record_the_last_one() {
    let (f, mut x) = reader(b"<A>\nold\nolder\n");
    assert_eq!(x.xmlr_opentag(b"A", true).unwrap(), 0);
    x.write_records(b"1 2\n3 4\n").unwrap();
    assert_eq!(x.position().unwrap(), 3);
    // The records are in the file before it is closed.
    assert_eq!(std::fs::read(&f.0).unwrap(), b"<A>\n1 2\n3 4\n");
    x.xmlw_closetag(None, false).unwrap();
    x.rewind().unwrap();
    let mut a = FArray::uninitialized([4], [1]).unwrap();
    assert_eq!(x.readtag_rv(b"A", &mut a, true).unwrap(), 0);
    assert_eq!(a.as_defined_slice().unwrap(), [1., 2., 3., 4.]);
    x.rewind().unwrap();
    assert_eq!(x.xmlr_opentag(b"A", true).unwrap(), 0);
    x.xmlw_closetag(None, false).unwrap();
    x.xml_closefile().unwrap();
    assert_eq!(std::fs::read(&f.0).unwrap(), b"<A>\n</A>\n");
}
#[test]
fn records_without_an_end_receive_it() {
    let (f, mut x) = reader(b"<A>");
    assert_eq!(x.xmlr_opentag(b"A", true).unwrap(), 0);
    assert_eq!(x.xmlw_opentag(b"B", true, true).unwrap(), 0);
    assert_eq!(x.position().unwrap(), 1);
    assert_eq!(std::fs::read(&f.0).unwrap(), b"<A>\n  <B>");
    drop(x);
    assert_eq!(std::fs::read(&f.0).unwrap(), b"<A>\n  <B>\n");
}
#[test]
fn original_escape_and_numeric_conversions() {
    assert_eq!(xml_protect(b"  <a & b=\"c\">  "), b"*a @ b='c'*");
    assert_eq!(i2c(i32::MIN), b"-2147483648");
    assert_eq!(l2c(true), b"true");
    assert_eq!(r2c(1.), b"1.0000000000000000");
    assert_eq!(r2c(-0.), b"-0.0000000000000000");
    assert_eq!(r2c(1e17), b"1.0000000000000000E+017");
}

#[test]
fn complex_null_keeps_assigned_components_explicit() {
    let (_f, mut x) = reader(b"<A>\n1,,3 4 /\n</A>\n");
    let mut a = FArray::uninitialized([3], [1]).unwrap();
    assert_eq!(x.readtag_zv(b"A", &mut a, true).unwrap(), 0);
    assert_eq!(
        x.complex_component_defined(),
        [[true, false], [true, true], [false, false]]
    );
    assert_eq!(a.defined(), [false, true, false]);
    assert_eq!(a.data()[0].re, 1.);
    assert_eq!(a.data()[1], Complex64 { re: 3., im: 4. });
}
#[test]
fn oversized_value_nontermination_is_a_safe_domain_error() {
    let data = [b"<A>\n".as_slice(), &vec![b'x'; 1040], b"\n"].concat();
    let (_f, mut x) = reader(&data);
    let mut value = FChar::<80>::blank();
    assert!(matches!(
        x.readtag_c(b"A", &mut value, true),
        Err(XmlError::UndefinedReferenceDomain(_))
    ));
}
