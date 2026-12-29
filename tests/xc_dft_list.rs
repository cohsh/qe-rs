use qe_rs::fortran::FChar;
use qe_rs::xc::qe_dft_list::{DftList, notset};

#[test]
fn exact_character_comparison_keeps_case_and_only_pads_spaces() {
    let table = DftList::default();
    for (name, expected) in [
        (b"PZ".as_slice(), [1, 1, 0, 0, 0, 0]),
        (b"PZ              ", [1, 1, 0, 0, 0, 0]),
        (b"none", [1, 4, 0, 0, 0, 0]),
        (b"NONE", [notset; 6]),
        (b"pz", [notset; 6]),
        (b" PZ", [notset; 6]),
        (b"PZ\t", [notset; 6]),
        (b"PZ\0", [notset; 6]),
        (b"", [notset; 6]),
        (b"\xff", [notset; 6]),
    ] {
        let mut ids = [918; 6];
        table.get_IDs_from_shortname(name, &mut ids);
        assert_eq!(ids, expected);
    }
}

#[test]
fn reverse_lookup_truncates_or_pads_the_actual_caller_width() {
    let table = DftList::default();
    for width in [0, 1, 2, 6, 7, 9, 10, 11, 37, 256] {
        let mut name = vec![0xff; width];
        let mut position = Some(99);
        table.get_shortname_from_IDs(&[6, 4, 42, 3, 0, 0], &mut name, Some(&mut position));
        let mut expected = vec![b' '; width];
        let copied = width.min(7);
        expected[..copied].copy_from_slice(&b"BHAHLYP"[..copied]);
        assert_eq!(name, expected);
        assert_eq!(position, Some(28));
    }
}

#[test]
fn a_miss_preserves_every_name_byte_and_undefines_a_present_out_index() {
    let table = DftList::default();
    for ids in [[notset; 6], [i32::MIN; 6], [i32::MAX; 6], [0; 6]] {
        let mut name = [0, 255, b' ', b'x', b'\t', b' ', 254];
        let original = name;
        let mut index = Some(71);
        table.get_shortname_from_IDs(&ids, &mut name, Some(&mut index));
        assert_eq!(name, original);
        assert_eq!(index, None);
        table.get_shortname_from_IDs(&ids, &mut name, None);
        assert_eq!(name, original);
    }
}

#[test]
fn public_mutable_labels_and_ids_use_the_first_matching_entry() {
    let mut table = DftList::default();
    table.dft_full[0].name = FChar::from_bytes(b"raw-\xff");
    table.dft_full[0].name2 = FChar::from("PBE");
    table.dft_full[0].IDs = [-17, 2, 3, 4, 5, 6];
    table.dft_full[1].IDs = table.dft_full[0].IDs;
    let mut ids = [0; 6];
    table.get_IDs_from_shortname(b"PBE", &mut ids);
    assert_eq!(ids, [-17, 2, 3, 4, 5, 6]);
    let mut name = [b'?'; 12];
    let mut index = None;
    table.get_shortname_from_IDs(&ids, &mut name, Some(&mut index));
    assert_eq!(&name, b"raw-\xff       ");
    assert_eq!(index, Some(1));
    table.get_IDs_from_shortname(b"raw-\xff  ", &mut ids);
    assert_eq!(ids, [-17, 2, 3, 4, 5, 6]);
    assert_eq!(DftList::default().dft_full[0].name, FChar::from("PZ"));
}

#[test]
fn term_storage_and_libxc_placeholder_are_preserved_without_settings_logic() {
    let mut table = DftList::default();
    assert_eq!(table.dft_GGAx_name[51], FChar::from("W3MX"));
    assert_eq!(table.dft_MGGA_name[7], FChar::from("xxxx"));
    table.dft_MGGA_name[7] = FChar::from_bytes(&[0, 255, 1, 2]);
    assert_eq!(table.dft_MGGA_name[7].as_bytes(), &[0, 255, 1, 2]);
    let mut ids = [0; 6];
    table.get_IDs_from_shortname(b"BEEF_LXC", &mut ids);
    assert_eq!(ids, [0, 0, 0, 15, 0, 0]);
    table.get_IDs_from_shortname(b"SCAN", &mut ids);
    assert_eq!(ids, [0, 0, 0, 0, 5, 0]);
}
