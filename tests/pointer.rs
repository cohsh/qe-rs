use qe_rs::fortran::{FPointer, PointerError};
#[test]
fn undefined_and_disassociated_are_distinct() {
    let mut p = FPointer::<f64, 1>::default();
    assert_eq!(p.associated(), Err(PointerError::UndefinedAssociation));
    p.nullify();
    assert_eq!(p.associated(), Ok(false));
    assert_eq!(p.get([1]), Err(PointerError::Disassociated));
}
#[test]
fn allocation_preserves_bounds_and_undefined_mask() {
    let mut p = FPointer::<i32, 2>::default();
    p.allocate([2, 3], [-1, 0]).unwrap();
    assert!(p.associated().unwrap());
    assert_eq!(p.borrow().unwrap().lower_bounds(), [-1, 0]);
    assert!(p.get([-1, 0]).is_err());
    p.set([-1, 0], 7).unwrap();
    assert_eq!(p.get([-1, 0]).unwrap(), 7);
    assert_eq!(
        p.borrow().unwrap().defined(),
        [true, false, false, false, false, false]
    );
}
#[test]
fn clone_and_associate_share_target() {
    let mut p = FPointer::default();
    p.allocate([2], [1]).unwrap();
    p.fill(3_i32).unwrap();
    let q = p.clone();
    q.set([2], 8).unwrap();
    assert_eq!(p.get([2]).unwrap(), 8);
    let mut r = FPointer::default();
    r.associate(&q).unwrap();
    r.set([1], 9).unwrap();
    assert_eq!(q.get([1]).unwrap(), 9);
}
#[test]
fn nullify_does_not_free_an_alias_target() {
    let mut p = FPointer::default();
    p.allocate([1], [1]).unwrap();
    p.set([1], 17_i32).unwrap();
    let q = p.clone();
    p.nullify();
    assert_eq!(q.get([1]).unwrap(), 17);
    assert_eq!(p.associated(), Ok(false));
}
#[test]
fn reallocate_preserves_previous_target_through_alias() {
    let mut p = FPointer::default();
    p.allocate([1], [1]).unwrap();
    p.set([1], 17_i32).unwrap();
    let q = p.clone();
    p.allocate([3], [0]).unwrap();
    p.fill(2).unwrap();
    assert_eq!(q.get([1]).unwrap(), 17);
    assert_eq!(p.get([0]).unwrap(), 2);
}
#[test]
fn deallocate_invalidates_other_aliases() {
    let mut p = FPointer::default();
    p.allocate([1], [1]).unwrap();
    p.fill(17_i32).unwrap();
    let mut q = p.clone();
    p.deallocate().unwrap();
    assert_eq!(p.associated(), Ok(false));
    assert_eq!(q.associated(), Err(PointerError::DanglingTarget));
    assert_eq!(q.get([1]), Err(PointerError::DanglingTarget));
    q.nullify();
    assert_eq!(q.associated(), Ok(false));
}
#[test]
fn borrow_conflict_is_a_safe_error() {
    let mut p = FPointer::default();
    p.allocate([1], [1]).unwrap();
    p.fill(1_i32).unwrap();
    let q = p.clone();
    let guard = p.borrow_mut().unwrap();
    assert_eq!(q.get([1]), Err(PointerError::BorrowConflict));
    assert_eq!(q.set([1], 2), Err(PointerError::BorrowConflict));
    drop(guard);
    assert_eq!(q.get([1]).unwrap(), 1);
}
#[test]
fn undefine_discards_association_without_freeing_alias() {
    let mut p = FPointer::default();
    p.allocate([1], [1]).unwrap();
    p.fill(4_i32).unwrap();
    let q = p.clone();
    p.undefine();
    assert_eq!(p.associated(), Err(PointerError::UndefinedAssociation));
    assert_eq!(q.get([1]).unwrap(), 4);
}
#[test]
fn zero_extent_is_a_live_target() {
    let mut p = FPointer::<i32, 1>::default();
    p.allocate([0], [-7]).unwrap();
    assert_eq!(p.associated(), Ok(true));
    assert_eq!(p.borrow().unwrap().lower_bounds(), [1]);
    p.deallocate().unwrap();
    assert_eq!(p.associated(), Ok(false));
}

#[test]
fn assignment_propagates_undefined_association_without_freeing_old_target() {
    let source = FPointer::<i32, 1>::default();
    let mut destination = FPointer::default();
    destination.allocate([1], [1]).unwrap();
    destination.fill(17).unwrap();
    let old_alias = destination.clone();
    destination.associate(&source).unwrap();
    assert_eq!(
        destination.associated(),
        Err(PointerError::UndefinedAssociation)
    );
    assert_eq!(old_alias.get([1]).unwrap(), 17);
}

#[test]
fn assignment_propagates_dangling_association_without_querying_target() {
    let mut owner = FPointer::default();
    owner.allocate([1], [1]).unwrap();
    owner.fill(17_i32).unwrap();
    let source = owner.clone();
    owner.deallocate().unwrap();
    let mut destination = FPointer::default();
    destination.nullify();
    destination.associate(&source).unwrap();
    assert_eq!(destination.associated(), Err(PointerError::DanglingTarget));
}

#[test]
fn assignment_does_not_borrow_target_storage() {
    let mut source = FPointer::default();
    source.allocate([1], [1]).unwrap();
    source.fill(17_i32).unwrap();
    let mut destination = FPointer::default();
    let guard = source.borrow_mut().unwrap();
    destination.associate(&source).unwrap();
    assert_eq!(destination.get([1]), Err(PointerError::BorrowConflict));
    drop(guard);
    assert_eq!(destination.get([1]).unwrap(), 17);
}
