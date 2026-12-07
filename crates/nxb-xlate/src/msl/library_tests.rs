use super::callee_order;

fn bodies(b: &[&str]) -> Vec<String> {
    b.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn callees_come_before_their_callers() {
    let b = bodies(&["fn1();", "x = fn3(a);", "", "fn2(); dm_fn1(b);"]);
    assert_eq!(callee_order(&b), Some(vec![2, 3, 1]));
}

#[test]
fn a_name_with_more_digits_is_another_function() {
    let b = bodies(&["", "fn11(a);", "", "", "", "", "", "", "", "", "", ""]);
    assert_eq!(callee_order(&b).map(|o| o[0]), Some(2));
}

#[test]
fn a_cycle_gives_no_order() {
    assert_eq!(callee_order(&bodies(&["", "fn2();", "fn1();"])), None);
    assert_eq!(callee_order(&bodies(&["", "fn1();"])), None);
}

#[test]
fn no_helpers_give_an_empty_order() {
    assert_eq!(callee_order(&bodies(&["main"])), Some(vec![]));
    assert_eq!(callee_order(&[]), Some(vec![]));
}
