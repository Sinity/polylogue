use super::*;

/// docs/query.md#units-and-fields lists every designed unit; the registry
/// declares exactly the rows not marked "not built".
#[test]
fn built_units_match_the_query_page() {
    let page = include_str!("../../../../docs/query.md");
    let table = page
        .split("| Unit | Rows |")
        .nth(1)
        .expect("the page has its unit table");
    let mut listed: Vec<&str> = table
        .lines()
        .skip(2)
        .take_while(|line| line.starts_with('|'))
        .filter(|line| {
            !line
                .split('|')
                .nth(2)
                .unwrap()
                .trim()
                .starts_with("not built")
        })
        .flat_map(|line| line.split('|').nth(1).unwrap().split(','))
        .map(|name| name.trim().trim_matches('`'))
        .collect();
    listed.sort_unstable();
    let mut declared: Vec<&str> = UNITS.iter().map(|unit| unit.name).collect();
    declared.sort_unstable();
    assert_eq!(listed, declared);
}
