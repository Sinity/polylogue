//! Keyset pages read against one whole ordered read, over every order shape a
//! page statement takes: a NULL partition in either direction, ties on the
//! value, both directions of the value and of the read, and every page size
//! up to past the row count. The expected order is sorted in Rust, apart from
//! the SQL under test.
use super::*;

#[test]
fn keyset_pages_read_the_whole_order_across_nulls_ties_and_both_directions() {
    use rusqlite::types::Value as Sql;
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE items(id INTEGER PRIMARY KEY, value INTEGER);
         INSERT INTO items VALUES(1,-1),(2,0),(3,0),(4,1),(5,NULL),(6,NULL);",
    )
    .unwrap();
    let source = "SELECT id,value,value IS NULL AS missing FROM items";
    let data = [
        (1, Some(-1)),
        (2, Some(0)),
        (3, Some(0)),
        (4, Some(1)),
        (5, None),
        (6, None),
    ];
    for partition in [false, true] {
        for partition_descending in [false, true] {
            for value_descending in [false, true] {
                for reverse in [false, true] {
                    let mut order = Vec::new();
                    if partition {
                        order.push(OrderKey {
                            column: "missing".into(),
                            descending: partition_descending,
                            partition: true,
                            ..Default::default()
                        });
                    }
                    order.push(OrderKey {
                        column: "value".into(),
                        descending: value_descending,
                        ..Default::default()
                    });
                    order.push(OrderKey {
                        column: "id".into(),
                        not_null: true,
                        ..Default::default()
                    });
                    let mut expected = data.to_vec();
                    expected.sort_by(|a, b| {
                        let mut comparison = std::cmp::Ordering::Equal;
                        if partition {
                            comparison = a.1.is_none().cmp(&b.1.is_none());
                            if partition_descending ^ reverse {
                                comparison = comparison.reverse();
                            }
                        }
                        if comparison.is_eq() {
                            comparison = a.1.cmp(&b.1);
                            if value_descending ^ reverse {
                                comparison = comparison.reverse();
                            }
                        }
                        if comparison.is_eq() {
                            comparison = a.0.cmp(&b.0);
                            if reverse {
                                comparison = comparison.reverse();
                            }
                        }
                        comparison
                    });
                    let expected: Vec<i64> = expected.iter().map(|row| row.0).collect();
                    for limit in 1..=7 {
                        let mut read = Vec::new();
                        let mut cursor: Option<(i64, Option<i64>)> = None;
                        for _ in 0..8 {
                            let after = cursor.map(|(_, value)| partition && value.is_none());
                            let sql = page_of(source, &order, 0, after, reverse, PageColumns::All);
                            let mut parameters = Vec::new();
                            if let Some((id, value)) = cursor {
                                if partition {
                                    parameters.push(Sql::Integer(i64::from(value.is_none())));
                                }
                                parameters.push(value.map_or(Sql::Null, Sql::Integer));
                                parameters.push(Sql::Integer(id));
                            }
                            parameters.push(Sql::Integer(limit));
                            let rows: Vec<(i64, Option<i64>)> = conn
                                .prepare(&sql)
                                .unwrap()
                                .query_map(rusqlite::params_from_iter(parameters), |row| {
                                    Ok((row.get(0)?, row.get(1)?))
                                })
                                .unwrap()
                                .collect::<rusqlite::Result<_>>()
                                .unwrap();
                            if rows.is_empty() {
                                break;
                            }
                            read.extend(rows.iter().map(|row| row.0));
                            cursor = rows.last().copied();
                        }
                        assert_eq!(
                            read, expected,
                            "partition={partition} partition_descending={partition_descending} value_descending={value_descending} reverse={reverse} limit={limit}"
                        );
                    }
                }
            }
        }
    }
}
