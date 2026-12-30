use super::*;

#[test]
fn statements_that_differ_only_in_values_are_one() {
    for (sql, expected) in [
        (
            "SELECT a.k, \"odd name\" FROM a\n  WHERE v = 'it''s' -- why\n AND n>=1.5e-3",
            "SELECT a.k, \"odd name\" FROM a WHERE v=? AND n>=?",
        ),
        (
            "select x'00ff', col1 /* 'one' */ from t2 where k in (?1,?2, 3) and h=0x1e-1",
            "select ?, col1 from t2 where k in(?) and h=?-?",
        ),
        (
            "INSERT INTO t(a,b) VALUES (:a,@b),(?,$c),(1,NULL)",
            "INSERT INTO t(a, b) VALUES(?),(?, NULL)",
        ),
        ("SELECT * FROM t LIMIT 10", "SELECT* FROM t LIMIT ?"),
        (
            "SELECT [café], 雪→'hidden', `x``y` WHERE n IN (:clé, '密', x'1234')",
            "SELECT [café], 雪→?, `x``y` WHERE n IN(?)",
        ),
        (
            "SELECT 'two  words -- here', \"a\"\"--b\" /* skip */ WHERE title = 'a''b'",
            "SELECT ?, \"a\"\"--b\" WHERE title=?",
        ),
        // Text SQLite would refuse ends with it.
        ("SELECT 'zażółć", "SELECT ?"),
    ] {
        assert_eq!(normalized(sql), expected, "{sql}");
        assert_eq!(normalized(&normalized(sql)), expected, "twice: {sql}");
    }
}
