//! Fields compiled by a rule of their own rather than from the field
//! table's SQL: each needs a subquery, a parameter shape, or a check
//! against other conditions. A special field in [`crate::query::fields::FIELDS`]
//! names its rule here, so a field without one cannot be declared.

pub(crate) mod pages;

use super::*;
use crate::places::attribution as places;
use polylogue_model::{
    CallOutcome, LINK_KIND_NAMES, LINK_REASON_NAMES, Reference, query_objects::RunOutcome,
};
use polylogue_query::filter::{
    FieldTest, Filter, SpecialCondition, Test, TimeTest, closed_set_message,
};

/// A special field's compile rule.
pub(crate) type CustomFieldRule =
    fn(&mut Compiler<'_>, &Call<'_, '_, '_>) -> Result<String, QueryError>;

/// One condition on a special field, as its rule receives it.
pub(crate) struct Call<'q, 's, 'l> {
    pub unit: Unit,
    pub name: &'static str,
    /// The value as binding gave it: a special value, or for `since:`,
    /// `until:` and `seen_by:` the time it resolved.
    pub test: &'q Test,
    pub scope: &'s RowContext,
    pub span: Span,
    /// Where the condition stands.
    pub cx: LoweringContext<'l>,
}

impl Call<'_, '_, '_> {
    /// The special field's bound value.
    fn special(&self) -> Option<&SpecialCondition> {
        match self.test {
            Test::Special(special) => Some(special),
            _ => None,
        }
    }

    fn one(&self) -> Option<String> {
        match self.special() {
            Some(SpecialCondition::One { text, .. }) => Some(text.clone()),
            _ => None,
        }
    }

    /// The time a `since:`, `until:` or `seen_by:` condition names.
    fn time(&self, c: &Compiler<'_>) -> Result<Time, QueryError> {
        match self.test {
            Test::Time(TimeTest::Within(at)) => Ok(c.resolved(at)),
            _ => Err(self.need_value()),
        }
    }

    /// The single value, or the refusal naming the field's form.
    fn value(&self) -> Result<String, QueryError> {
        self.one().ok_or_else(|| self.need_value())
    }

    fn need_value(&self) -> QueryError {
        QueryError::Invalid {
            message: format!("{0} takes {0}:VALUE", self.name),
            position: self.span.start,
        }
    }

    fn values(&self) -> Vec<String> {
        self.special()
            .map(SpecialCondition::listed)
            .unwrap_or_default()
    }

    /// `F:unknown` is the field's `missing` test and `F:known` its
    /// complement; `None` for any other value.
    fn presence(&self, missing: impl FnOnce() -> String) -> Option<String> {
        match self.special() {
            Some(SpecialCondition::Unknown) => Some(missing()),
            Some(SpecialCondition::Known) => Some(format!("NOT ({})", missing())),
            _ => None,
        }
    }

    fn bad(&self, value: String, message: String) -> QueryError {
        QueryError::BadValue {
            field: self.name.into(),
            value,
            position: self.span.start,
            message,
        }
    }

    fn s(&self) -> &str {
        &self.scope.a.s
    }

    fn row(&self) -> &str {
        &self.scope.a.row
    }
}

/// `F:VALUE` on a field that takes several values: one of the answers is it.
pub(crate) fn one_of_several(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let answer = fields::answer(x.unit, x.name, &x.scope.a)
        .ok_or_else(|| c.unknown_field(x.name, x.unit, x.span))?;
    if let Some(presence) = x.presence(|| format!("{answer} IS NULL")) {
        return Ok(presence);
    }
    let wanted: Vec<String> = x.values().iter().map(|value| c.text_param(value)).collect();
    if wanted.is_empty() {
        return Err(x.need_value());
    }
    // No answer is unknown, neither the condition nor its opposite.
    Ok(format!(
        "(SELECT CASE WHEN fa.answer IS NOT NULL THEN EXISTS (SELECT 1 FROM json_each(fa.answer) fv WHERE fv.value IN ({})) END FROM (SELECT {answer} AS answer) fa)",
        wanted.join(", ")
    ))
}

/// `physical:true` lifts logical-session folding; false is the default form.
pub(crate) fn physical(_: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    match x.test {
        Test::Bool(true) => Ok("1".into()),
        Test::Bool(false) => Err(x.bad(
            "false".into(),
            "physical:false is the default listing; leave the condition out".into(),
        )),
        _ => Err(x.need_value()),
    }
}

/// `(… OR …)` of the parts, refusing an empty list.
fn any_of(x: &Call<'_, '_, '_>, parts: Vec<String>) -> Result<String, QueryError> {
    if parts.is_empty() {
        return Err(x.need_value());
    }
    Ok(format!("({})", chain(&parts, " OR ")))
}

/// A `similar:` term the selection did not take as its ranking: under OR or
/// NOT, in a stage, a second one, or in a nested selection.
pub(crate) fn near(_: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    Err(similar_misplaced(x.span))
}

pub(super) fn similar_misplaced(span: Span) -> QueryError {
    QueryError::Invalid {
        message:
            "similar: ranks the whole query, so it appears once among the top-level conditions"
                .into(),
        position: span.start,
    }
}

impl Compiler<'_> {
    /// A top-level `since:` or `until:` on sessions also bounds the
    /// messages a measure reads. Conditions joined by AND narrow: the
    /// latest start and the earliest end win. The window rounds as the
    /// condition does, so a measure reads the messages of the sessions it
    /// selects.
    pub(super) fn measure_bound(&mut self, name: &str, t: &Time) {
        match name {
            "since" => {
                let start = time::ceil_ms(t.start());
                self.session_window.0 = Some(self.session_window.0.map_or(start, |s| s.max(start)));
            }
            "until" => {
                let bound = time::ceil_ms(t.until_bound());
                self.session_window.1 = Some(self.session_window.1.map_or(bound, |u| u.min(bound)));
            }
            _ => {}
        }
    }

    /// The similarities of the rows `where_sql` selects from `scope` to the
    /// `similar:` text, using the texts of each row's `unit`. A text's similarity is
    /// looked up for the selected rows' texts, never for the archive's
    /// (docs/search.md: Forms and meaning).
    pub(super) fn similarity(
        &mut self,
        near: &SemanticMatch,
        unit: Unit,
        scope: &RowContext,
        where_sql: &[String],
    ) -> ranking::Similarity {
        let a = &scope.a;
        let base = self.base_from(scope.unit, a);
        let wh = and_all(where_sql);
        let selected = format!("{base} WHERE {wh}");
        let mut near = near.clone();
        if let Some(other) = &self.similar_text {
            near.text_ranked &= other.text_ranked;
        }
        self.similar_text = Some(near);
        if unit == Unit::Annotations {
            let hash = format!("pl_annotation_hash({}.value)", a.row);
            let expression = format!("-pl_similarity({hash})");
            return ranking::Similarity {
                member_score: expression.clone(),
                expression,
                has_vector: format!("coalesce(pl_has_vector({hash}),0)"),
                join: None,
                prefix: None,
            };
        }
        // A message's similarity is its best text's.
        let best = |messages: &str| {
            format!(
                "(SELECT max(pl_similarity(xt.hash)) FROM block xb JOIN text xt ON xt.id = xb.text_id \
                 WHERE xb.message_pk {messages})"
            )
        };
        let holds_vector = |messages: &str| {
            format!(
                "EXISTS (SELECT 1 FROM block xb JOIN text xt ON xt.id = xb.text_id \
                 WHERE xb.message_pk {messages} AND pl_has_vector(xt.hash))"
            )
        };
        let member_messages = match unit {
            Unit::Sessions => format!(
                "IN (SELECT xm.pk FROM message xm WHERE xm.session_pk IN ({}))",
                fields::descendants(&a.s)
            ),
            _ => format!("= {}.pk", a.m),
        };
        let (expression, join, prefix) = match unit {
            Unit::Sessions => {
                // Each selected session's best message across its logical session.
                let sessions = format!("n{}", self.next_number());
                let distinct = format!("SELECT DISTINCT {}.pk AS pk FROM {selected}", a.s);
                // A page takes a session only while its score is above every
                // text left out, so its best text is among those given.
                let showing = fields::sessions_showing("{texts}");
                let prefix = ranking::SimilarPrefix {
                    cte: Some((
                        self.ctes.len(),
                        format!(
                            "{sessions} AS MATERIALIZED (SELECT DISTINCT held.pk AS p, held.s AS s \
                             FROM (SELECT up.pk AS pk, max(pl_similarity(xt.hash)) AS s \
                             FROM ({showing}) up JOIN text xt ON xt.id = up.text_id GROUP BY up.pk) held \
                             CROSS JOIN {base} WHERE {}.pk = held.pk AND {wh})",
                            a.s
                        ),
                    )),
                    selected_texts: format!(
                        "SELECT DISTINCT held.text_id FROM ({showing}) held \
                         CROSS JOIN {base} WHERE {}.pk = held.pk AND {wh}",
                        a.s
                    ),
                    // One session shows the texts of all its messages.
                    selected: format!(
                        "SELECT 1 FROM ({distinct}) xs CROSS JOIN message sm WHERE sm.session_pk IN ({})",
                        fields::descendants("xs")
                    ),
                    holds: format!("{}.pk IN (SELECT p FROM {sessions})", a.s),
                };
                self.ctes.push(format!(
                    "{sessions} AS MATERIALIZED (SELECT xs.pk AS p, {} AS s FROM ({distinct}) xs)",
                    best(&format!(
                        "IN (SELECT xm.pk FROM message xm WHERE xm.session_pk IN ({}))",
                        fields::descendants("xs")
                    )),
                ));
                (
                    "-near_s.s".to_owned(),
                    Some(format!(
                        "LEFT JOIN {sessions} near_s ON near_s.p = {}.pk",
                        a.s
                    )),
                    Some(prefix),
                )
            }
            Unit::Messages => {
                let messages = format!("n{}", self.next_number());
                let cte = |selected: &str| {
                    format!(
                        "{messages} AS MATERIALIZED (SELECT xs.pk AS m, {} AS s \
                         FROM (SELECT DISTINCT {}.pk AS pk FROM {selected}) xs)",
                        best("= xs.pk"),
                        a.m
                    )
                };
                // Read from the texts: their blocks, then the selected
                // messages holding them, never the other way round.
                let holding = format!(
                    "json_each({{texts}}) ht CROSS JOIN block hb ON hb.text_id = ht.value \
                     CROSS JOIN {base} WHERE {}.pk = hb.message_pk AND {wh}",
                    a.m
                );
                let prefix = ranking::SimilarPrefix {
                    cte: Some((self.ctes.len(), cte(&holding))),
                    selected_texts: format!("SELECT DISTINCT hb.text_id FROM {holding}"),
                    selected: format!("SELECT 1 FROM {selected}"),
                    holds: format!("{}.pk IN (SELECT m FROM {messages})", a.m),
                };
                self.ctes.push(cte(&selected));
                (
                    "-near_m.s".to_owned(),
                    Some(format!(
                        "LEFT JOIN {messages} near_m ON near_m.m = {}.pk",
                        a.m
                    )),
                    Some(prefix),
                )
            }
            _ => unreachable!("near units are checked when requested"),
        };
        ranking::Similarity {
            expression,
            join,
            member_score: format!("-{}", best(&member_messages)),
            has_vector: holds_vector(&member_messages),
            prefix,
        }
    }
}

pub(crate) fn output(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    words_in(c, x, Index::Output)
}

pub(crate) fn thinking(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    words_in(c, x, Index::Thinking)
}

fn words_in(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
    index: Index,
) -> Result<String, QueryError> {
    let text = x.value()?;
    let quoted = matches!(
        x.special(),
        Some(SpecialCondition::One { quoted: true, .. })
    );
    c.text(&[(text, quoted, x.span)], x.scope, index, x.cx)
}

pub(crate) fn since(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    if matches!(x.special(), Some(SpecialCondition::SinceSeen)) {
        return since_seen(c, x);
    }
    let t = x.time(c)?;
    if x.cx.answer().is_some() && x.unit == Unit::Sessions {
        c.measure_bound("since", &t);
    }
    if let Some(stored) = fields::time_window(x.unit, true, &x.scope.a) {
        if x.unit != Unit::ToolCalls {
            return Ok(c.time_test(
                &stored,
                time::TimePredicate::Overlap {
                    since: Some(t.start()),
                    until: None,
                },
                x.cx.requires_match(),
            ));
        }
        // An answered call ends with its result: it overlaps the window
        // when its result message's period does. A call without a result
        // has no known end: it overlaps when it began inside the window,
        // and otherwise may or may not have. Where only matches count, the
        // answered calls are read from the result messages in the window,
        // a range of message_period, joined back by tool_call_result (a
        // CROSS JOIN, so the window's messages lead rather than every
        // answered call in the archive).
        let call = &x.scope.a.t;
        let start = time::ceil_ms(t.start());
        let result = Aliases {
            m: format!("{call}_rm"),
            ..x.scope.a.clone()
        };
        let reported =
            fields::stored_time(Unit::Messages, "at", &result).expect("messages store their time");
        let window = time::TimePredicate::Overlap {
            since: Some(t.start()),
            until: None,
        };
        let rm = &result.m;
        let answered = if x.cx.requires_match() {
            let reached = c.time_test(&reported, window, true);
            format!(
                "{call}.pk IN (SELECT {call}_rc.pk FROM message {rm} \
                 CROSS JOIN tool_call {call}_rc ON {call}_rc.result_message_id={rm}.id AND {call}_rc.session_pk={rm}.session_pk \
                 WHERE {reached})"
            )
        } else {
            let reached = c.time_test(&reported, window, false);
            format!(
                "(SELECT {reached} FROM message {rm} WHERE {rm}.session_pk={call}.session_pk AND {rm}.id={call}.result_message_id)"
            )
        };
        return Ok(if x.cx.requires_match() {
            format!(
                "(({call}.result_message_id IS NOT NULL AND {answered}) \
                 OR (({call}.result_message_id IS NULL) = 1 AND {call}.at >= {start}))"
            )
        } else {
            format!(
                "(CASE WHEN {call}.result_message_id IS NOT NULL THEN {answered} \
                 WHEN {call}.at >= {start} THEN 1 END)"
            )
        });
    }
    let at = main_time(c, x)?;
    Ok(format!("{at} >= {}", t.start_ms()))
}

pub(crate) fn until(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let t = x.time(c)?;
    if x.cx.answer().is_some() && x.unit == Unit::Sessions {
        c.measure_bound("until", &t);
    }
    if let Some(stored) = fields::time_window(x.unit, false, &x.scope.a) {
        return Ok(c.time_test(
            &stored,
            time::TimePredicate::Overlap {
                since: None,
                until: Some(t.until_bound()),
            },
            x.cx.requires_match(),
        ));
    }
    let at = main_time(c, x)?;
    Ok(format!("{at} < {}", time::ceil_ms(t.until_bound())))
}

/// The unit's main time, which `since:` and `until:` compare.
fn main_time(c: &Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    polylogue_query::units::spec(x.unit)
        .main_time
        .and_then(|name| declared(x, name))
        .ok_or_else(|| c.unknown_field(x.name, x.unit, x.span))
}

/// The value the row's unit declares for `field`.
fn declared(x: &Call<'_, '_, '_>, field: &str) -> Option<String> {
    let id = fields::lookup(x.unit, field)?;
    fields::rule(id).expr(&x.scope.a, 0)
}

impl Compiler<'_> {
    /// The cutoff of an annotation selection's top-level `seen_by:`: its
    /// rows' standing (`current`, `withdrawn`) is read as of then too, the
    /// one interpretation its membership has.
    pub(super) fn seen_by_cutoff(
        &self,
        selection: &polylogue_query::selection::Selection,
    ) -> Result<Option<i64>, QueryError> {
        fn top<'f>(filter: &'f Filter, out: &mut Vec<&'f Filter>) {
            query_language::depth::deeper(|| match filter {
                Filter::All(all) => all.iter().for_each(|f| top(f, out)),
                other => out.push(other),
            })
        }
        if selection.unit != Unit::Annotations {
            return Ok(None);
        }
        let mut conjuncts = vec![];
        if let Some(filter) = &selection.filter {
            top(filter, &mut conjuncts);
        }
        for filter in conjuncts {
            if let Filter::Field(FieldTest {
                field,
                test: Test::Time(TimeTest::Within(at)),
                ..
            }) = filter
                && field.declaration().name == "seen_by"
            {
                return Ok(Some(self.resolved(at).end_ms()?));
            }
        }
        Ok(None)
    }
}

/// `seen_by:T`: what Polylogue had seen by T, read with today's
/// parsers and prices. Rows count when their bytes were first
/// seen by then; notes as each family stood then.
pub(crate) fn seen_by(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let end = x.time(c)?.end_ms()?;
    let a = &x.scope.a;
    let cutoff = match x.unit {
        Unit::Messages | Unit::Blocks | Unit::Attachments | Unit::ToolCalls => {
            format!("{} < {end}", fields::first_seen_of(&a.m))
        }
        Unit::Events | Unit::Pastes => format!("{} < {end}", fields::event_first_seen(a)),
        Unit::Annotations => {
            if !c.annotation_cutoffs.contains(&end) {
                c.annotation_cutoffs.push(end);
            }
            format!(
                "EXISTS(SELECT 1 FROM temp.annotation_history ah WHERE ah.cutoff={end} AND ah.id={r}.id AND ah.root={r}.root AND ah.state='current')",
                r = x.row()
            )
        }
        // A session's counts, cost, times and title as they stood then
        // would each need recomputing from those rows; the rows of that
        // time answer the query instead.
        other => {
            return Err(QueryError::Invalid {
                message: format!(
                    "seen_by asks for rows as Polylogue had them; figures of {} are not recomputed \
                     as they stood then: ask for the session's messages, tool calls or notes \
                     (`messages where session:ID seen_by:…`)",
                    other.name()
                ),
                position: x.span.start,
            });
        }
    };
    let note = "seen_by: the rows Polylogue had by then, read with today's parsers and prices";
    if !c.notes.iter().any(|n| n == note) {
        c.notes.push(note.into());
    }
    Ok(cutoff)
}

pub(crate) fn changes_after(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let position = x
        .one()
        .and_then(|text| polylogue_model::FeedPosition::parse(&text));
    let Some(position) = position else {
        return Err(QueryError::Invalid {
            message: "after: takes a query read_position.cursor or a completed feed position"
                .into(),
            position: x.span.start,
        });
    };
    // A restore can reuse any authored number. Without a matching
    // identity the caller needs every surviving reference.
    let authored = if let Some(identity) = &position.authored_identity {
        let identity = c.text_param(identity);
        format!(
            "COALESCE((SELECT commit_number FROM authored.commit_identity WHERE commit_number={} AND hex(identity)={identity}),0)",
            position.read.authored
        )
    } else {
        "0".into()
    };
    let position = position.read;
    let instance = c.text_param(&position.index_instance);
    Ok(format!(
        "(({r}.kind IN ('annotation', 'delivery') AND {r}.seq > {authored}) \
         OR ({r}.kind = 'session' AND (SELECT value FROM main.meta WHERE key='index_instance') <> {instance}) \
         OR ((SELECT value FROM main.meta WHERE key='index_instance') = {instance} AND (({r}.kind = 'removed' AND {r}.seq > {index}) \
         OR ({r}.kind = 'session' AND ({r}.changed > {index} OR {r}.live_changed > {index} OR {r}.summary_changed > {index})))))",
        r = x.row(),
        index = position.index,
    ))
}

/// `repo:`: a repository the session recorded or worked in, or the call
/// worked on.
pub(crate) fn repo(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    placed(c, x, "repo", "recorded")
}

/// `project:`: a project the session worked in, or the call worked on.
pub(crate) fn project(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    placed(c, x, "project", "worked")
}

/// A condition on what sessions or tool calls worked on. It is unknown
/// where nothing says what a directory was, so neither it nor its NOT
/// matches there.
fn placed(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
    of: &'static str,
    population: &str,
) -> Result<String, QueryError> {
    let a = &x.scope.a;
    let s = x.s();
    let of_sessions = x.unit == Unit::Sessions;
    let known = format!(
        "{s}.pk IN (SELECT pk FROM ({}))",
        places::sessions_and(of, population)
    );
    if let Some(presence) = x.presence(|| {
        if of_sessions {
            format!("NOT {known}")
        } else {
            format!("({} IS NULL)", places::call(&a.t, &a.m, s, of))
        }
    }) {
        return Ok(presence);
    }
    let mut parts = vec![];
    for (of, value) in place_values(c, x, of)? {
        if value == "here" {
            parts.push(here(c, x, false)?);
            continue;
        }
        let p = c.text_param(&value);
        let sessions =
            |population| format!("{s}.pk IN ({})", places::sessions_named(of, population, &p));
        // At the top of a selection unknown and false are both left out, so
        // the sessions named are enough, and can drive the read.
        parts.push(match (of_sessions, x.cx.is_answer()) {
            (true, true) => sessions(population),
            (true, false) => format!(
                "CASE WHEN {} THEN 1 WHEN {known} THEN 0 END",
                sessions(population)
            ),
            (false, answer) => {
                let named = places::call_named(&a.t, &a.m, s, of, &p);
                if answer {
                    format!("({} AND {named})", sessions("named"))
                } else {
                    named
                }
            }
        });
    }
    any_of(x, parts)
}

/// The values of a condition on places, each with what it names. `here` is
/// the caller's repository, or without one the directories it is in;
/// `repo:here` on sessions stays `here`, which their recorded directories
/// answer too.
fn place_values(
    c: &Compiler<'_>,
    x: &Call<'_, '_, '_>,
    of: &'static str,
) -> Result<Vec<(&'static str, String)>, QueryError> {
    let mut values = Vec::new();
    for value in x.values() {
        if !value.eq_ignore_ascii_case("here") {
            let path = value.starts_with('/');
            values.push((of, if path { value } else { value.to_lowercase() }));
        } else if of == "repo" && x.unit == Unit::Sessions {
            values.push((of, "here".into()));
        } else {
            let scope = here_scope(c, x)?;
            if scope.repositories.is_empty() {
                values.extend(scope.paths.into_iter().map(|path| ("project", path)));
            } else {
                values.extend(scope.repositories.into_iter().map(|key| ("key", key)));
            }
        }
    }
    Ok(values)
}

/// `worked_in:`: the project a model response worked on.
pub(crate) fn worked_in(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let (m, s) = (&x.scope.a.m, x.s());
    if let Some(presence) = x.presence(|| format!("({} IS NULL)", places::response(m, s))) {
        return Ok(presence);
    }
    let mut parts = vec![];
    for (of, value) in place_values(c, x, "project")? {
        let p = c.text_param(&value);
        parts.push(places::response_named(m, s, of, &p));
    }
    any_of(x, parts)
}

/// `started_in:`: the project the session's tree started in.
pub(crate) fn started_in(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let s = x.s();
    if let Some(presence) = x.presence(|| format!("({} IS NULL)", places::started_in(s))) {
        return Ok(presence);
    }
    let mut parts = vec![];
    for (of, value) in place_values(c, x, "project")? {
        let p = c.text_param(&value);
        parts.push(places::started_in_named(s, of, &p));
    }
    any_of(x, parts)
}

pub(crate) fn live(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let mut states = vec![];
    for v in x.values() {
        let v = v.to_ascii_lowercase();
        if !fields::LIVE_STATES.contains(&v.as_str()) {
            let message = format!("live is one of {}", fields::LIVE_STATES.join(", "));
            return Err(x.bad(v, message));
        }
        states.push(format!("'{v}'"));
    }
    if states.is_empty() {
        return Err(x.need_value());
    }
    Ok(format!(
        "{} IN ({})",
        fields::live_state(x.s(), c.opts.clock.now.as_millisecond()),
        states.join(", ")
    ))
}

pub(crate) fn waiting(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let state = fields::live_state(x.s(), c.opts.clock.now.as_millisecond());
    let waiting = live_flag(x, format!("({state} = 'waiting')"))?;
    // A rule asks this after every commit: only sessions that can wait are
    // read, not every session's live facts.
    Ok(if x.value()?.eq_ignore_ascii_case("true") {
        let can_wait = crate::session_sql::can_wait(c.opts.clock.now.as_millisecond());
        format!("({}.id IN ({can_wait}) AND {waiting})", x.s())
    } else {
        waiting
    })
}

pub(crate) fn running(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    live_flag(x, fields::running(x.s(), c.opts.clock.now.as_millisecond()))
}

fn live_flag(x: &Call<'_, '_, '_>, predicate: String) -> Result<String, QueryError> {
    let v = x.value()?;
    match v.to_ascii_lowercase().as_str() {
        "true" | "yes" | "1" => Ok(predicate),
        "false" | "no" | "0" => Ok(format!("NOT ({predicate})")),
        _ => Err(x.bad(v, format!("{} is true or false", x.name))),
    }
}

/// A commit ID or the first seven or more digits of one, in lower case.
fn commit_prefix(x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let v = x.value()?;
    if v.len() < 7 || !v.chars().all(|ch| ch.is_ascii_hexdigit()) {
        return Err(x.bad(
            v,
            format!("{} takes a hash prefix of at least 7 hex digits", x.name),
        ));
    }
    Ok(v.to_lowercase())
}

/// The calls of the row's session during which the commit appeared. Hook
/// lines hold full IDs, so the prefix is a range of the index.
pub(crate) fn head_commit(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let v = commit_prefix(x)?;
    let from = c.text_param(&v);
    let to = c.text_param(&format!("{v}g"));
    // Invert hook_rows_of: start from the matching log entries and carry
    // each call ID down spawn edges only. Intermediate sessions need not
    // have a transcript. UNION deduplicates paths and terminates on cycles.
    Ok(format!(
        "{t}.pk IN (WITH RECURSIVE observed(session_id, call_id) AS (\
            SELECT owner.id, h.call_id FROM live_head_move h JOIN session owner ON owner.pk=h.session_pk \
            WHERE h.after_id >= {from} AND h.after_id < {to} AND h.creates \
            UNION SELECT l.child_id, o.call_id FROM observed o JOIN session_link l \
            ON l.parent_id=o.session_id AND l.kind='spawn') \
         SELECT tc.pk FROM observed o CROSS JOIN session s ON s.id=o.session_id \
         CROSS JOIN tool_call tc ON tc.session_pk=s.pk AND tc.call_id=o.call_id)",
        t = x.scope.a.t
    ))
}

pub(crate) fn commit(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let v = commit_prefix(x)?;
    let p = c.text_param(&format!("{v}%"));
    let q = c.text_param(&v);
    // A hash is stored as the command printed it, often short: either may
    // be a prefix of the other.
    Ok(format!(
        "EXISTS (SELECT 1 FROM commit_link cl WHERE cl.session_pk = {}.pk \
         AND (cl.commit_hash LIKE {p} OR {q} LIKE cl.commit_hash || '%'))",
        x.s()
    ))
}

/// A pull request as `N`, `owner/name#N` or its GitHub URL: the repository
/// when named, and the number.
pub(super) fn parse_forge_ref(v: &str, kind: &str) -> Option<(Option<String>, i64)> {
    if let Ok(n) = v.parse::<i64>() {
        return Some((None, n));
    }
    // https://github.com/owner/name/pull/42, with any path, query or fragment after the number
    if let Some((_, rest)) = v.split_once("github.com/") {
        let path = rest.split(['?', '#']).next().unwrap_or(rest);
        let parts: Vec<&str> = path.split('/').collect();
        if parts.len() >= 4 && parts[2] == kind {
            return Some((
                Some(format!("{}/{}", parts[0], parts[1])),
                parts[3].parse().ok()?,
            ));
        }
        return None;
    }
    let (repo, n) = v.rsplit_once('#')?;
    Some((Some(repo.to_owned()), n.parse().ok()?))
}

pub(crate) fn pr(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    forge_link(c, x, "pull", "pull_request_link", "pr")
}

pub(crate) fn issue(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    forge_link(c, x, "issues", "issue_link", "issue")
}

fn forge_link(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
    kind: &str,
    table: &str,
    field: &str,
) -> Result<String, QueryError> {
    let v = x.value()?;
    let Some((repo, number)) = parse_forge_ref(&v, kind) else {
        return Err(x.bad(
            v,
            format!("{field} takes a number, owner/name#N, or a GitHub {kind} URL"),
        ));
    };
    let s = x.s();
    let n = c.bind(SqlValue::Int(number));
    Ok(match repo {
        Some(repo) => {
            let p = c.text_param(&repo.to_lowercase());
            format!(
                "EXISTS (SELECT 1 FROM {table} pl WHERE pl.session_pk = {s}.pk AND pl.number = {n} AND pl_lower(pl.repo) = {p})"
            )
        }
        None => format!(
            "EXISTS (SELECT 1 FROM {table} pl WHERE pl.session_pk = {s}.pk AND pl.number = {n})"
        ),
    })
}

pub(crate) fn cwd(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let s = x.s();
    let mut parts = vec![];
    for v in x.values() {
        if v.eq_ignore_ascii_case("here") {
            parts.push(here(c, x, true)?);
            continue;
        }
        // A key range over every directory the session recorded, its last
        // one included.
        let range = c.directory_range("session_directory.cwd", &v);
        parts.push(format!(
            "{s}.pk IN (SELECT session_directory.session_pk FROM session_directory WHERE {range})"
        ));
    }
    any_of(x, parts)
}

pub(crate) fn model(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let s = x.s();
    if let Some(presence) = x.presence(|| {
        format!(
            "NOT EXISTS (SELECT 1 FROM message x WHERE x.session_pk = {s}.pk AND x.model IS NOT NULL)"
        )
    }) {
        return Ok(presence);
    }
    let vs: Vec<String> = x
        .values()
        .iter()
        .map(|v| c.text_param(&v.to_lowercase()))
        .collect();
    if vs.is_empty() {
        return Err(x.need_value());
    }
    // Unknown when no message records a model, so neither the condition
    // nor its NOT matches (three-valued).
    Ok(format!(
        "CASE WHEN EXISTS (SELECT 1 FROM message x WHERE x.session_pk = {s}.pk AND x.model IS NOT NULL) \
         THEN EXISTS (SELECT 1 FROM message x WHERE x.session_pk = {s}.pk AND pl_lower(x.model) IN ({})) END",
        vs.join(", ")
    ))
}

/// `outcome:` compares the stored column through `NULLIF(outcome,
/// 'unknown')`, the expression `tool_call_action` indexes, so a stored
/// `unknown` stays unknown (neither the condition nor its NOT matches).
/// Only `pending`, a stored `unknown` call the session's live state names
/// open, is decided beside it.
pub(crate) fn tool_call_outcome(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let a = &x.scope.a;
    let t = &a.t;
    let pending = a.expand(fields::OPEN_CALL);
    let unknown = format!("({t}.outcome = 'unknown' AND NOT {pending})");
    let def = fields::FieldId::ToolCallsOutcome.declaration();
    let (values, mut with_unknown) = match x.test {
        Test::Unknown => return Ok(unknown),
        Test::Known => return Ok(format!("NOT {unknown}")),
        Test::OneOf { values, unknown } => (values.clone(), *unknown),
        Test::TextCompare(Op::Eq, value) => (vec![value.clone()], false),
        Test::TextCompare(Op::Ne, value) => {
            let equal = Test::TextCompare(Op::Eq, value.clone());
            let equal = Call { test: &equal, ..*x };
            return Ok(format!("NOT {}", tool_call_outcome(c, &equal)?));
        }
        test => {
            return c.typed(
                fields::FieldId::ToolCallsOutcome,
                &fields::call_outcome(a),
                test,
            );
        }
    };
    let mut listed = vec![];
    let mut with_pending = false;
    for value in &values {
        match CallOutcome::NAMES
            .iter()
            .find(|name| name.eq_ignore_ascii_case(value))
            .copied()
        {
            Some("unknown") => with_unknown = true,
            Some(name) => {
                with_pending |= name == "pending";
                listed.push(format!("'{name}'"));
            }
            None => return Err(x.bad(value.clone(), closed_set_message(def, value))),
        }
    }
    // `pending` is never stored, so listing it leaves a stored `unknown`
    // unknown; the open call itself matches through the live state.
    let stored = (!listed.is_empty()).then(|| {
        let known = format!("NULLIF({t}.outcome, 'unknown') IN ({})", listed.join(", "));
        if with_pending {
            format!("({known} OR {pending})")
        } else {
            format!("({known} AND NOT {pending})")
        }
    });
    match (stored, with_unknown) {
        (Some(stored), false) => Ok(stored),
        (Some(stored), true) => Ok(format!("({stored} OR {unknown})")),
        (None, true) => Ok(unknown),
        (None, false) => Err(x.need_value()),
    }
}

pub(crate) fn tag(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let s = x.s();
    let mut parts = vec![];
    for v in x.values() {
        let p = c.text_param(&v.to_lowercase());
        parts.push(format!(
            "EXISTS (SELECT 1 FROM authored.annotation tn JOIN authored.annotation_link tt ON tt.annotation = tn.id AND tt.role = 'about' \
             WHERE tn.kind = 'tag' AND tt.ref = 'session:' || {s}.id AND {} \
             AND ((tn.key IS NULL AND pl_lower(json_extract(tn.value,'$.value')) = {p}) \
               OR pl_lower(tn.key) || ':' || pl_lower(json_extract(tn.value,'$.value')) = {p} \
               OR (json_extract(tn.value,'$.value') IS NULL AND pl_lower(tn.key) = {p})))",
            fields::current_annotation("tn")
        ));
    }
    any_of(x, parts)
}

pub(crate) fn has(_: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let (table, alias) = if x.unit == Unit::Sessions {
        (&fields::SESSION_HAS[..], x.s())
    } else {
        (&fields::MESSAGE_HAS[..], x.scope.a.m.as_str())
    };
    let mut parts = vec![];
    for v in x.values() {
        let Some(has) = table.iter().find(|h| h.name.eq_ignore_ascii_case(&v)) else {
            let names: Vec<&str> = table.iter().map(|h| h.name).collect();
            let message = format!(
                "has on {} is one of {}; not {v:?}",
                x.unit.name(),
                names.join(", ")
            );
            return Err(x.bad(v, message));
        };
        parts.push((has.sql)(alias));
    }
    any_of(x, parts)
}

pub(crate) fn parent(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let s = x.s();
    let v = x.value()?;
    if v.eq_ignore_ascii_case("missing") {
        return Ok(format!(
            "EXISTS (SELECT 1 FROM session_link l WHERE l.child_id = {s}.id AND NOT EXISTS (SELECT 1 FROM session lp WHERE lp.id = l.parent_id))"
        ));
    }
    let reference = c.session_reference("l.parent_id", "id", &v, false);
    Ok(format!(
        "EXISTS (SELECT 1 FROM session_link l WHERE l.child_id = {s}.id AND {reference})"
    ))
}

pub(crate) fn root(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let root = crate::lineage::lineage_column_sql(&format!("{}.pk", x.s()), "root");
    if let Some(presence) = x.presence(|| format!("{root} IS NULL")) {
        return Ok(presence);
    }
    Ok(c.session_reference(&root, "id", &x.value()?, false))
}

pub(crate) fn link(_: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let s = x.s();
    let mut parts = vec![];
    for v in x.values() {
        let v = v.to_ascii_lowercase();
        let column = if LINK_KIND_NAMES.contains(&v.as_str()) {
            "kind"
        } else if LINK_REASON_NAMES.contains(&v.as_str()) {
            "reason"
        } else {
            let message = format!(
                "link is one of {}, or the reason it was made: {}; not {v:?}",
                LINK_KIND_NAMES.join(", "),
                LINK_REASON_NAMES.join(", ")
            );
            return Err(x.bad(v, message));
        };
        parts.push(format!(
            "EXISTS (SELECT 1 FROM session_link l WHERE l.child_id = {s}.id AND l.{column} = '{v}')"
        ));
    }
    any_of(x, parts)
}

pub(crate) fn continues(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let reference = c.session_reference("l.parent_id", "id", &x.value()?, false);
    Ok(format!(
        "EXISTS (SELECT 1 FROM session_link l WHERE l.child_id = {}.id AND l.kind IN ('fork','continuation','resume') AND {reference})",
        x.s()
    ))
}

pub(crate) fn continued_by(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let reference = c.session_reference("lc.id", "id", &x.value()?, false);
    Ok(format!(
        "EXISTS (SELECT 1 FROM session_link l JOIN session lc ON lc.id = l.child_id WHERE l.parent_id = {}.id \
         AND l.kind IN ('fork','continuation','resume') AND {reference})",
        x.s()
    ))
}

pub(crate) fn connected(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let reference = c.session_reference("rs.id", "id", &x.value()?, false);
    Ok(format!(
        "{}.id IN (WITH RECURSIVE comp(id) AS (SELECT rs.id FROM session rs WHERE {reference} \
         UNION SELECT CASE WHEN l.parent_id = comp.id THEN lc.id ELSE l.parent_id END \
         FROM session_link l JOIN session lc ON lc.id = l.child_id JOIN comp ON comp.id = l.parent_id OR comp.id = lc.id) \
         SELECT id FROM comp)",
        x.s()
    ))
}

/// `family:X`: X's parents in the session tree and their other children,
/// never X itself. Reference links (a mention) are not part of the tree.
pub(crate) fn family(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let s = x.s();
    let value = x.value()?;
    // From a subagent, `family:self` is the query this field answers.
    let reference = if value == "self" {
        let me = c
            .opts
            .self_session
            .clone()
            .ok_or_else(|| QueryError::NotFound {
                message: "`self` names the calling session, and this caller is not one".into(),
            })?;
        format!("l.child_id = {}", c.text_param(&me))
    } else {
        c.session_reference("l.child_id", "id", &value, false)
    };
    Ok(format!(
        "EXISTS (SELECT 1 FROM session_link l WHERE l.kind <> 'reference' AND {reference} \
         AND ({s}.id = l.parent_id OR ({s}.id <> l.child_id AND EXISTS (SELECT 1 FROM session_link m \
         WHERE m.kind <> 'reference' AND m.parent_id = l.parent_id AND m.child_id = {s}.id))))"
    ))
}

/// `path:`, `tool:` and `action:` on sessions: the session made such a tool
/// call.
pub(crate) fn session_tool_call(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let inner = RowContext {
        unit: Unit::ToolCalls,
        a: Aliases {
            t: "tq".into(),
            ..x.scope.a.clone()
        },
    };
    let Some(SpecialCondition::ToolCalls(filter)) = x.special() else {
        return Err(x.need_value());
    };
    let cond = c.lower(filter, &inner, x.cx.inner())?;
    Ok(format!(
        "EXISTS (SELECT 1 FROM tool_call tq WHERE tq.session_pk = {}.pk AND {cond})",
        x.s()
    ))
}

/// The keys of the calls whose command or path may hold one of `values`, as
/// the trigram index names them, or `None` when a value has no sequence of
/// three characters. The caller tests the text itself.
pub(super) fn calls_holding<V: AsRef<str>>(c: &mut Compiler<'_>, values: &[V]) -> Option<String> {
    // One MATCH emits a rowid once, even if several alternatives match.
    // FTS5 flattens adjacent ORs and ANDs. Balance the input to keep the
    // parser stack shallow as well. Limit the optional expansion to one
    // MiB, falling back to exact comparisons for oversized expressions.
    let mut budget = 1024 * 1024_usize;
    let mut alternatives = Vec::new();
    for value in values {
        let term = crate::search::holds_every_sequence(value.as_ref())?;
        // Reserve space for OR and grouping parentheses.
        budget = budget.checked_sub(term.len() + 8)?;
        alternatives.push(term);
    }
    let sequences = c.text_param(&chain(&alternatives, " OR "));
    Some(format!(
        "SELECT rowid FROM tool_call_trigram WHERE tool_call_trigram MATCH {sequences}"
    ))
}

/// `command:` and `path:` on tool calls: a substring, whatever the case of
/// its letters. From three characters the trigram index names the calls
/// that hold every three-character sequence of the value, in either field
/// and anywhere in it; the field's own text is then tested against the
/// value. Under a `since:`/`until:` window only the field's text is tested.
pub(crate) fn tool_call_text(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let t = &x.scope.a.t;
    let name = x.name;
    if let Some(presence) = x.presence(|| format!("{t}.{name} IS NULL")) {
        return Ok(presence);
    }
    // Under a time window the window's calls are few: testing them
    // directly reads them alone, where the trigram list would be built
    // for every call in the archive's history.
    let values = x.values();
    let named = if c.time_windowed {
        None
    } else {
        calls_holding(c, &values)
    };
    let mut exact = vec![];
    for v in values {
        // The postings only narrow the candidates. Compare the same
        // lowercased text even for a short or NUL-containing needle.
        let lowered = c.text_param(&v.to_lowercase());
        exact.push(format!("pl_contains_lower({t}.{name}, {lowered})"));
    }
    let exact = any_of(x, exact)?;
    let Some(named) = named else {
        return Ok(exact);
    };
    if let ranking::FilterSite::Answer(top) = x.cx.site {
        // Only a top-level conjunct may narrow the whole selection.
        top.call_postings.borrow_mut().push(named);
        return Ok(exact);
    }
    // A missing field stays unknown under NOT.
    Ok(format!(
        "(CASE WHEN {t}.{name} IS NOT NULL THEN {t}.pk IN ({named}) AND {exact} END)"
    ))
}

pub(crate) fn input(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let p = c.text_param(&x.value()?);
    Ok(format!(
        "instr(pl_key(json_extract({}, '$.input')), pl_key({p})) > 0",
        crate::content::sql_for(crate::content::BODY_SQL, &x.scope.a.cb)
    ))
}

pub(crate) fn mcp_server(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let vs: Vec<String> = x
        .values()
        .iter()
        .map(|v| c.text_param(&v.to_lowercase()))
        .collect();
    if vs.is_empty() {
        return Err(x.need_value());
    }
    let name = crate::query::fields::mcp_server_name(&format!("{}.tool", x.scope.a.t));
    Ok(format!(
        "coalesce(pl_lower({name}) IN ({}), 0)",
        vs.join(", ")
    ))
}

pub(crate) fn spawned_child(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let reference = c.session_reference("lcs.id", "id", &x.value()?, false);
    let a = &x.scope.a;
    Ok(format!(
        "EXISTS (SELECT 1 FROM session_link lc JOIN session lcs ON lcs.id = lc.child_id WHERE lc.kind = 'spawn' \
         AND lc.parent_id = {s}.id AND lc.spawning_call = {t}.call_id \
         AND {reference})",
        s = a.s,
        t = a.t,
    ))
}

pub(crate) fn adjacent_call(
    _: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    Err(QueryError::Invalid {
        message: format!(
            "{0} names a relation; filter on {0}.<field>, such as {0}.action:shell",
            x.name
        ),
        position: x.span.start,
    })
}

/// The session the field's declared value names.
pub(crate) fn session_id(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let id = declared(x, x.name).expect("a session reference declares its value");
    Ok(c.session_reference(&id, "id", &x.value()?, false))
}

/// A note about the reference; a bare session ID is a `session:` reference.
pub(crate) fn annotation_about(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let input = x.value()?;
    let reference =
        polylogue_model::Reference::parse(&input).map_err(|error| QueryError::Invalid {
            message: error.to_string(),
            position: x.span.start,
        })?;
    let p = stored_form(c, &reference);
    Ok(format!(
        "EXISTS(SELECT 1 FROM authored.annotation_link nt WHERE nt.annotation={r}.id AND nt.role='about' AND nt.ref={p})",
        r = x.row()
    ))
}

/// `reference` in SQL as a link stores it: a study by its root and a saved
/// result by its ID, since a link outlives their names.
fn stored_form(c: &mut Compiler<'_>, reference: &polylogue_model::Reference) -> String {
    let text = c.text_param(&reference.to_string());
    match reference {
        polylogue_model::Reference::Study(study) => {
            let name = c.text_param(&study.root);
            format!(
                "coalesce((SELECT pl_reference('study',st.root) FROM authored.annotation st \
                 JOIN authored.revision_standing sts ON sts.kind='annotation' AND sts.id=st.id AND sts.state='current' \
                 WHERE st.kind='study' AND st.key={name} LIMIT 1),{text})"
            )
        }
        polylogue_model::Reference::Result { id, row: None } => {
            let name = c.text_param(id);
            format!(
                "coalesce((SELECT 'result:'||kept.id FROM authored.saved_result kept \
                 WHERE kept.name={name} ORDER BY kept.ran_at DESC,kept.id DESC LIMIT 1),{text})"
            )
        }
        _ => text,
    }
}

/// The value's reference, and [`stored_form`] of it.
fn stored_reference(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<(polylogue_model::Reference, String), QueryError> {
    let input = x.value()?;
    let reference = polylogue_model::Reference::parse(&input)
        .map_err(|error| x.bad(input.clone(), error.to_string()))?;
    let stored = stored_form(c, &reference);
    Ok((reference, stored))
}

/// `scope:study:NAME`: the record belongs to the study, or to any other
/// scope named the same way.
pub(crate) fn scope(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let (_, target) = stored_reference(c, x)?;
    Ok(format!(
        "EXISTS(SELECT 1 FROM authored.annotation_link sc WHERE sc.annotation={}.id AND sc.role='scope' AND sc.ref={target})",
        x.row()
    ))
}

pub(crate) fn rests_on(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let (reference, target) = stored_reference(c, x)?;
    let names = match &reference {
        polylogue_model::Reference::Annotation(root) if root.revision.is_none() => {
            crate::session_sql::names_record("l.ref", &target)
        }
        _ => format!("l.ref={target}"),
    };
    Ok(format!(
        "{}.id IN ({})",
        x.row(),
        crate::annotations::sql::built_on(
            &names,
            &crate::annotations::sql::revisions(c.annotations_as_of)
        )
    ))
}

pub(crate) fn basis_of(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let (reference, target) = stored_reference(c, x)?;
    if !matches!(reference, polylogue_model::Reference::Annotation(_)) {
        return Err(x.bad(reference.to_string(), "basis_of takes an annotation".into()));
    }
    Ok(format!(
        "{}.id IN ({})",
        x.row(),
        crate::annotations::sql::basis_of(
            &target,
            &crate::annotations::sql::revisions(c.annotations_as_of)
        )
    ))
}

// json_each exposes reference strings as text; they are not JSON documents.
pub(crate) fn refs(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    delivery_member(c, x, "refs_json", "dj.value")
}

pub(crate) fn left_out(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    delivery_member(c, x, "left_out_json", "json_extract(dj.value, '$.item')")
}

fn delivery_member(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
    column: &str,
    member: &str,
) -> Result<String, QueryError> {
    let p = c.text_param(&x.value()?);
    Ok(format!(
        "EXISTS (SELECT 1 FROM json_each({r}.{column}) dj WHERE instr({member}, {p}) > 0)",
        r = x.row()
    ))
}

/// Stored selections are output data, not scalar query operands.
pub(crate) fn selection(_: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    Err(QueryError::Invalid {
        message: format!(
            "{} is a selection array; predicates on it are not supported",
            x.name
        ),
        position: x.span.start,
    })
}

pub(crate) fn event_text(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let parts = x.values().into_iter().map(|value| {
        let parameter = c.text_param(&value);
        format!("EXISTS(SELECT 1 FROM json_tree({}) event_text_value WHERE event_text_value.type='text' AND instr(pl_key(event_text_value.atom),pl_key({parameter}))>0)",crate::content::sql_for(crate::content::EVENT_DATA_SQL, x.row()))
    }).collect();
    any_of(x, parts)
}

/// A tool call by its own reference.
pub(crate) fn tool_call_id(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let mut clauses = Vec::new();
    for value in x.values() {
        let Ok(Reference::ToolCall(session, call)) = Reference::parse(&value) else {
            return Err(x.bad(
                value,
                "a tool call is tool:SESSION#CALL; session: names the session of the call".into(),
            ));
        };
        let chatgpt = session.origin().as_str() == "chatgpt";
        let (session, call) = (c.text_param(&session.to_string()), c.text_param(&call));
        clauses.push(format!(
            "{}.pk IN ({})",
            x.scope.a.t,
            crate::session_sql::tool_call_membership(&session, &call, chatgpt)
        ));
    }
    any_of(x, clauses)
}

/// A block by its own reference.
pub(crate) fn block_id(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let mut clauses = Vec::new();
    for value in x.values() {
        let Ok(Reference::Block { message, n }) = Reference::parse(&value) else {
            return Err(x.bad(
                value,
                "a block is block:MESSAGE#N; message: names the message of the block".into(),
            ));
        };
        let message = c.text_param(&message.to_string());
        clauses.push(format!(
            "({r}.message_pk=(SELECT id_message.pk FROM message id_message WHERE id_message.id={message}) AND {r}.position={n})",
            r = x.scope.a.b
        ));
    }
    any_of(x, clauses)
}

/// All references made by this annotation, excluding what it is about.
pub(crate) fn links_to(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let mut clauses = Vec::new();
    for value in x.values() {
        let reference = polylogue_model::Reference::parse(&value)
            .map_err(|error| x.bad(value.clone(), error.to_string()))?;
        let p = stored_form(c, &reference);
        // A root names its record's revisions too; any other reference only itself.
        let names = match &reference {
            polylogue_model::Reference::Annotation(root)
            | polylogue_model::Reference::Page(root)
            | polylogue_model::Reference::Role(root)
            | polylogue_model::Reference::Alternate {
                revision: root,
                part: None,
            } if root.revision.is_none() => crate::session_sql::names_record("l.ref", &p),
            _ => format!("l.ref={p}"),
        };
        clauses.push(format!(
            "EXISTS(SELECT 1 FROM authored.annotation_link l WHERE l.annotation={}.id AND l.role<>'about' AND {names})",
            x.row(),
        ));
    }
    any_of(x, clauses)
}
pub(crate) fn request(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let values = match x.test {
        Test::Prefix(values) => values.clone(),
        _ => return Err(x.need_value()),
    };
    let mut clauses = Vec::new();
    for value in values {
        let p = c.text_param(&value);
        clauses.push(format!(
            "({r}.id={p} OR ({r}.id>{p}||'.' AND {r}.id<{p}||'/'))",
            r = x.row()
        ));
    }
    any_of(x, clauses)
}
fn here_scope(
    c: &Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<polylogue_model::query_objects::HereScope, QueryError> {
    c.opts.here.clone().ok_or_else(|| QueryError::Invalid {
        message: "here names the caller's repository, and this caller has no working directory"
            .into(),
        position: x.span.start,
    })
}

/// Repository scope is captured from the caller when execution starts.
pub(crate) fn here(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
    cwd_only: bool,
) -> Result<String, QueryError> {
    let scope = here_scope(c, x)?;
    let mut parts = Vec::new();
    for path in scope.paths {
        let range = c.directory_range("session_directory.cwd", &path);
        parts.push(format!(
            "{}.pk IN (SELECT session_pk FROM session_directory WHERE {range})",
            x.s()
        ));
    }
    if !cwd_only {
        for key in scope.repositories {
            let p = c.text_param(&key);
            parts.push(format!(
                "{}.pk IN ({})",
                x.s(),
                places::sessions_named("key", "recorded", &p)
            ));
        }
    }
    any_of(x, parts)
}
fn since_seen(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let author = c.opts.seen_marks_of.clone().ok_or_else(|| {
        x.bad(
            "seen".into(),
            "since:seen needs the computed request author".into(),
        )
    })?;
    let author = c.text_param(&author);
    let target = match x.unit {
        Unit::Sessions => format!("'session:'||{}.id", x.s()),
        Unit::Annotations => format!("pl_reference('annotation',{}.root)", x.row()),
        Unit::Feed => format!("{}.target", x.row()),
        _ => unreachable!("the binder restricts since:seen to supported units"),
    };
    let at = "json_extract(mark.value,'$.position.at')";
    let index = format!(
        "CAST(substr({at},instr({at},':')+1,instr(substr({at},instr({at},':')+1),':')-1) AS INTEGER)"
    );
    // The mark's position is `INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES`;
    // an annotation is compared by the authored.db commit (the fourth part).
    let after_index = format!("substr({at},instr({at},':')+1)");
    let after_inputs = format!("substr({after_index},instr({after_index},':')+1)");
    let after_authored_start = format!("substr({after_inputs},instr({after_inputs},':')+1)");
    let authored = format!(
        "CAST(substr({after_authored_start},1,instr({after_authored_start},':')-1) AS INTEGER)"
    );
    let same_index = format!(
        "substr({at},1,instr({at},':')-1)=(SELECT value FROM main.meta WHERE key='index_instance')"
    );
    let unchanged = match x.unit {
        Unit::Sessions => format!(
            "{same_index} AND {s}.commit_number<={index} AND COALESCE({s}.live_commit_number,0)<={index} AND COALESCE({s}.summary_commit_number,0)<={index}",
            s = x.s()
        ),
        Unit::Annotations => format!("{}.commit_number<={authored}", x.row()),
        Unit::Feed => format!(
            "(({r}.kind IN ('annotation','delivery') AND {r}.seq<={authored}) OR ({r}.kind IN ('session','removed') AND {same_index} AND {r}.seq<={index}))",
            r = x.row()
        ),
        _ => unreachable!(),
    };
    Ok(format!(
        "NOT EXISTS(SELECT 1 FROM authored.annotation mark JOIN authored.revision_standing ms ON ms.kind='annotation' AND ms.id=mark.id AND ms.state='current' WHERE mark.kind='seen' AND mark.author={author} AND mark.key={target} AND {unchanged})"
    ))
}

pub(crate) fn alternate_lang(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let mut clauses = Vec::new();
    for lang in x.values() {
        let p = c.text_param(&lang);
        clauses.push(format!("EXISTS(SELECT 1 FROM authored.alternate_part vp JOIN authored.alternate v ON v.id=vp.alternate WHERE v.to_lang={p} AND {} AND {})",crate::alternates::current_sql("v"),fields::message_alternate_match("v","vp",&x.scope.a.m)));
    }
    any_of(x, clauses)
}

/// `code_lang:`: a language the source declares for one of the message's
/// code parts (`attrs.code_languages`), or the language tag of a fenced
/// block in its text. Untagged code names no language, so it matches none.
pub(crate) fn code_lang(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let m = &x.scope.a.m;
    let mut clauses = Vec::new();
    for lang in x.values() {
        let lang = lang.to_lowercase();
        let declared = c.text_param(&lang);
        let fence = c.text_param(&format!("```{lang}\n"));
        clauses.push(format!(
            "(EXISTS (SELECT 1 FROM json_each({m}.attrs_json, '$.attrs.code_languages') cl \
             WHERE pl_lower(json_extract(cl.value, '$.language')) = {declared}) \
             OR EXISTS (SELECT 1 FROM block xb JOIN text tx ON tx.id = xb.text_id \
             JOIN content_group xg ON xg.id = tx.group_id WHERE xb.message_pk = {m}.pk AND xb.kind = 'text' \
             AND instr(pl_lower(replace(pl_text_at(pl_group_body(xg.body,xg.at,xg.length), tx.start, tx.length), char(13), '')), {fence}) > 0))"
        ));
    }
    any_of(x, clauses)
}

pub(crate) fn run_outcome(
    c: &mut Compiler<'_>,
    x: &Call<'_, '_, '_>,
) -> Result<String, QueryError> {
    let mut parts = Vec::new();
    for value in x.values() {
        let value = value.to_ascii_lowercase();
        if !RunOutcome::STATES.contains(&value.as_str()) {
            let message = format!("outcome is one of {}", RunOutcome::STATES.join(", "));
            return Err(x.bad(value, message));
        }
        let p = c.text_param(&value);
        parts.push(format!("json_extract({}.outcome,'$.state')={p}", x.row()));
    }
    any_of(x, parts)
}

pub(super) fn method_scope(
    c: &mut Compiler<'_>,
    scope: &RowContext,
    source: &str,
) -> Result<String, QueryError> {
    let span = Span { start: 0, end: 0 };
    c.session_alias(scope, span)?;
    let (name, text) = match source {
        "here" => ("here", "here".to_owned()),
        value => match polylogue_model::Reference::parse(value) {
            Ok(polylogue_model::Reference::Repo(name)) => ("repo", name),
            Ok(polylogue_model::Reference::Cwd(path)) => ("cwd", path),
            _ => {
                return Err(QueryError::Invalid {
                    message: "expected here, repo:NAME or cwd:PATH".into(),
                    position: 0,
                });
            }
        },
    };
    let call = Call {
        unit: scope.unit,
        name,
        test: &Test::Special(SpecialCondition::One { text, quoted: true }),
        scope,
        span,
        cx: LoweringContext::plain(false),
    };
    match name {
        "repo" => repo(c, &call),
        "cwd" => cwd(c, &call),
        _ => here(c, &call, false),
    }
}

pub(crate) fn applies(c: &mut Compiler<'_>, x: &Call<'_, '_, '_>) -> Result<String, QueryError> {
    let target = x.value()?;
    if target != "here"
        && !matches!(
            polylogue_model::Reference::parse(&target),
            Ok(polylogue_model::Reference::Repo(_) | polylogue_model::Reference::Cwd(_))
        )
    {
        return Err(x.bad(target, "expected here, repo:NAME or cwd:PATH".into()));
    }
    let Methods::Read(reader) = c.methods else {
        return Err(QueryError::Unavailable {
            reason: "applies needs an archive and cannot itself be a method condition".into(),
        });
    };
    let answers =
        reader
            .method_states(&target, c.opts)
            .map_err(|error| QueryError::Unavailable {
                reason: error.to_string(),
            })?;
    let states = c.text_param(&answers);
    Ok(format!(
        "(SELECT m.value FROM json_each({states}) m WHERE m.key={}.id)",
        x.row()
    ))
}
