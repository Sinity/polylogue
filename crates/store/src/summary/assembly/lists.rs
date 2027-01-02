//! The lists of a cloud session's records, merged.

mod rendered;
mod streams;
use super::super::duplicates::Mark;
use super::Row;
use crate::Result;
use crate::cloud::{Parse, RetrievedRecord};
use polylogue_model::cloud::{CLOUD_RECORD_EVENT, Snapshot, thread};
use rusqlite::{Connection, OptionalExtension as _, params};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, hash_map};

/// Why a decoded call is shown in the place of an entry nobody could name.
const DECODED: &str = "the call it stands for was decoded from what the history left unread";
/// Why another reading of such a call is shown.
const DECODED_LATER: &str = "the reading of the same call from the latest history is shown";
/// Why an entry that was still running is not shown beside itself.
const ENDED: &str = "matched by position among simultaneous entries in the completed history";

/// What a list holds: messages, and events between them, by their keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Item {
    Message(i64),
    Event(i64),
}

/// An item's place in its list: a message's position, or that of the
/// message an event follows and then the event's own.
type Place = (i64, Option<(i64, i64)>);

/// An event among a history's messages.
struct Between {
    event: Item,
    after: After,
    place: (i64, i64),
}

/// What an event follows in its list.
enum After {
    Nothing,
    Message(String),
    /// The whole list: the retrieval that brought it.
    Everything,
}

pub(super) struct Lists<'a> {
    conn: &'a Connection,
    session_pk: i64,
    rows: &'a HashMap<Item, Row>,
    /// The earliest first.
    records: &'a [RetrievedRecord],
    histories: Vec<(Parse, Option<&'a Snapshot>)>,
    /// The files of calls decoded from entries of the histories.
    calls: Vec<Parse>,
    /// The events of the histories, each with the number of the last one
    /// that has it.
    events: HashMap<Parse, Vec<Between>>,
    last_event: HashMap<Item, usize>,
}

/// Unsupported history entries and their decoded calls.
#[derive(Default)]
pub(super) struct Entries {
    /// Where an anonymous running slot is displayed after completion.
    ended: HashMap<i64, Completion>,
    /// The call decoded from an entry, by the entry's last form.
    calls: HashMap<i64, Call>,
    /// An unanswered request and the reading that supplies its answer.
    other_calls: Vec<(i64, i64)>,
}

struct Completion {
    slot: i64,
    /// For simultaneous starts only this complete list defines the slots.
    running_list: Option<Parse>,
}

/// A decoded call, and the message of its result.
#[derive(Clone, Copy)]
struct Call {
    call: i64,
    /// The place of the entry it was decoded from.
    entry: i64,
    result: Option<i64>,
}

/// What no history says the place of.
enum Alone {
    Call(Call),
    Message(i64),
}

impl Alone {
    fn first(&self) -> Item {
        Item::Message(match self {
            Self::Call(call) => call.call,
            Self::Message(pk) => *pk,
        })
    }
}

impl Entries {
    pub(super) fn marks(&self, rows: &HashMap<Item, Row>) -> HashMap<i64, Mark> {
        let id = |pk: i64| rows[&Item::Message(pk)].id.clone();
        let mut marks = HashMap::new();
        for (&entry, call) in &self.calls {
            marks.insert(entry, (id(call.call), DECODED));
        }
        for (&running, Completion { slot: last, .. }) in &self.ended {
            marks.insert(
                running,
                match self.calls.get(last) {
                    Some(call) => (id(call.call), DECODED),
                    None => (id(*last), ENDED),
                },
            );
        }
        for &(other, shown) in &self.other_calls {
            marks.insert(other, (id(shown), DECODED_LATER));
        }
        marks
    }
}

impl<'a> Lists<'a> {
    pub(super) fn of(
        conn: &'a Connection,
        session_pk: i64,
        rows: &'a HashMap<Item, Row>,
        records: &'a [RetrievedRecord],
    ) -> Result<Self> {
        let mut histories = Vec::new();
        let mut calls = Vec::new();
        for record in records {
            match record.schema() {
                Some(thread::HISTORY_SCHEMA) => histories.extend(
                    record
                        .parses
                        .iter()
                        .map(|&parse| (parse, record.description.as_ref())),
                ),
                Some(thread::CALLS_SCHEMA) => calls.extend_from_slice(&record.parses),
                _ => {}
            }
        }
        let mut lists = Self {
            conn,
            session_pk,
            rows,
            records,
            histories,
            calls,
            events: HashMap::new(),
            last_event: HashMap::new(),
        };
        lists.read_events()?;
        Ok(lists)
    }

    /// Where the histories have their events. The one a file states of
    /// itself has no place among them.
    fn read_events(&mut self) -> Result<()> {
        let shown: HashMap<&str, Item> = self
            .rows
            .iter()
            .filter(|(item, _)| matches!(item, Item::Event(_)))
            .map(|(item, row)| (row.id.as_str(), *item))
            .collect();
        let mut statement = self.conn.prepare_cached(
            "SELECT p.input_pk, p.chain, coalesce(p.shown_as, p.event_id), p.after_message_id,
                    p.position, coalesce(p.source_start, 0)
             FROM session_name n
             CROSS JOIN event_parse p INDEXED BY event_parse_session ON p.session_id = n.stated_id
             WHERE n.session_pk = ?1 AND p.kind <> ?2",
        )?;
        let mut rows = statement.query(params![self.session_pk, CLOUD_RECORD_EVENT])?;
        while let Some(row) = rows.next()? {
            let parse = (row.get(0)?, row.get(1)?);
            let Some(n) = self.histories.iter().position(|(it, _)| *it == parse) else {
                continue;
            };
            let id: String = row.get(2)?;
            let Some(&event) = shown.get(id.as_str()) else {
                continue;
            };
            let after: Option<String> = row.get(3)?;
            self.events.entry(parse).or_default().push(Between {
                event,
                after: after.map_or(After::Nothing, After::Message),
                place: (row.get(4)?, row.get(5)?),
            });
            let last = self.last_event.entry(event).or_insert(n);
            *last = n.max(*last);
        }
        let of_history =
            |record: &&RetrievedRecord| record.schema() == Some(thread::HISTORY_SCHEMA);
        for record in self.records.iter().filter(of_history) {
            let retrieved = record.event.as_deref().and_then(|id| shown.get(id));
            for (&event, &parse) in retrieved.into_iter().zip(&record.parses) {
                self.events.entry(parse).or_default().push(Between {
                    event,
                    after: After::Everything,
                    place: (0, 0),
                });
                let n = self.histories.iter().position(|(it, _)| *it == parse);
                self.last_event.extend(n.map(|n| (event, n)));
            }
        }
        Ok(())
    }

    /// The messages of one parse, with the names it gives them and their
    /// positions.
    fn messages(&self, (input, chain): Parse) -> Result<Vec<(i64, String, i64)>> {
        let mut statement = self.conn.prepare_cached(
            "SELECT p.message_pk, p.message_id, p.position FROM session_name n
             CROSS JOIN message_parse p INDEXED BY message_parse_session
               ON p.session_id = n.stated_id AND p.input_pk = ?2 AND p.chain = ?3
             WHERE n.session_pk = ?1 AND p.message_pk IS NOT NULL
             ORDER BY p.position, p.record_position",
        )?;
        let mut messages = statement
            .query_map(params![self.session_pk, input, chain], |row| {
                <(i64, String, i64)>::try_from(row)
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        messages.retain(|(pk, ..)| self.rows.contains_key(&Item::Message(*pk)));
        Ok(messages)
    }

    /// The messages of a history and the events between them, in its order.
    fn list(&self, history: Parse) -> Result<Vec<Item>> {
        let messages = self.messages(history)?;
        let mut list: Vec<(Place, Item)> = Vec::with_capacity(messages.len());
        if let Some(events) = self.events.get(&history) {
            let positions: HashMap<&str, i64> = messages
                .iter()
                .map(|(_, id, position)| (id.as_str(), *position))
                .collect();
            list.extend(events.iter().map(|between| {
                let after = match &between.after {
                    After::Nothing => None,
                    After::Message(id) => positions.get(id.as_str()).copied(),
                    After::Everything => Some(i64::MAX),
                };
                ((after.unwrap_or(-1), Some(between.place)), between.event)
            }));
        }
        list.extend(
            messages
                .iter()
                .map(|(pk, _, position)| ((*position, None), Item::Message(*pk))),
        );
        list.sort_by_key(|(place, _)| *place);
        Ok(list.into_iter().map(|(_, item)| item).collect())
    }

    /// The histories that hold a message, by their number, with its position
    /// in each.
    fn places(&self, message: i64) -> Result<BTreeMap<usize, i64>> {
        let mut statement = self.conn.prepare_cached(
            "SELECT input_pk, chain, position FROM message_parse WHERE message_pk = ?1",
        )?;
        let mut rows = statement.query([message])?;
        let mut places = BTreeMap::new();
        while let Some(row) = rows.next()? {
            let (input, chain, position) = <(i64, i64, i64)>::try_from(row)?;
            if let Some(n) = self
                .histories
                .iter()
                .position(|(it, _)| *it == (input, chain))
            {
                places.insert(n, position);
            }
        }
        Ok(places)
    }

    /// Match each decoding to its own history before combining observations.
    pub(super) fn entries(&self) -> Result<Entries> {
        let mut entries = Entries {
            ended: self.ended()?,
            ..Entries::default()
        };
        // A call decoded from the latest history goes before the same one
        // decoded from another.
        let mut decoded = Vec::new();
        for (n, record) in self.records.iter().enumerate() {
            if record.schema() != Some(thread::CALLS_SCHEMA) {
                continue;
            }
            // Without the history it was made from a file's places say
            // nothing. Its calls wait for it at their own times.
            let Some(digest) = record.description.as_ref().and_then(|it| it.base_digest) else {
                continue;
            };
            if let Some((rank, &(history, _))) = self
                .histories
                .iter()
                .enumerate()
                .rfind(|(_, (_, base))| base.is_some_and(|b| b.digest == digest))
            {
                decoded.push(((rank, n), history, record));
            }
        }
        decoded.sort_by_key(|(rank, ..)| Reverse(*rank));
        let mut seen = HashSet::new();
        let mut content = crate::content::Reader::with_group_cache();
        for (_, history, record) in decoded {
            for &parse in &record.parses {
                for call in self.calls(parse)? {
                    if seen.contains(&call.call) {
                        continue;
                    }
                    let Some(stamp) = thread::stamp_of_call(self.name(call.call)) else {
                        continue;
                    };
                    let Some(entry) = self.at(history, call.entry, stamp, &mut content)? else {
                        continue;
                    };
                    let completion = entries.ended.get(&entry);
                    if let Some(base) = completion.and_then(|c| c.running_list)
                        && base != history
                    {
                        // A mixed list renumbers the survivors. Leave this
                        // reading visible unless the full list places it.
                        continue;
                    }
                    seen.insert(call.call);
                    let target = completion.map_or(entry, |c| c.slot);
                    match entries.calls.entry(target) {
                        hash_map::Entry::Vacant(first) => {
                            first.insert(call);
                        }
                        hash_map::Entry::Occupied(shown) => {
                            // A reused anonymous slot is not an identity. Only
                            // supersede an unanswered request with its answer.
                            let newer = shown.get();
                            if (completion.is_some_and(|c| c.running_list.is_none())
                                || thread::stamp_of_unsupported(self.name(entry)).is_none())
                                && call.result.is_none()
                                && newer.result.is_some()
                                && self.same_request(call.call, newer.call)?
                            {
                                entries.other_calls.push((call.call, newer.call));
                            }
                        }
                    }
                }
            }
        }
        Ok(entries)
    }

    fn name(&self, message: i64) -> &'a str {
        &self.rows[&Item::Message(message)].id
    }

    fn at_time(&self, item: Item) -> Option<i64> {
        self.rows[&item].at
    }

    fn time_and_name(&self, message: i64) -> (Option<i64>, &'a str) {
        (self.at_time(Item::Message(message)), self.name(message))
    }

    /// The calls of one file. The result of a call is the next message of
    /// its list.
    fn calls(&self, parse: Parse) -> Result<Vec<Call>> {
        let mut calls: Vec<Call> = Vec::new();
        for (pk, _, place) in self.messages(parse)? {
            match calls.last_mut() {
                Some(call) if place == call.entry + 1 && place % 2 != 0 => call.result = Some(pk),
                _ => calls.push(Call {
                    call: pk,
                    entry: place,
                    result: None,
                }),
            }
        }
        Ok(calls)
    }

    fn same_request(&self, left: i64, right: i64) -> Result<bool> {
        use polylogue_model::Block::ToolCall;
        let request = |pk| crate::ordered_blocks::of_message(self.conn, pk, false);
        let (a, b) = (request(left)?, request(right)?);
        Ok(matches!((a.as_slice(), b.as_slice()),
            ([ToolCall { tool: x, input: u, .. }], [ToolCall { tool: y, input: v, .. }])
                if x == y && u == v))
    }

    /// Check the exact base parse, never the clocks of a newer statement.
    fn at(
        &self,
        (input, chain): Parse,
        position: i64,
        stamp: &str,
        reader: &mut crate::content::Reader,
    ) -> Result<Option<i64>> {
        let found = self.conn.prepare_cached(
            "SELECT p.message_pk, p.content_group, p.content_start, p.content_length
             FROM session_name n CROSS JOIN message_parse p INDEXED BY message_parse_session
               ON p.session_id = n.stated_id AND p.input_pk = ?2 AND p.chain = ?3 AND p.position = ?4
             CROSS JOIN message m ON m.pk = p.message_pk
             WHERE n.session_pk = ?1 AND m.role = 'system'",
        )?.query_row(params![self.session_pk, input, chain, position], |row| {
            Ok((row.get::<_, i64>(0)?, crate::content::ContentRange {
                group: row.get(1)?, start: row.get(2)?, length: row.get(3)?,
            }))
        }).optional()?;
        let Some((pk, range)) = found else {
            return Ok(None);
        };
        let Some(row) = self.rows.get(&Item::Message(pk)) else {
            return Ok(None);
        };
        if let Some(left) = thread::stamp_of_unsupported(&row.id) {
            return Ok((left == stamp).then_some(pk));
        }
        let (message, _) = crate::encoding::read_message_fields(reader.bytes(self.conn, range)?)?;
        let base = message
            .attrs
            .get("unsupported_stamp")
            .and_then(|v| v.as_str());
        Ok((base == Some(stamp)).then_some(pk))
    }

    /// Anonymous ordinals restart for each completion stamp. A change from
    /// two running entries to one can therefore reuse either entry's slot.
    /// Align whole lists once for display. Only a singleton also gives
    /// evidence for replacing a decoded request with its answer.
    fn ended(&self) -> Result<HashMap<i64, Completion>> {
        let mut begun = BTreeMap::<&str, (Vec<i64>, Vec<i64>)>::new();
        for (item, row) in self.rows {
            let Item::Message(pk) = *item else { continue };
            if let Some((stamp, ended)) =
                thread::stamp_of_unsupported(&row.id).and_then(thread::begun)
            {
                let (running, over) = begun.entry(stamp).or_default();
                if ended { over } else { running }.push(pk);
            }
        }
        let mut pairs = HashMap::new();
        for (running, over) in begun.into_values() {
            let n = running.len();
            if n == 0 || over.len() != n {
                continue;
            }
            let mut snapshots = BTreeMap::<usize, Vec<(i64, i64, bool)>>::new();
            for (calls, done) in [(running, false), (over, true)] {
                for pk in calls {
                    for (history, place) in self.places(pk)? {
                        snapshots
                            .entry(history)
                            .or_default()
                            .push((place, pk, done));
                    }
                }
            }
            // A gap, withdrawal or reversal cannot establish continuity.
            if snapshots.values().any(|rows| rows.len() != n)
                || !snapshots
                    .values()
                    .map(|rows| rows.iter().filter(|r| r.2).count())
                    .is_sorted()
            {
                continue;
            }
            let (Some((first, mut before)), Some((last, mut after))) =
                (snapshots.pop_first(), snapshots.pop_last())
            else {
                continue;
            };
            let time = |i: usize| self.histories[i].1.map(|d| d.retrieved_at);
            if before.iter().any(|r| r.2)
                || after.iter().any(|r| !r.2)
                || !matches!((time(first), time(last)), (Some(a), Some(b)) if a < b)
                || snapshots.len() + 2 != last - first + 1
            {
                continue;
            }
            before.sort_unstable();
            after.sort_unstable();
            let running_list = (n > 1).then_some(self.histories[first].0);
            for ((_, entry, _), (_, slot, _)) in before.into_iter().zip(after) {
                pairs.insert(entry, Completion { slot, running_list });
            }
        }
        Ok(pairs)
    }

    /// The records' items in one order. The latest history gives its own.
    /// What it lacks follows what it follows in the last history that has
    /// it, and what other histories have there from an earlier time. A
    /// decoded call and its result follow the entry they were decoded from,
    /// and stand where their time puts them when that entry is not known. So
    /// does what was sent to the session.
    pub(super) fn order(&self, entries: &Entries, submissions: &[i64]) -> Result<Vec<Item>> {
        let mut order = Order::default();
        if let Some(&(latest, _)) = self.histories.last() {
            for item in self.list(latest)? {
                order.insert(order.last, item);
            }
        }
        let mut lacking = BTreeSet::new();
        for item in self.rows.keys().filter(|item| !order.contains(**item)) {
            lacking.extend(match item {
                Item::Message(pk) => self.places(*pk)?.into_keys().last(),
                Item::Event(_) => self.last_event.get(item).copied(),
            });
        }
        for n in lacking.into_iter().rev() {
            let list = self.list(self.histories[n].0)?;
            let own: HashSet<Item> = list.iter().copied().collect();
            let mut before = None;
            for item in list {
                if !order.contains(item) {
                    before = self.by_time(before, &own, item, &order);
                    order.insert(before, item);
                }
                before = Some(self.end_of_call(item, &order));
            }
        }
        for (entry, call) in &entries.calls {
            order.insert_call(Some(Item::Message(*entry)), call);
        }
        let mut alone: BTreeMap<_, _> = submissions
            .iter()
            .map(|&pk| (self.time_and_name(pk), Alone::Message(pk)))
            .collect();
        for &parse in &self.calls {
            for call in self.calls(parse)? {
                if !order.contains(Item::Message(call.call)) {
                    alone.insert(self.time_and_name(call.call), Alone::Call(call));
                }
            }
        }
        let (mut before, own) = (None, HashSet::new());
        for item in alone.into_values() {
            before = self.by_time(before, &own, item.first(), &order);
            before = Some(match item {
                Alone::Call(call) => order.insert_call(before, &call),
                Alone::Message(_) => {
                    order.insert(before, item.first());
                    item.first()
                }
            });
        }
        Ok(order.iter().collect())
    }

    /// The item to put `item` after, which comes after `before` in its own
    /// list: the last one there that only other lists have and whose time
    /// is not later.
    fn by_time(
        &self,
        mut before: Option<Item>,
        own: &HashSet<Item>,
        item: Item,
        order: &Order,
    ) -> Option<Item> {
        let at = self.at_time(item);
        while let Some(next) = order.after(before).filter(|next| {
            let time = self.at_time(*next);
            !own.contains(next) && time.is_some() && time <= at
        }) {
            before = Some(self.end_of_call(next, order));
        }
        before
    }

    /// A call and its result are one entry of a list, which another entry
    /// follows or comes before, though the result came later than the call.
    fn end_of_call(&self, item: Item, order: &Order) -> Item {
        let (Item::Message(call), Some(Item::Message(next))) = (item, order.after(Some(item)))
        else {
            return item;
        };
        if thread::call_of_result(self.name(next)) == Some(self.name(call)) {
            Item::Message(next)
        } else {
            item
        }
    }
}

/// Items in an order that grows in its middle.
#[derive(Default)]
struct Order {
    first: Option<Item>,
    last: Option<Item>,
    /// Each item, with the next one.
    next: HashMap<Item, Option<Item>>,
}

impl Order {
    fn contains(&self, item: Item) -> bool {
        self.next.contains_key(&item)
    }

    /// The item right after `before`, or the first.
    fn after(&self, before: Option<Item>) -> Option<Item> {
        match before {
            Some(before) => self.next[&before],
            None => self.first,
        }
    }

    /// Puts `item` right after `before`, or first.
    fn insert(&mut self, before: Option<Item>, item: Item) {
        let next = match before {
            Some(before) => self.next.insert(before, Some(item)).flatten(),
            None => self.first.replace(item),
        };
        self.next.insert(item, next);
        if next.is_none() {
            self.last = Some(item);
        }
    }

    /// Puts a call and its result right after `before`, and gives the last
    /// of them.
    fn insert_call(&mut self, before: Option<Item>, call: &Call) -> Item {
        let (asked, result) = (Item::Message(call.call), call.result.map(Item::Message));
        self.insert(before, asked);
        if let Some(result) = result {
            self.insert(Some(asked), result);
        }
        result.unwrap_or(asked)
    }

    fn iter(&self) -> impl Iterator<Item = Item> {
        std::iter::successors(self.first, |item| self.next[item])
    }
}
