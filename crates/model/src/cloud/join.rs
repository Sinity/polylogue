//! One session from all its lines. The result does not depend on the order
//! the lines arrived in or on how often one did.
//!
//! Within a store the line with the highest revision stands. Between stores
//! none replaces another: their turns are joined, each once by its ID. A
//! value one line has fills what another lacks, and two values that differ
//! are a conflict in which neither stands.
//!
//! A store restored from a backup can use a revision again for something
//! else. Then two lines of one revision differ, or the line that stands
//! lacks a turn another one has. Both are conflicts, and every turn stays.

use super::line::{Activity, Base, Delivery, Gaps, Line, PullRequest, Turn};
use super::receipt::{Counted, Receipt, counted};
use super::{CloudTime, Provider};
use crate::{Json, SessionId, Timestamp};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// What its lines say of one session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CloudSession {
    pub provider: Provider,
    pub session: SessionId,
    /// The stores that know the session, by name.
    pub stores: Vec<Store>,
    pub created: Option<CloudTime>,
    /// The operator's names for the project. Stores can differ.
    pub projects: Vec<String>,
    /// `OWNER/NAME` at GitHub.
    pub repository: Option<String>,
    pub base: Option<Base>,
    /// The turns some store submitted, oldest first. The session can have
    /// others.
    pub turns: Vec<Turn>,
    /// What the session was last seen doing, which is not its state now.
    pub activity: Option<Activity>,
    pub deliveries: Vec<Delivery>,
    /// What of the turns' receipts counts.
    pub counted: Counted,
    /// Why what is missing is missing, by field.
    #[serde(default, skip_serializing_if = "Gaps::is_empty")]
    pub gaps: Gaps,
    /// What the lines disagree about, beside their usage.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conflicts: Vec<Conflict>,
}

/// One store's knowledge of the session: the revision that stands.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct Store {
    pub store: String,
    pub revision: u64,
    pub as_of: Option<Timestamp>,
    /// `launched` or `adopted`.
    pub origin: Option<String>,
}

/// Statements that cannot all be true.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Conflict {
    /// Lines of one store state different things under one revision.
    Revision {
        store: String,
        revision: u64,
        lines: usize,
    },
    /// The line of a store that stands lacks a turn an earlier one has.
    LostTurn {
        store: String,
        revision: u64,
        turn: String,
    },
    /// Lines state different values of a field.
    Field {
        turn: Option<String>,
        field: String,
        stated: Vec<Json>,
    },
    /// A counter of the whole session is smaller after a later turn.
    Decreasing {
        counter: String,
        earlier: String,
        before: u64,
        later: String,
        after: u64,
    },
    /// Which of the session's totals is the last is unknown.
    Order { turns: Vec<String> },
    /// Some receipts cover the whole session and others one turn.
    Scopes {
        session_totals: Vec<String>,
        turns: Vec<String>,
    },
}

impl Conflict {
    pub fn words(&self) -> String {
        match self {
            Self::Revision {
                store,
                revision,
                lines,
            } => format!("store {store} has {lines} different lines of revision {revision}"),
            Self::LostTurn {
                store,
                revision,
                turn,
            } => {
                format!("revision {revision} of store {store} lacks turn {turn}, which another has")
            }
            Self::Field {
                turn,
                field,
                stated,
            } => {
                let stated: Vec<String> = stated.iter().map(Json::to_string).collect();
                let turn = turn.as_ref().map(|turn| format!("turn {turn}: "));
                format!(
                    "{}{field} is stated as {}",
                    turn.unwrap_or_default(),
                    stated.join(" and ")
                )
            }
            Self::Decreasing {
                counter,
                earlier,
                before,
                later,
                after,
            } => format!(
                "{counter} of the session falls from {before} after turn {earlier} to {after} after turn {later}"
            ),
            Self::Order { turns } => format!(
                "the order of the session totals after turns {} is unknown",
                turns.join(", ")
            ),
            Self::Scopes {
                session_totals,
                turns,
            } => format!(
                "a session total (after {}) and single turns ({}) can count the same use",
                session_totals.join(", "),
                turns.join(", ")
            ),
        }
    }
}

impl Line {
    /// Whether both lines say the same. Reasons for gaps do not count, and
    /// neither does a provider's ID that only one of them has: a later
    /// version of the writer states more under the same revision.
    fn says_the_same(&self, other: &Self) -> bool {
        let bare = |line: &Self, beside: &Self| {
            let mut line = line.clone();
            line.gaps.clear();
            line.as_of = None;
            for turn in &mut line.turns {
                turn.gaps.clear();
                let known = |turn: &&Turn| turn.provider_ref.is_some();
                let other = beside.turns.iter().filter(known).any(|t| t.id == turn.id);
                if !other {
                    turn.provider_ref = None;
                }
            }
            line
        };
        bare(self, other) == bare(other, self)
    }
}

/// What a line says, with when it was written.
struct Stated<'l, T> {
    as_of: Option<Timestamp>,
    value: &'l T,
}

impl CloudSession {
    /// The session `lines` are about, or `None` without a line. Every line
    /// has to be of the same session.
    pub fn of(lines: impl IntoIterator<Item = Line>) -> Option<Self> {
        let mut stores = BTreeMap::<String, BTreeMap<u64, Vec<Line>>>::new();
        for line in lines.into_iter().collect::<BTreeSet<Line>>() {
            let revisions = stores.entry(line.store.clone()).or_default();
            revisions.entry(line.revision).or_default().push(line);
        }
        let mut conflicts = Vec::new();
        let mut standing = Vec::new();
        let mut turns = BTreeMap::<&str, Vec<Stated<'_, Turn>>>::new();
        let mut summary = Vec::new();
        let mut orders = BTreeSet::new();
        for (store, revisions) in &stores {
            let mut known = BTreeSet::<&str>::new();
            for (place, (&revision, lines)) in revisions.iter().rev().enumerate() {
                let mut new = BTreeSet::<&str>::new();
                for line in lines {
                    orders.insert(line.turns.iter().map(|turn| turn.id.clone()).collect());
                    for turn in line.turns.iter().filter(|t| !known.contains(t.id.as_str())) {
                        new.insert(&turn.id);
                        turns.entry(&turn.id).or_default().push(Stated {
                            as_of: line.as_of,
                            value: turn,
                        });
                    }
                }
                if place == 0 {
                    let different = 1 + lines[1..]
                        .iter()
                        .filter(|line| !line.says_the_same(&lines[0]))
                        .count();
                    if different > 1 {
                        conflicts.push(Conflict::Revision {
                            store: store.clone(),
                            revision,
                            lines: different,
                        });
                    }
                    summary.push(Store {
                        store: store.clone(),
                        revision,
                        as_of: lines.iter().filter_map(|line| line.as_of).max(),
                        origin: lines.iter().find_map(|line| line.origin.clone()),
                    });
                    standing.extend(lines);
                } else {
                    let stands = *revisions.keys().next_back()?;
                    conflicts.extend(new.iter().map(|turn| Conflict::LostTurn {
                        store: store.clone(),
                        revision: stands,
                        turn: (*turn).to_owned(),
                    }));
                }
                known.append(&mut new);
            }
        }
        let first = *standing.first()?;
        let mut join = Join {
            turn: None,
            conflicts,
            contested: BTreeSet::new(),
        };
        let mut joined: Vec<Turn> = turns
            .into_iter()
            .map(|(id, stated)| join.turn(id, stated))
            .collect();
        sort(&mut joined, &orders);
        let created = standing.iter().filter_map(|line| line.created.as_ref());
        let rank = |time: &&CloudTime| time.source.as_deref() == Some("local");
        let best = created.clone().map(|time| rank(&time)).min();
        let created = join.one(
            "created",
            created.filter(|time| Some(rank(time)) == best).cloned(),
        );
        let mut session = Self {
            provider: first.provider,
            session: first.session.clone(),
            stores: summary,
            created,
            projects: standing
                .iter()
                .filter_map(|line| line.project.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            repository: join.repository(&standing),
            base: join.one("base", standing.iter().filter_map(|line| line.base.clone())),
            turns: joined,
            activity: join.last(
                "activity",
                standing
                    .iter()
                    .filter_map(|line| line.activity.as_ref())
                    .map(|activity| (seen(activity.observed.as_ref()), activity.clone())),
            ),
            deliveries: join.deliveries(&standing),
            counted: Counted::Nothing,
            gaps: Gaps::new(),
            conflicts: Vec::new(),
        };
        session.counted = counted(&session.turns, &orders);
        let missing = [
            ("created", session.created.is_none()),
            ("project", session.projects.is_empty()),
            ("repository", session.repository.is_none()),
            ("base", session.base.is_none()),
            ("turns", session.turns.is_empty()),
            ("activity", session.activity.is_none()),
            ("deliveries", session.deliveries.is_empty()),
        ];
        session.gaps = join.gaps(
            standing.iter().map(|line| (line.as_of, &line.gaps)),
            &missing,
        );
        session.conflicts = join.conflicts;
        Some(session)
    }
}

fn seen(time: Option<&CloudTime>) -> Option<Timestamp> {
    time.map(|time| time.at)
}

/// Orders turns by their first known time. One without any follows the turn
/// its line lists before it.
fn sort(turns: &mut [Turn], orders: &BTreeSet<Vec<String>>) {
    let first = |turn: &Turn| {
        [&turn.requested, &turn.accepted, &turn.started, &turn.ended]
            .into_iter()
            .find_map(|time| seen(time.as_ref()))
    };
    let times: BTreeMap<&str, Option<Timestamp>> = turns
        .iter()
        .map(|turn| (turn.id.as_str(), first(turn)))
        .collect();
    let mut places = BTreeMap::<String, (Option<Timestamp>, usize)>::new();
    for order in orders {
        let mut before = None;
        for (place, id) in order.iter().enumerate() {
            before = times.get(id.as_str()).copied().flatten().or(before);
            let here = (before, place);
            places
                .entry(id.clone())
                .and_modify(|other| *other = (*other).max(here))
                .or_insert(here);
        }
    }
    turns.sort_by(|a, b| {
        let place = |turn: &Turn| places.get(&turn.id).copied();
        place(a).cmp(&place(b)).then_with(|| a.id.cmp(&b.id))
    });
}

/// Joins statements about one thing and collects what they disagree about.
struct Join {
    turn: Option<String>,
    conflicts: Vec<Conflict>,
    /// The fields of the thing being joined that have a conflict.
    contested: BTreeSet<String>,
}

impl Join {
    fn conflict(&mut self, field: &str, stated: Vec<Json>) {
        self.contested.insert(field.to_owned());
        self.conflicts.push(Conflict::Field {
            turn: self.turn.clone(),
            field: field.to_owned(),
            stated,
        });
    }

    /// The one value stated. Several are a conflict, and none stands.
    fn one<T: Ord + Serialize>(
        &mut self,
        field: &str,
        stated: impl IntoIterator<Item = T>,
    ) -> Option<T> {
        let mut values: BTreeSet<T> = stated.into_iter().collect();
        if values.len() > 1 {
            self.conflict(
                field,
                values
                    .iter()
                    .map(|value| serde_json::json!(value))
                    .collect(),
            );
            return None;
        }
        values.pop_first()
    }

    /// The value observed last. Those observed at one time have to agree.
    fn last<T: Ord + Serialize>(
        &mut self,
        field: &str,
        stated: impl IntoIterator<Item = (Option<Timestamp>, T)>,
    ) -> Option<T> {
        let stated: Vec<(Option<Timestamp>, T)> = stated.into_iter().collect();
        let last = stated.iter().map(|(at, _)| *at).max()?;
        self.one(
            field,
            stated
                .into_iter()
                .filter(|(at, _)| *at == last)
                .map(|(_, value)| value),
        )
    }

    /// The reasons for the fields that stay missing, from the line written
    /// last that gives one. A field in conflict is missing for that reason.
    fn gaps<'g>(
        &mut self,
        stated: impl Iterator<Item = (Option<Timestamp>, &'g Gaps)>,
        missing: &[(&str, bool)],
    ) -> Gaps {
        let mut stated: Vec<(Option<Timestamp>, &Gaps)> = stated.collect();
        stated.sort();
        let mut gaps = Gaps::new();
        for (_, reasons) in stated {
            gaps.extend(
                reasons
                    .iter()
                    .map(|(f, reason)| (f.clone(), reason.clone())),
            );
        }
        for (field, missing) in missing {
            if !missing {
                gaps.remove(*field);
            }
        }
        for field in std::mem::take(&mut self.contested) {
            gaps.insert(field, "conflict".to_owned());
        }
        gaps
    }

    fn repository(&mut self, lines: &[&Line]) -> Option<String> {
        // GitHub reads a name in any case.
        let mut stated = BTreeMap::<String, &String>::new();
        for repository in lines.iter().filter_map(|line| line.repository.as_ref()) {
            stated
                .entry(repository.to_lowercase())
                .and_modify(|kept| *kept = (*kept).min(repository))
                .or_insert(repository);
        }
        self.one("repository", stated.into_values().cloned())
    }

    fn turn(&mut self, id: &str, stated: Vec<Stated<'_, Turn>>) -> Turn {
        self.turn = Some(id.to_owned());
        let turns: Vec<&Turn> = stated.iter().map(|stated| stated.value).collect();
        let accepted = |turn: &&Turn| turn.submission.as_deref() == Some("accepted");
        macro_rules! one {
            ($name:literal, $($field:tt)+) => {
                self.one($name, turns.iter().filter_map(|turn| turn.$($field)+.clone()))
            };
        }
        let mut turn = Turn {
            id: id.to_owned(),
            kind: one!("kind", kind),
            // An answer that arrived settles what was uncertain without it.
            submission: match turns.iter().find(|turn| accepted(turn)) {
                Some(turn) => turn.submission.clone(),
                None => one!("submission", submission),
            },
            outcome: one!("outcome", outcome),
            requested: one!("times.requested", requested),
            accepted: one!("times.accepted", accepted),
            started: one!("times.started", started),
            ended: one!("times.ended", ended),
            requested_model: one!("model.requested", requested_model),
            observed_model: one!("model.observed", observed_model),
            requested_effort: one!("effort.requested", requested_effort),
            observed_effort: one!("effort.observed", observed_effort),
            launched_by: one!("launched_by", launched_by),
            provider_ref: one!("provider_ref", provider_ref),
            usage: self.receipt(
                turns
                    .iter()
                    .filter_map(|turn| turn.usage.as_ref())
                    .collect(),
            ),
            amounts: self
                .one(
                    "amounts",
                    turns
                        .iter()
                        .map(|turn| turn.amounts.iter().collect::<BTreeSet<_>>())
                        .filter(|amounts| !amounts.is_empty()),
                )
                .map(|amounts| amounts.into_iter().cloned().collect())
                .unwrap_or_default(),
            gaps: Gaps::new(),
        };
        let missing = [
            ("kind", turn.kind.is_none()),
            ("submission", turn.submission.is_none()),
            ("outcome", turn.outcome.is_none()),
            ("times.requested", turn.requested.is_none()),
            ("times.accepted", turn.accepted.is_none()),
            ("times.started", turn.started.is_none()),
            ("times.ended", turn.ended.is_none()),
            ("model.requested", turn.requested_model.is_none()),
            ("model.observed", turn.observed_model.is_none()),
            ("effort.requested", turn.requested_effort.is_none()),
            ("effort.observed", turn.observed_effort.is_none()),
            ("launched_by", turn.launched_by.is_none()),
            ("provider_ref", turn.provider_ref.is_none()),
            ("usage", turn.usage.is_none()),
            ("amounts", turn.amounts.is_empty()),
        ];
        turn.gaps = self.gaps(
            stated
                .iter()
                .map(|stated| (stated.as_of, &stated.value.gaps)),
            &missing,
        );
        self.turn = None;
        turn
    }

    /// Receipts agree when their scope and counters do. A relation one of
    /// them knows completes the others.
    fn receipt(&mut self, stated: Vec<&Receipt>) -> Option<Receipt> {
        let mut receipt = (*stated.first()?).clone();
        let same =
            |other: &&Receipt| other.scope == receipt.scope && other.counters == receipt.counters;
        if !stated.iter().all(same) {
            let different: BTreeSet<&Receipt> = stated.into_iter().collect();
            self.conflict(
                "usage",
                different.iter().map(|r| serde_json::json!(r)).collect(),
            );
            return None;
        }
        for (counter, total) in stated.iter().flat_map(|other| &other.included_in) {
            let known = receipt
                .included_in
                .entry(counter.clone())
                .or_insert_with(|| total.clone());
            if known == "unknown" {
                known.clone_from(total);
            } else if total != "unknown" && known != total {
                "unknown".clone_into(known);
                self.conflict(
                    &format!("usage.included_in.{counter}"),
                    stated
                        .iter()
                        .filter_map(|other| other.included_in.get(counter))
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .map(|total| serde_json::json!(total))
                        .collect(),
                );
                break;
            }
        }
        Some(receipt)
    }

    /// Each branch once. What was found there is the last observation, with
    /// its own time; what an observation leaves out comes from others.
    fn deliveries(&mut self, lines: &[&Line]) -> Vec<Delivery> {
        let mut branches = BTreeMap::<&str, Vec<(Option<Timestamp>, &Delivery)>>::new();
        for line in lines {
            for delivery in &line.deliveries {
                branches
                    .entry(&delivery.branch)
                    .or_default()
                    .push((line.as_of, delivery));
            }
        }
        let mut joined: Vec<Delivery> = Vec::new();
        for (branch, stated) in branches {
            let field = |name: &str| format!("deliveries.{branch}.{name}");
            let all = || stated.iter().map(|(_, delivery)| *delivery);
            let found = self.last(
                &field("head"),
                all().filter_map(|delivery| {
                    let observed = delivery.observed.clone()?;
                    let found = (observed.at, delivery.head.clone(), delivery.changed);
                    Some((Some(observed.at), found))
                }),
            );
            let (head, changed) = found.map_or((None, None), |(_, head, changed)| (head, changed));
            joined.push(Delivery {
                branch: branch.to_owned(),
                // The launch request is the earlier and stronger claim.
                claimed_by: all().filter_map(|d| d.claimed_by.clone()).max(),
                before: self.one(&field("before"), all().filter_map(|d| d.before.clone())),
                head,
                changed,
                observed: all().filter_map(|d| d.observed.clone()).max(),
                last_change: self.last(
                    &field("last_change"),
                    all().filter_map(|delivery| {
                        let change = delivery.last_change.clone()?;
                        Some((seen(change.observed.as_ref()), change))
                    }),
                ),
                pull_request: self.last(
                    &field("pull_request"),
                    stated.iter().filter_map(|(as_of, delivery)| {
                        let pull: PullRequest = delivery.pull_request.clone()?;
                        Some((seen(delivery.observed.as_ref()).or(*as_of), pull))
                    }),
                ),
                checks: self.last(
                    &field("checks"),
                    all().filter_map(|delivery| {
                        let checks = delivery.checks.clone()?;
                        Some((seen(checks.observed.as_ref()), checks))
                    }),
                ),
            });
        }
        joined
    }
}
