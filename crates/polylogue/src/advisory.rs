//! Optional file pointers. Selection uses the annotation query and
//! delivery history; only uncommitted coordination lives in memory.
use crate::brief::PreparedBrief;
use crate::daemon::{query, scope::SharedSessionsByDirectory};
use polylogue_model::user::LeftOut;
use polylogue_model::{Reference, SessionId, Timestamp, annotation::LinkRole};
use polylogue_store::{Reader, StoreError};
use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

pub const BUDGET: Duration = Duration::from_millis(20);
const COOLDOWN_MS: i64 = 600_000;

/// Each recipient session's advisory cooldown, and the sessions an advisory
/// is being prepared for. The lock is held only to look and mark, never
/// while an advisory is prepared, so sessions never wait on each other.
#[derive(Default)]
pub struct Cooldowns(Mutex<AdvisoryLog>);

#[derive(Default)]
struct AdvisoryLog {
    /// When each session last had an advisory recorded.
    delivered: HashMap<String, i64>,
    /// Sessions with an advisory being prepared now.
    preparing: HashSet<String>,
}

impl Cooldowns {
    fn advised(&self) -> MutexGuard<'_, AdvisoryLog> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes `session`'s turn for one advisory: `None` within its cooldown
    /// or while another advisory is being prepared for it.
    pub fn reserve(&self, session: &SessionId, now: i64) -> Option<Reservation<'_>> {
        let mut advised = self.advised();
        advised
            .delivered
            .retain(|_, at| now.saturating_sub(*at) < COOLDOWN_MS);
        let session = session.to_string();
        if advised.delivered.contains_key(&session) || !advised.preparing.insert(session.clone()) {
            return None;
        }
        Some(Reservation {
            cooldowns: self,
            session,
        })
    }
}

/// One session's turn for an advisory, released when dropped.
pub struct Reservation<'a> {
    cooldowns: &'a Cooldowns,
    session: String,
}

impl Reservation<'_> {
    /// The advisory was recorded at `at`: its session's cooldown starts.
    pub fn delivered(&self, at: i64) {
        self.cooldowns
            .advised()
            .delivered
            .insert(self.session.clone(), at);
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.cooldowns.advised().preparing.remove(&self.session);
    }
}

pub fn empty() -> PreparedBrief {
    PreparedBrief {
        event: polylogue_model::DeliveryEvent::Advice,
        text: String::new(),
        refs: Vec::new(),
        left_out: Vec::new(),
        search_summary: None,
        empty: true,
        next: None,
    }
}

pub fn paths(prompt: &str) -> Vec<PathBuf> {
    prompt
        .split_whitespace()
        .filter_map(|word| {
            let word = word
                .trim_matches(|c: char| "`\"'()[]{},;!?".contains(c))
                .trim_end_matches('.');
            if word.contains("://")
                || !(word.contains('/') || Path::new(word).extension().is_some())
            {
                return None;
            }
            Some(PathBuf::from(word))
        })
        .collect()
}

fn normalize(path: &Path) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    return None;
                }
            }
            component => out.push(component.as_os_str()),
        }
    }
    (!out.as_os_str().is_empty()).then_some(out)
}

fn matches_file(
    path: &str,
    tokens: &[PathBuf],
    cwd: &Path,
    links: &[polylogue_model::annotation::AnnotationLink],
    repos: &[String],
) -> bool {
    let Some(target) = normalize(Path::new(path)) else {
        return false;
    };
    for token in tokens {
        let Some(absolute) = normalize(&cwd.join(token)) else {
            continue;
        };
        if target.is_absolute() {
            if absolute == target {
                return true;
            }
            continue;
        }
        for link in links
            .iter()
            .filter(|link| matches!(link.role, LinkRole::Scope | LinkRole::About))
        {
            match &link.reference {
                Reference::Cwd(base) => {
                    let Some(base) = normalize(Path::new(base)) else {
                        continue;
                    };
                    if base.is_absolute()
                        && cwd.starts_with(&base)
                        && normalize(&base.join(&target)).as_ref() == Some(&absolute)
                    {
                        return true;
                    }
                }
                Reference::Repo(repo)
                    if repos.contains(repo)
                        && !token.is_absolute()
                        && normalize(token).as_ref() == Some(&target) =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

fn already_given(
    reader: &Reader<'_>,
    session: &SessionId,
    reference: &Reference,
    target: &Reference,
    context: &Arc<polylogue_reading::operation::Context>,
) -> Result<bool, StoreError> {
    // This recipient is a typed identity supplied by the hook, not an
    // archive prefix: the first prompt can precede provider capture.
    let text = format!(
        "deliveries where event:advice bytes > 0 text(recipient) = {} refs:{} refs:{}",
        query::annotations::quoted(&session.to_string()),
        query::annotations::quoted(&reference.to_string()),
        query::annotations::quoted(&target.to_string())
    );
    let reference = reference.to_string();
    let target = target.to_string();
    let mut cursor = None;
    loop {
        let page = query::run(
            reader,
            query::QueryRequest {
                cursor: cursor.as_deref(),
                fields: &["id".into()],
                ..query::QueryRequest::new(&text, Arc::clone(context))
            },
        )
        .and_then(|answer| answer.value.into_rows())
        .map_err(|failure| query::annotations::store_error(&failure, &text))?;
        // History that cannot be read whole may hold this pair: a pair is
        // offered once, so an unknown answer offers nothing.
        if !page.incomplete.is_empty() || !page.notes.is_empty() {
            return Ok(true);
        }
        for row in page.rows {
            let id = row
                .get("id")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    StoreError::internal("advisory history lacks a delivery identity")
                })?;
            let refs = reader
                .delivery_refs(id)?
                .ok_or_else(|| StoreError::internal("advisory history changed while reading"))?;
            if refs.iter().any(|found| found == &reference)
                && refs.iter().any(|found| found == &target)
            {
                return Ok(true);
            }
        }
        match page.next {
            Some(next) => cursor = Some(next),
            None => return Ok(false),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prepare(
    reader: &Reader<'_>,
    scope: &SharedSessionsByDirectory,
    prompt: &str,
    cwd: &Path,
    session: &SessionId,
    delivery: &str,
    pending: &[Vec<String>],
    context: &Arc<polylogue_reading::operation::Context>,
) -> Result<PreparedBrief, StoreError> {
    let tokens = paths(prompt);
    if tokens.is_empty() {
        return Ok(empty());
    }
    let Some(cwd) = normalize(cwd).filter(|cwd| cwd.is_absolute()) else {
        return Ok(empty());
    };
    let Some(repos) =
        scope.try_read(|index| index.repos_under(&[cwd.to_string_lossy().into_owned()]))
    else {
        return Ok(PreparedBrief {
            left_out: vec![LeftOut {
                item: "advisories".into(),
                reason: "scope index could not be read".into(),
            }],
            ..empty()
        });
    };
    let now: Timestamp = context.clock.now.into();
    // The query decides current revisions and the operator's latest judgment of a revision.
    let candidates = query::annotations::ids(
        reader,
        "(kind:decision OR kind:correction) judged:accepted current:true text(about) ~ \"file:\" | sort by created_at desc, id",
        context,
    )?;
    for reference in candidates {
        reader.check()?;
        if !reader.annotation_is_unexpired(&reference, now)? {
            continue;
        }
        let Some(note) = reader.annotation(&reference)? else {
            continue;
        };
        let about = query::annotations::about(&[Reference::Annotation(reference.clone())]);
        let judgments = query::annotations::ids(
            reader,
            &format!("kind:judgment author:operator {about} | sort by created_at desc, id desc"),
            context,
        )?;
        let Some(judgment) = judgments.first() else {
            continue;
        };
        if !reader.annotation_is_unexpired(judgment, now)? {
            continue;
        }
        reader.check()?;
        let reference = Reference::Annotation(reference);
        let stored_reference = reference.to_string();
        let mut selected = None;
        for link in &note.fact.links {
            if link.role != LinkRole::About {
                continue;
            }
            let Reference::File { path, .. } = &link.reference else {
                continue;
            };
            if matches_file(path, &tokens, &cwd, &note.fact.links, &repos)
                && !pending.iter().any(|refs| {
                    refs.contains(&stored_reference) && refs.contains(&link.reference.to_string())
                })
                && !already_given(reader, session, &reference, &link.reference, context)?
            {
                selected = Some(&link.reference);
                break;
            }
        }
        let Some(target) = selected else {
            continue;
        };
        let pointer = serde_json::json!({"target": target.to_string(), "read": format!("polylogue {} read", polylogue_render::shell_quote(&reference.to_string()))});
        let text = format!(
            "[polylogue advice delivery:{}] Operator-judged {}: {}\n",
            polylogue_render::terminal::escape(delivery),
            note.fact.kind.as_str(),
            crate::brief::archive_json(&pointer)
        );
        return Ok(PreparedBrief {
            event: polylogue_model::DeliveryEvent::Advice,
            text,
            refs: vec![stored_reference, target.to_string()],
            left_out: Vec::new(),
            search_summary: None,
            empty: false,
            next: None,
        });
    }
    Ok(empty())
}

#[cfg(test)]
pub(crate) mod tests;
