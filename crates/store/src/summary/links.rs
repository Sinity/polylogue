//! Issue references in tool output, and the commits and
//! pull requests a session's commands made (from the output of `git commit` and
//! `gh pr create`), and the pages the session says it has. A session's live task never comes from here: a command's
//! name or arguments establish no task (`polylogue_model::live`).
//!
//! A fold over the session's finished calls in session order: a commit's
//! evidence is the first call in that order to report it. The fold keeps no
//! state: each run finds the links of the rows it reads, and its write
//! replaces the links found after its start (`row_key`), so a link found
//! before keeps its earlier evidence.

use super::Output;
use super::ordered::{Context, Key, OrderedSummary, ResumeCheck, SessionRow};
use crate::Result;
use crate::row::{Rows as _, row};
use polylogue_model::command::{PipelineCommand, effective_commands};
use polylogue_model::{Block, Json, JsonExt as _};
use rusqlite::{Connection, params};
use std::collections::BTreeMap;

pub(crate) struct Links;

/// The links the calls of a run's rows made, each with the row that first
/// reported it.
#[derive(Debug, Default, Clone)]
pub(crate) struct CallLinks {
    /// Each commit hash a call reported, with the first such call's block.
    commits: BTreeMap<String, (i64, Key)>,
    issues: BTreeMap<(String, i64), (i64, Key)>,
    /// Each pull request a call created: `(owner/repo, number, url)`.
    pulls: BTreeMap<(String, i64, String), Key>,
    /// Each page the session says it has.
    urls: BTreeMap<String, Key>,
}

impl CallLinks {
    pub(super) fn first_row(&self) -> Option<&Key> {
        self.commits
            .values()
            .chain(self.issues.values())
            .map(|(_, key)| key)
            .chain(self.pulls.values())
            .chain(self.urls.values())
            .min()
    }

    #[cfg(test)]
    pub(crate) fn commits(&self) -> &BTreeMap<String, (i64, Key)> {
        &self.commits
    }
}

impl OrderedSummary for Links {
    type State = ();
    const NAME: &'static str = "links";
    const VERSION: i64 = 5;

    fn step(
        _: &mut (),
        row: &SessionRow,
        cx: &Context<'_>,
        out: &mut Output,
    ) -> Result<ResumeCheck> {
        let m = match row {
            SessionRow::Message(m) => m,
            SessionRow::Event(e) => {
                if e.kind == polylogue_model::SESSION_URL_EVENT
                    && let Some(url) = cx.json::<Json>(e.data)?.str("url")
                {
                    let urls = &mut out.links.get_or_insert_default().urls;
                    urls.entry(url.to_owned()).or_insert_with(|| e.key.clone());
                }
                return Ok(ResumeCheck::Continue);
            }
        };
        let state = out.links.get_or_insert_default();
        for call in &m.calls {
            if !call.paired {
                continue;
            }
            let Some(output) = result(cx, call.pk)? else {
                continue;
            };
            for issue in issues(&output) {
                state
                    .issues
                    .entry(issue)
                    .or_insert_with(|| (call.block_pk, m.key.clone()));
            }
            let Some(command) = call.command.as_deref().filter(|_| call.outcome == "ok") else {
                continue;
            };
            let stages = effective_commands(command);
            for stage in &stages {
                match (stage.program.as_str(), stage.subcommand()) {
                    ("git", Some("commit")) => {
                        for hash in committed(&output) {
                            state
                                .commits
                                .entry(hash)
                                .or_insert((call.block_pk, m.key.clone()));
                        }
                    }
                    ("gh", Some("pr")) if is_create(stage) => {
                        for pull in pull_requests(&output) {
                            state.pulls.entry(pull).or_insert_with(|| m.key.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(ResumeCheck::Continue)
    }

    fn end(_: &(), _: &Context<'_>, out: &mut Output) -> Result<()> {
        out.links.get_or_insert_default();
        Ok(())
    }
}

row! {
    pub(crate) struct ResultBody {
        plain_text: bool,
        group_id: i64,
        start: i64,
        length: i64,
    }
    statements {
        const FOR_CALL = "SELECT rt.group_id IS NOT NULL AS plain_text,
                coalesce(rt.group_id, rb.content_group) AS group_id,
                coalesce(rt.start, rb.content_start) AS start,
                coalesce(rt.length, rb.content_length) AS length
            FROM tool_call t
            JOIN message rm ON rm.id=t.result_message_id AND rm.session_pk=t.session_pk
            JOIN block rb ON rb.message_pk=rm.pk AND rb.position=t.result_position
            LEFT JOIN text rt ON rt.id=rb.text_id
            WHERE t.pk=?1 AND (rt.group_id IS NOT NULL OR rb.content_group IS NOT NULL)";
    }
}

/// The stored output of a call, including references in failure text.
fn result(cx: &Context<'_>, call_pk: i64) -> Result<Option<String>> {
    let Some(body) = cx.conn.maybe(&ResultBody::FOR_CALL, [call_pk])? else {
        return Ok(None);
    };
    let at = crate::content::ContentRange {
        group: body.group_id,
        start: body.start,
        length: body.length,
    };
    if body.plain_text {
        return cx.text(at).map(Some);
    }
    match cx.json::<Block>(at)? {
        Block::ToolResult { output, .. } => Ok(output),
        _ => Ok(None),
    }
}

/// `[branch abc1234] subject` lines of `git commit` output.
pub(crate) fn committed(output: &str) -> Vec<String> {
    output
        .lines()
        .filter_map(|l| {
            let inner = l.trim().strip_prefix('[')?.split_once(']')?.0;
            let hash = inner.rsplit(' ').next()?;
            (hash.len() >= 7 && hash.chars().all(|c| c.is_ascii_hexdigit()))
                .then(|| hash.to_ascii_lowercase())
        })
        .collect()
}

/// Pull request URLs in `gh pr create` output: `(owner/repo, number, url)`.
/// The URL is the pull request's own, so a link does not depend on which
/// mention of it (a `/files` suffix, trailing punctuation) was read first.
fn pull_requests(output: &str) -> Vec<(String, i64, String)> {
    output
        .split_whitespace()
        .filter_map(|w| {
            let rest = w.strip_prefix("https://github.com/")?;
            let mut parts = rest.split('/');
            let (owner, repo, pull, number) =
                (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
            let n: i64 = number
                .trim_end_matches(|c: char| !c.is_ascii_digit())
                .parse()
                .ok()?;
            (pull == "pull").then(|| {
                let repo = format!("{owner}/{repo}");
                let url = format!("https://github.com/{repo}/pull/{n}");
                (repo, n, url)
            })
        })
        .collect()
}

/// Compare only the portion being replayed. Keep earlier evidence and
/// other producers' rows. Finish the read before changing the same table.
fn withdraw<P: rusqlite::Params>(
    tx: &Connection,
    session_pk: i64,
    after: &Key,
    select: &str,
    delete: &str,
    stale: impl Fn(&rusqlite::Row<'_>) -> rusqlite::Result<Option<P>>,
) -> Result<()> {
    let removed = tx
        .prepare_cached(select)?
        .query_map(params![session_pk, after.0], stale)?
        .filter_map(|row| row.transpose())
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if !removed.is_empty() {
        let mut statement = tx.prepare_cached(delete)?;
        for key in removed {
            statement.execute(key)?;
        }
    }
    Ok(())
}

/// Replaces the links this summary found for the session after `after`
/// (the row a run started after) with `found`; those found before stay.
pub(super) fn apply(
    tx: &Connection,
    session_pk: i64,
    after: &Key,
    found: &CallLinks,
) -> Result<()> {
    withdraw(
        tx,
        session_pk,
        after,
        "SELECT commit_hash, evidence_block_pk, row_key FROM commit_link
         WHERE session_pk=?1 AND evidence='commit-output' AND row_key>?2",
        "DELETE FROM commit_link WHERE session_pk=?1 AND commit_hash=?2",
        |r| {
            let hash: String = r.get(0)?;
            let block: Option<i64> = r.get(1)?;
            let at = Key(r.get(2)?);
            let kept = found
                .commits
                .get(&hash)
                .is_some_and(|(b, k)| Some(*b) == block && *k == at);
            Ok((!kept).then_some((session_pk, hash)))
        },
    )?;
    withdraw(
        tx,
        session_pk,
        after,
        "SELECT repo, number, url, row_key FROM pull_request_link
         WHERE session_pk=?1 AND evidence='gh-output' AND row_key>?2",
        "DELETE FROM pull_request_link WHERE session_pk=?1 AND repo=?2 AND number=?3",
        |r| {
            let repo: String = r.get(0)?;
            let number: i64 = r.get(1)?;
            let url: Option<String> = r.get(2)?;
            let at = Key(r.get(3)?);
            let kept =
                url.is_some_and(|url| found.pulls.get(&(repo.clone(), number, url)) == Some(&at));
            Ok((!kept).then_some((session_pk, repo, number)))
        },
    )?;
    withdraw(
        tx,
        session_pk,
        after,
        "SELECT repo, number, evidence_block_pk, row_key FROM issue_link
         WHERE session_pk=?1 AND row_key>?2",
        "DELETE FROM issue_link WHERE session_pk=?1 AND repo=?2 AND number=?3",
        |r| {
            let key: (String, i64) = (r.get(0)?, r.get(1)?);
            let kept = found.issues.get(&key) == Some(&(r.get(2)?, Key(r.get(3)?)));
            Ok((!kept).then_some((session_pk, key.0, key.1)))
        },
    )?;
    withdraw(
        tx,
        session_pk,
        after,
        "SELECT url, row_key FROM session_url WHERE session_pk=?1 AND row_key>?2",
        "DELETE FROM session_url WHERE session_pk=?1 AND url=?2",
        |r| {
            let url: String = r.get(0)?;
            let kept = found.urls.get(&url) == Some(&Key(r.get(1)?));
            Ok((!kept).then_some((session_pk, url)))
        },
    )?;
    let mut url = tx.prepare_cached(
        "INSERT OR IGNORE INTO session_url(session_pk, url, row_key) VALUES (?1, ?2, ?3)",
    )?;
    for (page, at) in &found.urls {
        url.execute(params![session_pk, page, at.0])?;
    }
    let mut issue = tx.prepare_cached(
        "INSERT INTO issue_link(session_pk,repo,number,evidence_block_pk,row_key)
        VALUES (?1,?2,?3,?4,?5) ON CONFLICT(session_pk,repo,number) DO NOTHING",
    )?;
    for ((repo, n), (block, at)) in &found.issues {
        issue.execute(params![session_pk, repo, n, block, at.0])?;
    }
    let mut commit = tx.prepare_cached(
        "INSERT INTO commit_link(session_pk, commit_hash, evidence_block_pk, evidence, row_key)
         VALUES (?1, ?2, ?3, 'commit-output', ?4) ON CONFLICT(session_pk, commit_hash) DO NOTHING",
    )?;
    for (hash, (block, at)) in &found.commits {
        commit.execute(params![session_pk, hash, block, at.0])?;
    }
    let mut pull = tx.prepare_cached(
        "INSERT OR IGNORE INTO pull_request_link(session_pk, repo, number, url, evidence, row_key)
         VALUES (?1, ?2, ?3, ?4, 'gh-output', ?5)",
    )?;
    for ((repo, n, url), at) in &found.pulls {
        pull.execute(params![session_pk, repo, n, url, at.0])?;
    }
    Ok(())
}

fn is_create(stage: &PipelineCommand) -> bool {
    stage.operands().first().is_some_and(|o| o == "create")
}

fn issues(output: &str) -> impl Iterator<Item = (String, i64)> + '_ {
    output
        .match_indices("https://github.com/")
        .filter_map(|(index, prefix)| {
            let mut parts = output[index + prefix.len()..].split('/');
            let owner = parts.next()?;
            let repo = parts.next()?;
            if parts.next()? != "issues"
                || [owner, repo].iter().any(|s| {
                    s.is_empty()
                        || !s
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
                })
            {
                return None;
            }
            let tail = parts.next()?;
            let end = tail
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(tail.len());
            if tail[end..].starts_with(|c: char| c.is_alphanumeric() || c == '_') {
                return None;
            }
            let n = tail[..end].parse::<i64>().ok()?;
            (n > 0).then(|| (format!("{owner}/{repo}").to_ascii_lowercase(), n))
        })
}

#[cfg(test)]
mod tests;
