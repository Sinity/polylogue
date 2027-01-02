//! Issue references in tool output, and the commits and
//! pull requests a session's commands made (from the output of `git commit` and
//! `gh pr create`), and the pages the session says it has. A session's live task never comes from here: a command's
//! name or arguments establish no task (`polylogue_model::live`).
//!
//! Read only page events and paired outputs from the same key used to
//! withdraw stale evidence. A rule change starts before every row, even
//! when the ordered summaries can resume later or need no work at all.

use super::ordered::{Context, Key};
use super::{Impact, Kind, Output, Summary};
use crate::Result;
use crate::row::{Rows as _, row};
use polylogue_model::command::PipelineCommand;
use polylogue_model::{Block, Json, JsonExt as _};
use rusqlite::{Connection, params};
use std::collections::BTreeMap;

pub(super) const SUMMARY: Summary = Summary {
    name: "links",
    version: 5,
    kind: Kind::Suffix(compute),
};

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
}

/// The two kinds of evidence never compete for the same key. Within each
/// query the first occurrence wins, including ties on session_order.
fn compute(conn: &Connection, pk: i64, out: &mut Output, impact: Impact) -> Result<()> {
    let from = &impact.from;
    let cx = Context::new(conn, pk);
    let mut found = CallLinks::default();
    let mut urls = conn.prepare_cached(
        "SELECT e.session_order,e.id,s.content_group,s.content_start+s.content_length,s.data_length
         FROM event e INDEXED BY event_session_order
         JOIN event_parse s ON s.pk=e.statement_pk
         WHERE e.session_pk=?1 AND (e.session_order,e.id)>=(?2,?3) AND e.kind=?4
         ORDER BY e.session_order,e.id",
    )?;
    let mut events = urls.query(params![
        pk,
        from.order(),
        from.id(),
        polylogue_model::SESSION_URL_EVENT
    ])?;
    while let Some(row) = events.next()? {
        let data = cx.json::<Json>(crate::content::ContentRange {
            group: row.get(2)?,
            start: row.get(3)?,
            length: row.get(4)?,
        })?;
        if let Some(url) = data.str("url") {
            found.urls.entry(url.to_owned()).or_insert(Key::event(
                &row.get::<_, Vec<u8>>(0)?,
                &row.get::<_, String>(1)?,
            ));
        }
    }
    if let Some(from) = &impact.message_from {
        let _flow = conn.each(
            &ResultBody::AFTER,
            params![pk, from.order(), from.id()],
            |body| {
                let Some(output) = body.output(&cx)? else {
                    return Ok(std::ops::ControlFlow::Continue(()));
                };
                let key = Key::message(&body.session_order, &body.id);
                for issue in issues(&output) {
                    found
                        .issues
                        .entry(issue)
                        .or_insert_with(|| (body.call_block_pk, key.clone()));
                }
                if let Some(command) = body.successful_command {
                    let command = polylogue_model::command::Invocation::from(command);
                    // Only parse a shell command when its output actually
                    // offers evidence. Compound commands share this parse.
                    let hashes = committed(&output);
                    if !hashes.is_empty()
                        && command.effective().iter().any(|stage| {
                            stage.program == "git" && stage.subcommand() == Some("commit")
                        })
                    {
                        for hash in hashes {
                            found
                                .commits
                                .entry(hash)
                                .or_insert_with(|| (body.call_block_pk, key.clone()));
                        }
                    }
                    let pulls = pull_requests(&output);
                    if !pulls.is_empty() && command.effective().iter().any(is_create) {
                        for pull in pulls {
                            found.pulls.entry(pull).or_insert_with(|| key.clone());
                        }
                    }
                }
                Ok(std::ops::ControlFlow::Continue(()))
            },
        )?;
    }
    out.links = Some((impact, found));
    Ok(())
}

// Drive the range from message_session even for a tiny append to a long
// session. An in-progress background call has no usable paired output.
row! {
    pub(crate) struct ResultBody {
        session_order: Vec<u8>,
        id: String,
        call_block_pk: i64,
        successful_command: Option<String>,
        plain_text: bool,
        group_id: i64,
        start: i64,
        length: i64,
    }
    statements {
        const AFTER = "SELECT m.session_order, m.id, t.call_block_pk,
                CASE WHEN t.outcome='ok' THEN t.command END AS successful_command,
                rt.group_id IS NOT NULL AS plain_text,
                coalesce(rt.group_id, rb.content_group) AS group_id,
                coalesce(rt.start, rb.content_start) AS start,
                coalesce(rt.length, rb.content_length) AS length
            FROM message m INDEXED BY message_session
            CROSS JOIN block b ON b.message_pk=m.pk AND b.kind='tool_call'
            CROSS JOIN tool_call t ON t.call_block_pk=b.pk AND t.session_pk=m.session_pk
            CROSS JOIN message rm ON rm.id=t.result_message_id AND rm.session_pk=t.session_pk
            CROSS JOIN block rb ON rb.message_pk=rm.pk AND rb.position=t.result_position
            LEFT JOIN text rt ON rt.id=rb.text_id
            WHERE m.session_pk=?1 AND (m.session_order,m.id)>=(?2,?3)
              AND t.outcome_reason IS NOT 'running_in_background'
            ORDER BY m.session_order,m.id,b.position";
    }
}

impl ResultBody {
    fn output(&self, cx: &Context<'_>) -> Result<Option<String>> {
        let at = crate::content::ContentRange {
            group: self.group_id,
            start: self.start,
            length: self.length,
        };
        if self.plain_text {
            return cx.text(at).map(Some);
        }
        match cx.json::<Block>(at)? {
            Block::ToolResult { output, .. } => Ok(output),
            _ => Ok(None),
        }
    }
}

/// `[branch abc1234] subject` lines of `git commit` output.
pub(crate) fn committed(output: &str) -> Vec<String> {
    if !output.contains('[') {
        return Vec::new();
    }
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
    if !output.contains("/pull/") {
        return Vec::new();
    }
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
    from: &Key,
    select: &str,
    delete: &str,
    stale: impl Fn(&rusqlite::Row<'_>) -> rusqlite::Result<Option<P>>,
) -> Result<()> {
    let removed = tx
        .prepare_cached(select)?
        .query_map(params![session_pk, from.0], stale)?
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

/// Replace evidence from the first affected key. Earlier evidence stays.
pub(super) fn apply(
    tx: &Connection,
    session_pk: i64,
    impact: &Impact,
    found: &CallLinks,
) -> Result<()> {
    if let Some(from) = &impact.message_from {
        withdraw(
            tx,
            session_pk,
            from,
            "SELECT commit_hash, evidence_block_pk, row_key FROM commit_link
         WHERE session_pk=?1 AND evidence='commit-output' AND row_key>=?2",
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
            from,
            "SELECT repo, number, url, row_key FROM pull_request_link
         WHERE session_pk=?1 AND evidence='gh-output' AND row_key>=?2",
            "DELETE FROM pull_request_link WHERE session_pk=?1 AND repo=?2 AND number=?3",
            |r| {
                let repo: String = r.get(0)?;
                let number: i64 = r.get(1)?;
                let url: Option<String> = r.get(2)?;
                let at = Key(r.get(3)?);
                let kept = url
                    .is_some_and(|url| found.pulls.get(&(repo.clone(), number, url)) == Some(&at));
                Ok((!kept).then_some((session_pk, repo, number)))
            },
        )?;
        withdraw(
            tx,
            session_pk,
            from,
            "SELECT repo, number, evidence_block_pk, row_key FROM issue_link
         WHERE session_pk=?1 AND row_key>=?2",
            "DELETE FROM issue_link WHERE session_pk=?1 AND repo=?2 AND number=?3",
            |r| {
                let key: (String, i64) = (r.get(0)?, r.get(1)?);
                let kept = found.issues.get(&key) == Some(&(r.get(2)?, Key(r.get(3)?)));
                Ok((!kept).then_some((session_pk, key.0, key.1)))
            },
        )?;
    }
    withdraw(
        tx,
        session_pk,
        &impact.from,
        "SELECT url, row_key FROM session_url WHERE session_pk=?1 AND row_key>=?2",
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
    stage.program == "gh"
        && stage.subcommand() == Some("pr")
        && stage.operands().first().is_some_and(|o| o == "create")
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
