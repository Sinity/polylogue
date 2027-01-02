//! Render a committed action where the receiving client knows its target.
//! An MCP invocation stays on the same connection. A shell invocation
//! must identify the archive even after the caller changes directories.
use crate::config::Client;
use command_surface::{Answer, RunnableRequest, Via};
use serde_json::Value;

#[derive(Clone, Copy)]
pub(crate) enum Target<'a> {
    Archive(&'a str),
    Corpus(&'a str),
    Mcp,
    Unbound,
}

impl<'a> Target<'a> {
    pub(crate) fn local(client: &'a Client) -> Self {
        if let Some(corpus) = &client.paths.corpus {
            return Self::Corpus(&corpus.selector);
        }
        client
            .archive
            .to_str()
            .filter(|_| client.archive.is_absolute())
            .map_or(Self::Unbound, Self::Archive)
    }

    pub(crate) fn render(self, request: &RunnableRequest) -> String {
        let table = crate::commands::declarations();
        let fallback = || {
            format!(
                "choose the original archive for request {}",
                serde_json::json!(request)
            )
        };
        if matches!(self, Self::Mcp) {
            return table
                .follow_up(Via::Mcp, request)
                .unwrap_or_else(|_| fallback());
        }
        let (option, value) = match self {
            Self::Archive(path) => ("--archive", path),
            Self::Corpus(selector) => ("--corpus", selector),
            Self::Unbound | Self::Mcp => return fallback(),
        };
        if value.chars().any(char::is_control) {
            return fallback();
        }
        table
            .cli_command_with(request, &[option, value])
            .unwrap_or_else(|_| fallback())
    }

    /// The public JSON contract uses the same strings as the human output.
    /// Only project the undo fields of committed steps. In particular a
    /// rejected suffix does not invalidate the receipts before it.
    pub(crate) fn json(
        self,
        mut answer: Answer<Value>,
    ) -> Result<Answer<Value>, command_surface::Failure> {
        use crate::protocol::line::StepsAnswer;
        use command_surface::Outcome;
        let value = match &mut answer.outcome {
            Outcome::Ok(v)
            | Outcome::Empty(v)
            | Outcome::Degraded { value: v, .. }
            | Outcome::ErrorAfter { value: v, .. } => v,
            Outcome::Error(_) => return Ok(answer),
        };
        if value["kind"] == "steps" {
            use crate::protocol::line::StepOutcome;
            use serde::Deserialize as _;
            let receipts: StepsAnswer = StepsAnswer::deserialize(&value["reply"])
                .map_err(|error| crate::protocol::protocol_mismatch("rows", error))?;
            // Avoid re-encoding unrelated reads and normalizing absent
            // optional fields in already delivered terminal reports.
            if !receipts.steps.iter().any(|step| matches!(&step.outcome,
                StepOutcome::Done {undo,..} | StepOutcome::StoppedEarly {undo,..} if !undo.is_empty()
            )) { return Ok(answer); }
            let shown = StepsAnswer {
                resolved: receipts.resolved,
                steps: receipts
                    .steps
                    .into_iter()
                    .map(|step| step.map_undo(|request| self.render(&request)))
                    .collect(),
            };
            value["reply"] = serde_json::to_value(shown)
                .map_err(|error| crate::protocol::protocol_mismatch("rows", error))?;
        }
        Ok(answer)
    }
}

#[cfg(test)]
mod tests;
