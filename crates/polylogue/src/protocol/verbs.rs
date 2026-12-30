//! The verbs of a line as every surface offers them: each step type with its
//! verb's name, the smallest tool that may run it and its examples. A verb is
//! declared here once; the daemon says what it does (`daemon/verbs.rs`).
use super::steps::*;
use crate::commands::ToolAccess;
use command_surface::{JsonSchema, StepDeclarations};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

/// What a step type declares of its verb.
pub(crate) trait LineVerb: DeserializeOwned + JsonSchema {
    /// The verb as written on every surface.
    const NAME: &'static str;
    /// The smallest tool that may run the step.
    const ACCESS: ToolAccess;
    /// Lines `help VERB` shows as examples.
    const EXAMPLES: &'static [&'static str];
    /// It needs a person at a terminal, so no MCP tool offers it.
    const NEEDS_A_PERSON: bool = false;
    /// It only sets a state, so a call repeated after a lost answer ends in
    /// the same one. Without a request ID each call is then a new one: a
    /// tag withdrawn in between is put back.
    const SETS_STATE: bool = false;
}

/// Declares the line's [`Step`] and its verbs, in the order help lists them.
/// A boxed step is marked `boxed`.
macro_rules! verbs {
    ($($variant:ident($step:ty $(, $boxed:ident)?) => $name:literal, $access:ident $([$mark:ident])?, $examples:expr;)+) => {
        /// One verb of a line with its options.
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
        #[serde(tag = "verb", rename_all = "kebab-case")]
        pub enum Step {
            $($variant(verbs!(@type $step $(, $boxed)?)),)+
        }

        $(impl LineVerb for $step {
            const NAME: &'static str = $name;
            const ACCESS: ToolAccess = ToolAccess::$access;
            const EXAMPLES: &'static [&'static str] = $examples;
            $(verbs! { @$mark })?
        })+

        impl Step {
            /// The verb as written on every surface.
            pub fn verb(&self) -> &'static str {
                match self {
                    $(Self::$variant(_) => <$step>::NAME,)+
                }
            }

            /// The smallest tool that may run this step.
            pub fn access(&self) -> ToolAccess {
                if self.sends() {
                    return ToolAccess::Act;
                }
                match self {
                    $(Self::$variant(_) => <$step>::ACCESS,)+
                }
            }
        }

        /// The examples `help VERB` shows for `verb`.
        pub fn examples(verb: &str) -> &'static [&'static str] {
            $(if verb == <$step>::NAME {
                return <$step>::EXAMPLES;
            })+
            &[]
        }

        /// Every verb's declaration, in the order of the verb table: its
        /// fields, the access a line holding it needs, and whether an
        /// agent's tool offers it.
        pub fn declarations() -> &'static StepDeclarations {
            fn declare<A: LineVerb>(steps: &mut StepDeclarations) {
                let schema = schemars::schema_for!(A);
                command_surface::arguments_from_schema(schema.as_value(), false)
                    .and_then(|mut arguments| {
                        // A list of sentences: a comma belongs to its value.
                        for argument in &mut arguments {
                            let property = &schema.as_value()["properties"][&argument.name];
                            if property["whole_values"] == true {
                                argument.value_delimiter = None;
                            }
                        }
                        steps.declare::<A>(A::NAME, A::ACCESS.surface(), arguments)
                    })
                    .and_then(|()| {
                        if A::NEEDS_A_PERSON {
                            steps.person_only(A::NAME)?;
                        }
                        if A::SETS_STATE {
                            steps.sets_state(A::NAME)?;
                        }
                        Ok(())
                    })
                    .unwrap_or_else(|failure| panic!("{}: {}", A::NAME, failure.message));
            }
            static DECLARED: std::sync::LazyLock<StepDeclarations> =
                std::sync::LazyLock::new(|| {
                    let mut steps = StepDeclarations::default();
                    $(declare::<$step>(&mut steps);)+
                    steps.cli_selection("selection", "references").line_options(&[
                        command_surface::LineOption::All,
                        command_surface::LineOption::DryRun,
                    ])
                });
            &DECLARED
        }
    };
    (@type $step:ty, boxed) => { Box<$step> };
    (@type $step:ty) => { $step };
    (@needs_a_person) => { const NEEDS_A_PERSON: bool = true; };
    (@sets_state) => { const SETS_STATE: bool = true; };
}

verbs! {
    Read(ReadStep, boxed) => "read", Read, &[
        "polylogue session:codex:01a20000-0005-7000-8000-000000000005 read --view dialogue",
        "polylogue 'tool_calls where outcome:error' read --around 2",
    ];
    Pick(PickStep) => "pick", Read [needs_a_person], &["polylogue repo:morrow pick read"];
    Brief(BriefStep) => "brief", Read, &[
        "polylogue brief",
        "polylogue session:codex:01a20000-0005-7000-8000-000000000005 brief",
        "polylogue 'weekday' brief",
    ];
    Note(NoteStep, boxed) => "note", Write, &[
        "polylogue session:codex:01a20000-0005-7000-8000-000000000005 note 'Use strict weekday offsets' --as decision",
        "polylogue session:codex:01a20000-0005-7000-8000-000000000005 note 'Check the Friday boundary' --as finding --evidence message:codex:msg_01a20000u2",
    ];
    ImportLines(ImportLinesStep) => "import-lines", Write, &[
        r#"polylogue import-lines '{"kind":"note","value":"Check the totals","links":[{"role":"about","reference":"session:codex:01a20000-0005-7000-8000-000000000005"}]}'"#,
    ];
    Tag(TagStep) => "tag", Write [sets_state], &["polylogue 'sessions where repo:morrow' tag reviewed --all"];
    Field(FieldStep, boxed) => "field", Write, &[
        "polylogue field prompt/task 'What is being requested?' --type enum --values review,change,note --on messages",
        "polylogue field prompt/task 'What does the user ask for?' --meaning same",
    ];
    Set(SetStep) => "set", Write [sets_state], &[
        "polylogue message:codex:msg_01a20000u2 set prompt/task=review --why 'asks for edge cases'",
        "polylogue message:codex:msg_01a20006u2 set prompt/task --cannot-say 'unclear whether to implement or discuss'",
    ];
    Sheet(SheetStep) => "sheet", Read, &[
        "polylogue 'messages where origin:codex written_by:human' sheet --fields prompt/task",
    ];
    Fill(FillStep) => "fill", Write [sets_state], &[
        r#"polylogue fill '{"target":"message:codex:msg_01a20000u17","field":"prompt/task","value":"note"}'"#,
    ];
    Edit(EditStep) => "edit", Write, &["polylogue 'annotations where kind:note about:session:codex:01a20000-0005-7000-8000-000000000005' edit 'Check the Friday totals'"];
    Withdraw(WithdrawStep) => "withdraw", Write [sets_state], &["polylogue 'annotations where kind:note about:session:codex:01a20000-0005-7000-8000-000000000005' withdraw --reason superseded"];
    Judge(JudgeStep) => "judge", Write [sets_state], &["polylogue 'annotations where kind:finding about:session:codex:01a20000-0005-7000-8000-000000000005' judge accept"];
    Save(SaveStep, boxed) => "save", Write, &[
        "polylogue 'tool_calls where outcome:error' save failing-calls --all",
        "polylogue 'sessions where outlier:true' save outliers --watch --hold 20m --notify --all --dry-run",
        "polylogue 'sessions where repo:morrow' save page:morrow --as card --all",
        "polylogue 'sessions where repo:morrow' save page:morrow --live --as table",
    ];
    Send(SendStep) => "send", Act, &["polylogue session:codex:01a20000-0005-7000-8000-000000000005 send 'rebase on master first' --dry-run"];
    Answer(AnswerStep) => "answer", Act, &["polylogue session:codex:01a20000-0005-7000-8000-000000000005 answer allow --dry-run"];
    Interrupt(InterruptStep) => "interrupt", Act, &["polylogue session:codex:01a20000-0005-7000-8000-000000000005 interrupt --dry-run"];
    Resume(ResumeStep) => "resume", Act, &[
        "polylogue resume",
        "polylogue self resume --in codex --dry-run",
        "polylogue self resume --fork --dry-run",
    ];
}

impl Step {
    /// The text a person or agent writes with this step, whose markers send.
    pub(crate) fn authored(&self) -> Option<&str> {
        match self {
            Self::Note(step) if !matches!(step.kind.as_deref(), Some("prompt" | "member")) => {
                Some(&step.text)
            }
            Self::Edit(step) => step.text.as_deref(),
            Self::Send(step) => Some(&step.text),
            _ => None,
        }
    }

    /// Whether the step says itself what it is about, and takes no rows.
    pub(crate) fn names_its_rows(&self) -> bool {
        matches!(self, Self::ImportLines(_) | Self::Fill(_) | Self::Field(_))
            || matches!(self, Self::Save(save) if save.table.is_some())
    }

    /// Whether the step's own text sends a message.
    fn sends(&self) -> bool {
        self.authored()
            .is_some_and(|text| !markers(text).is_empty())
    }
}

/// Whether one of a request's steps sends a message.
pub(crate) fn needs_act(steps: &serde_json::Value) -> bool {
    steps.as_array().is_some_and(|steps| {
        steps
            .iter()
            .any(|raw| serde_json::from_value::<Step>(raw.clone()).is_ok_and(|step| step.sends()))
    })
}

/// A message an authored text sends: `@[ADDRESS] message` at the start of a
/// line.
pub(crate) struct Marker {
    pub address: String,
    pub message: String,
    pub occurrence: usize,
}

/// The messages `text` sends, in order.
pub(crate) fn markers(text: &str) -> Vec<Marker> {
    let mut result = Vec::new();
    for line in polylogue_model::markdown::marker_lines(text) {
        let Some((address, body)) = line.head.strip_prefix("@[").and_then(|s| s.split_once(']'))
        else {
            continue;
        };
        if !body.is_empty() && !body.starts_with(char::is_whitespace) {
            continue;
        }
        let mut message = body.trim_start().to_owned();
        if !line.continuation.is_empty() {
            if !message.is_empty() {
                message.push('\n');
            }
            message.push_str(&line.continuation);
        }
        result.push(Marker {
            address: address.trim().into(),
            message,
            occurrence: line.occurrence,
        });
    }
    result
}
