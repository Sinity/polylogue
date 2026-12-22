//! Shell completion and picker registration, as an install target.
use crate::installation::{Block, Part, Request, Whole};
use std::io;

pub(super) fn install(
    client: &crate::config::Client,
    arguments: &super::arguments::Install,
    json: bool,
    output: &mut dyn io::Write,
) -> io::Result<()> {
    let shell = arguments.target.as_str();
    let program = arguments.program.as_deref().unwrap_or("polylogue");
    if program.is_empty()
        || matches!(program, "." | "..")
        || program.contains('/')
        || program.chars().any(char::is_control)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--program needs one command name, without a directory or control characters",
        ));
    }
    let script = super::completion_script(shell, program).map_err(io::Error::other)?;
    let paths = &client.paths;
    let path = match shell {
        "zsh" => paths
            .data
            .join("zsh/site-functions")
            .join(format!("_{program}")),
        "bash" => paths.data.join("bash-completion/completions").join(program),
        "fish" => paths
            .config
            .join("fish/completions")
            .join(format!("{program}.fish")),
        _ => unreachable!("only shell targets reach shell installation"),
    };
    let startup = match shell {
        "zsh" => Some((
            client.zsh_directory.join(".zshrc"),
            polylogue_render::shell_quote(&path.to_string_lossy()).to_string(),
        )),
        "fish" => Some((
            paths
                .config
                .join("fish/conf.d")
                .join(format!("{program}-polylogue.fish")),
            fish_quote(&path.to_string_lossy()),
        )),
        _ => None,
    };
    let mut parts = vec![Part {
        path,
        role: "completion script",
        content: Box::new(Whole {
            bytes: script.clone().into_bytes(),
            ours: Box::new(move |current| current == script.as_bytes()),
        }),
    }];
    if let Some((path, source)) = startup {
        let open = format!("# Polylogue {program}");
        let close = format!("{open} end");
        parts.push(Part {
            path,
            role: "startup lines",
            content: Box::new(Block {
                text: format!("{open}\nsource {source}\n{close}\n"),
                open,
                close,
                what: "shell startup",
            }),
        });
    }
    let request = Request {
        remove: arguments.remove,
        dry_run: arguments.dry_run,
        json,
        parts_alone: true,
        preview: format!("polylogue install {shell} --dry-run --program {program}"),
    };
    crate::installation::run(&parts, &request, output).map(|_| ())
}

pub(super) fn picker_script(shell: &str, program: &str) -> String {
    let name: String = program
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect();
    match shell {
        "zsh" => format!(
            r#"
function _polylogue_pick_{name}() {{
    local references
    references="$({program} recent pick </dev/tty)" || return
    [[ -z "$references" ]] && return
    local reference
    for reference in "${{(@f)references}}"; do
        LBUFFER+="${{(q)reference}} "
    done
    zle redisplay
}}
zle -N _polylogue_pick_{name}
bindkey '^[p' _polylogue_pick_{name}
"#,
            program = polylogue_render::shell_quote(program)
        ),
        "fish" => format!(
            r#"
function _polylogue_pick_{name}
    set -l references ({program} recent pick </dev/tty)
    or return
    for reference in $references
        commandline --insert -- (string escape -- $reference)' '
    end
    commandline --function repaint
end
bind \ep _polylogue_pick_{name}
"#,
            program = fish_quote(program)
        ),
        _ => String::new(),
    }
}

fn fish_quote(text: &str) -> String {
    format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'"))
}

#[cfg(test)]
mod tests;
