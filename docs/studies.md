# Studies

A study is a question worked on over many sessions: the claims, findings, questions and decisions recorded while answering it, and the answers so far. Its outline and its brief are computed from those records when they are read, so there is no summary to keep up to date, and another agent can continue from the brief alone. The records are ordinary annotations ([annotations.md](annotations.md)).

## A study and its records

```console
$ polylogue study:morrow/tides note 'What moves the tide gauge?' --as study --answer-shape 'one cause with a measurement'
$ polylogue study:morrow/tides note 'The moon moves it' --as claim
$ polylogue annotation:01JB7Q2M note 'The gauge is flat at new moon' --as finding --challenges annotation:01JB7Q2M@01JB7Q2M --evidence message:codex:01a20000-0005:msg_01a20000a11
$ polylogue study:morrow/tides note 'The moon, by two metres' --as finding --replies-to study:morrow/tides
```

- **The record.** `study` is an annotation keyed by the study's name, whose text is the question. `--answer-shape` says what would count as an answer. Writing the question again with the same name revises it and keeps the answer shape unless a new one is given.
- **Belonging.** A record belongs to a study through a `scope` link to it. A note on a `study:` reference gets that link, and so does a note about a record that belongs to a study. A note that states its own `--scope` keeps that one, and an edit keeps the scope of what it revises. A name that no study carries is refused, so a misspelled name cannot lose a record.
- **Answers.** A record that replies to the study itself is an answer to its question. A question inside the study is answered by a record that replies to it, and is open until then.
- **A page can show a study's records** with a live query, `annotations where scope:study:NAME`. The study itself is not a page.

## What rests on what

A link names an exact revision (`annotation:ROOT@REVISION`, as listings and undo lines print it), so a later rewording does not change what was meant. A record rests on what it names with `--derived-from`, `--evidence` or a citation in its text, and on what those rest on in turn. `--supports` is not such a link: a claim does not fall because one argument for it does.

| Condition | Selects |
|---|---|
| `scope:study:NAME` | the records that belong to a study |
| `rests_on:REF` | the annotations that rest on REF, directly or through others |
| `basis_of:REF` | the annotations REF rests on |
| `standing:VALUE` | annotations by how they stand now |

`standing` is computed at reading, so refuting a claim shows at once on everything built on it, and taking the refutation back lifts the mark:

| Standing | When |
|---|---|
| `withdrawn`, `replaced` | the record was taken back, or a later revision took its place |
| `rejected` | a current judgment rejects it |
| `challenged` | a current record that was not itself rejected challenges or corrects that revision |
| `undermined` | something it rests on is withdrawn, rejected, challenged or undermined |
| `stands` | none of these |

`polylogue 'annotations where scope:study:morrow/tides standing:undermined'` lists what has to be looked at again.

## Reading

`polylogue study:NAME read` shows the question, what counts as an answer, and the records in four parts: answers, open questions, answered questions, and other records. A record is followed by what was said about it, with the relation in words (“challenges the claim …”) and its standing when it does not simply stand. The figures at the top count the records, the open questions and the records that no longer stand.

The outline takes the reading formats and destinations of any read ([reading.md](reading.md)). Views, ranges and past positions of an outline are not built.

## Continuing a study

`polylogue study:NAME brief` gives another agent the question, the same four parts within a budget, and the lines that continue the study. What does not fit is named with the line that reads it ([agent-context.md](agent-context.md)).
