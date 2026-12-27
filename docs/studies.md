# Studies

A study is a question worked on over many sessions: the claims, findings, questions and decisions recorded while answering it, and the answers so far. This page also owns fields, the questions asked of many rows and answered once per row ([Fields and values](#fields-and-values)). A study's outline and its brief are computed from those records when they are read, so there is no summary to keep up to date, and another agent can continue from the brief alone. The records are ordinary annotations ([annotations.md](annotations.md)).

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

Within a part the records are in the order they were written. `polylogue study:NAME read --to FILE.md` writes the whole study to a file; without a file it comes in pages, and the next page stays readable until a record of the study changes. The formats are those of any read ([reading.md](reading.md)). Views, ranges, past positions and bundles of an outline are not built.

## Continuing a study

`polylogue study:NAME brief` gives another agent the question, the same four parts within a budget, and the lines that continue the study. All open questions are together there, wherever they were asked. Every record is first named on one line with how it stands, as many as fit; what room is left goes to authors, relations and texts. What does not fit is named with the line that reads it ([agent-context.md](agent-context.md)).

## Fields and values

A field is a question asked of rows, such as “How did this order end?”, with the answers it takes. A value is one author's answer for one row. A field works in every query beside the built-in ones.

```bash
polylogue field order/end 'How did the order end? Read to its last message.' --type enum --values report,stopped,none --on orders
polylogue 'orders where repo:morrow since:7d' sheet --fields order/end
polylogue message:codex:01a20000-0005:msg_01a20000a11 set order/end=report --why 'the last message is the report'
polylogue fill '{"target":"message:codex:01a20000-0005:msg_01a20000a11","field":"order/end","value":"report"}'
polylogue 'orders where order/end:known | group by order/end | agg count(), sum(cost)'
```

- **The name** is `GROUP/NAME`. The slash keeps it apart from every built-in field and from `relation.field`.
- **The type** is `bool`, `integer`, `number`, `enum`, `set` (several of the listed values), `text`, `time`, `money` (dollars) or `ref`. Numbers can have a `--minimum` and `--maximum`.
- **`--on`** names the units whose rows it is asked of: sessions, messages, orders, blocks, tool_calls, documents, deliveries or annotations. An order is named by the message that gave it. An answer about an annotation stays with it when it is worded anew.
- **`--needs-evidence`** refuses an answer that links nothing it rests on.
- **New words.** `polylogue field order/end 'NEW INSTRUCTION' --meaning same` words the field anew and keeps its answers. With `--meaning changed` the earlier answers stay readable and no longer count. The program refuses new words that do not say which, and refuses `same` when the type changes or a listed answer goes. What the command does not name stays as it was.
- **Shipped fields.** The classifications of the earlier program come as fields: `delegation/…`, `activity/primary`, `goal/…`, `outcome/…`, `knowledge/…` and `reuse/…`. The first answer to one records its definition in the archive.

### Answering

- **`set`** answers one field for the selected rows: `polylogue REF set order/end=report --why 'the last message is the report'`. `--cannot-say REASON` records that you looked and there is no answer.
- **`sheet`** gives the rows of a selection that you have not answered: the instruction, what the rows hold, and one line to complete for each answer. It hands out as many rows as it can show whole. What others answered or noted about a row is left out, so that an answer is your own; `--with-answers` adds the answers. The answers are themselves the record of progress, so the same call continues after a pause or a compaction, and rows that join the selection later are the only ones offered then.
- **`--part 2/5`** gives one of five disjoint parts, the same for everyone who asks, so five agents can share the rows without arranging anything. Two agents who take the same part give a second opinion.
- **`fill`** takes many answers as JSON lines (`polylogue fill - < answers.jsonl` reads them from a file). Each has `target`, `field` and `value`, or `cannot_say` with the reason; `why` and `evidence` are optional. Good answers are kept, and each bad one is named by its number with what is wrong.

An answer is an annotation of kind `value`: it has an author, can be cited, judged, challenged and withdrawn, and links the exact wording it was made under. Answering again revises your own answer.

### Fields in queries

A field is written like a built-in one: in conditions, `group by`, totals, sorting and columns, also through a relation (`session.outcome/type`) and on the messages of a session it is asked of. Its value for a row is the settled answer:

1. the operator's answer, if there is one;
2. otherwise the answer all authors who answered share;
3. otherwise unknown.

`GROUP/NAME.why` says which: `answered`, `not_asked`, `cannot_say`, `disagree` or `earlier_wording`. `polylogue 'orders where order/end.why:disagree'` lists what the operator could settle. An unknown answer matches neither a condition nor its opposite, and groups under no value.

A saved query keeps the type and units of the fields it names. If a field gets another type or other units, the saved query is refused with the field's name until it is saved again; more values to choose from change nothing.

`measure agreement` compares answers with a reference judge ([measures.md](measures.md#rankings-and-agreement)).

The table `value_cell` in `authored.db` holds the current answers by field and row. It is the lookup queries read, derived from the annotations and written in the same transaction.

## Runs

A run is one time that work was done over a set of rows: which rows, and which fields it answers. Several agents and days can go into one run.

```bash
polylogue 'orders where repo:morrow | sample 300 seed 7' save order-sample --all
polylogue study:morrow/orders note 'Read each order to its last message' --as run --population result:order-sample --fields order/end,order/landed
polylogue result:order-sample sheet --fields order/end,order/landed --part 1/3
```

- **`--population`** is one saved result, which stays the same, or a saved query, which follows its rows.
- **`--fields`** are the fields the run answers. A run without fields records work of another kind, such as a measurement.
- **`--derived-from`** links the method it follows, a `method` annotation.
- **Coverage** is computed when the study is read or briefed: how many of the rows are answered for each field, and by whom, with what they could not say. A half-finished run says so. When the rows cannot be read, the outline gives the reason instead of a figure.

A run is an annotation of kind `run`, about its population and in the scope of its study.

## Experiments

An experiment is a study in which a rule put the rows into arms, so that nobody chose which got what. `save --arms` deals the rows of a selection and keeps them with a column `arm`:

```bash
polylogue study:morrow/briefs note 'Does the history in a brief help?' --as study
polylogue study:morrow/briefs note 'Fix the tide parser' --as question
polylogue 'annotations where scope:study:morrow/briefs kind:question' --fields id,value save briefs-dealt --arms brief,history --seed 7 --all
polylogue field trial/session 'Which session did the task?' --type ref --on annotations
polylogue field trial/landed 'Did the change land?' --type bool --on annotations
polylogue study:morrow/briefs note 'Do each task with the brief of its arm' --as run --population result:briefs-dealt --fields trial/session,trial/landed
polylogue study:morrow/briefs read
```

- **Dealing.** The rows stand in the order of a hash of the seed and each row's identity, and the arms are dealt along them in turn. The same rows and seed give the same arms. `--within COLUMN` deals inside each value of a kept column, and the arms still differ by one row at most in the whole.
- **The assignment** is the kept result, which nothing changes. It says when it was made and by which seed, and `diff` names another seed as a difference.
- **Tasks that nobody has done yet** can be questions of the study, as above, and a field of type `ref` names the session that did each.

The outline of the run then gives:

- **Units per arm.**
- **The order of assignment and work:** how many units were assigned before their work began, after it, or in unknown order. The work begins when the session named by a `ref` field of the run starts. Without such a field, the row is itself the work, a session or a message. Polylogue reports this and refuses nothing.
- **The share of each answer** to a field of type `bool` or `enum`, in each arm: `trial/landed=true: brief 1 to 2 of 3 (33 to 67%)`. A unit with no settled answer stays in the total and widens the range.

A study whose runs answer rows nobody dealt says `observational: no rows were dealt to arms`: its groups can differ in more than what is compared. To judge results without knowing the arm, use `read --view compare --blind`, which hides it.

## Work done outside

A Python script or a notebook reads a kept result and gives values or a table back. The archive is never copied.

```bash
polylogue result:order-sample read --format jsonl
polylogue save order-clusters --table - --program ./cluster.py --input result:order-sample
polylogue 'orders | join (result:order-clusters) on id = id | group by match.cluster | agg count(), sum(cost)'
```

- **Values** about rows go through `fill`.
- **A table** goes through `save NAME --table -`: JSON lines from standard input, one object per row. A column holds one type; the line that breaks this is named and nothing is kept.
- **`target`** in every line names the session, message, document, block or tool call the line is about. The table is then also a set of those rows: `in:result:order-clusters` selects them, and `id` is added for joining when the lines have none.
- **`--program`** names the program by its file name and the BLAKE3 hash of its content. The command line computes the hash; over MCP give `NAME@HASH`. The file itself is not stored.
- **`--input`** are the results, queries or query runs it read. A result given by name is kept by its ID, since the name goes to the next result kept under it.

`polylogue 'results where program:cluster.py' --fields id,program_hash,inputs,read_position` traces a table to the program, its input and the position of the archive it was kept at. The same fields of the input give the position its rows were read at. Whether the program gives the same table again is not known to Polylogue.

## A report over sessions

What a set of sessions cost, how long it took and what failed in it is a study over a saved set, with the measures saved beside it:

```bash
polylogue 'sessions where repo:morrow' save morrow-sessions --all
polylogue study:morrow/work note 'What did the work cost, and what failed on the way?' --as study
polylogue study:morrow/work note 'Measure the sessions of the repository' --as run --population result:morrow-sessions
polylogue 'in:result:morrow-sessions | measure reruns' save morrow-reruns --denominator 'in:result:morrow-sessions'
polylogue study:morrow/work note 'One test run failed and passed when run again' --as finding --replies-to study:morrow/work --evidence result:morrow-reruns
```

`measure failing`, `outcomes`, `reruns`, `time` and `usage` ([measures.md](measures.md)) give the failures, the repeated commands, the time and the cost, each with what it could not cover. `--denominator` is the query for the rows a figure is out of. The outline names what every record rests on, and `polylogue result:ID read` shows the figures.

A link to a result holds its ID, so a finding keeps the result it was made from when the name goes to a newer one. A result that does not exist is refused.

## Comparing results

Save the same question twice and compare the two:

```bash
polylogue 'orders where repo:morrow' --fields id,cost,order/end save orders-monday --all
polylogue 'orders where repo:morrow' --fields id,cost,order/end save orders-friday --all
polylogue 'result:orders-friday | diff (result:orders-monday)'
```

Every row that differs says how, in `change`:

| `change` | The row |
|---|---|
| `joined` | is only in the first result |
| `left` | is only in the second one |
| `changed` | is in both with other values; `changed_fields` names the columns in alphabetical order |
| `moved` | is in both with the same values, at another rank |

Rows are matched by the session, message or other record they are; groups by the values that name them; a summary with the other summary. A table from outside whose lines have no `target` has nothing that names its rows, so it is refused.

Above the rows stands what the two results were computed under differently: the prices, the wording of a field, or the version of a derivation. A program's table records the hash of its program there. A result kept before this was recorded says that it does not have it.
