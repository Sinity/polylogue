//! The published field and its Store rule are paired in each row.
//! Each consumer expands only its own expressions.
#[doc(hidden)]
#[macro_export]
macro_rules! polylogue_field_declarations {
    ($declare:ident) => {
        $declare! {
            SessionsEndsOpen = f(Sessions,"ends_open",Bool,"")
                => Rule::NONE.sql_fn(|a| session_sql::ends_open(&a.s)),
            SessionsTriageScore = f(Sessions,"triage_score",Number,"")
                => Rule::NONE.sql_fn(|a| session_sql::triage_score(&a.s)),
            SessionsUnrecoveredFailures = f(Sessions,"unrecovered_failures",Number,"")
                => Rule::NONE.sql_fn(|a| session_sql::unrecovered_failures(&a.s)),
            SessionsFailureStreak = f(Sessions,"failure_streak",Number,"")
                => Rule::NONE.sql_fn(|a| session_sql::failure_streak(&a.s)),
            SessionsOutlier = f(Sessions,"outlier",Bool,"")
                => Rule::NONE.sql_fn(|a| session_sql::outlier(&a.s)),
            SessionsCorrections = f(Sessions,"corrections",Number,"")
                => Rule::NONE.sql_fn(|a| session_sql::corrections(&a.s)),
            SessionsOpenItems = f(Sessions,"open_items",Number,"")
                => Rule::NONE.sql_fn(|a| session_sql::open_items(&a.s)),
            SessionsSubagentCost = f(Sessions,"subagent_cost",Money,"Cost of descendant sessions")
                => Rule::NONE.sql_fn(subagent_cost),
            SessionsCostComplete = f(Sessions,"cost_complete",Bool,"Every own model response has a known cost")
                => Rule::NONE.sql_fn(|a| session_sql::cost_complete(&a.s)),
            SessionsCostWithParents = f(Sessions,"cost_with_parents",Money,"")
                => Rule::NONE.sql_fn(|a| session_sql::cost_with_parents(&a.s)),
            MessagesLang = sp(Messages,"lang","A current alternate in this language")
                => Rule::NONE.custom(custom::alternate_lang),
            MessagesCodeLang = sp(Messages,"code_lang","A language of its code: one the source declares, or a fence's language tag")
                => Rule::NONE.custom(custom::code_lang),
            MessagesUnappliedMarker = f(Messages,"unapplied_marker",Bool,"Contains a marker without an accepted annotation request")
                => Rule::NONE.sql_fn(unapplied_marker),
            MessagesAlternate = f(Messages,"alternate",Bool,"A current alternate holds text for this message")
                => Rule::NONE.sql_fn(message_alternate),
            AnnotationsAt = f(Annotations,"at",Time,"When this annotation was authored")
                => Rule::NONE.sql("{r}.created_at"),
            AnnotationsRequest = f(Annotations,"request",Prefix,"")
                => Rule::NONE.sql("{r}.id").custom(custom::request),
            AnnotationsLinksTo = f(Annotations,"links_to",Special,"").reference_argument()
                => Rule::NONE.custom(custom::links_to),
            AnnotationsScope = sp(Annotations,"scope","what it belongs to: study:NAME, repo:NAME, cwd:PATH or page:NAME").reference_argument()
                => Rule::NONE.custom(custom::scope).sql("(SELECT group_concat(ref, ' ') FROM (SELECT nt.ref FROM authored.annotation_link nt WHERE nt.annotation = {r}.id AND nt.role = 'scope' ORDER BY nt.ref))"),
            AnnotationsRestsOn = sp(Annotations,"rests_on","what was built on a reference: derived from it, citing it or naming it as evidence, directly or through other records").reference_argument()
                => Rule::NONE.custom(custom::rests_on),
            AnnotationsBasisOf = sp(Annotations,"basis_of","what a record rests on, directly or through other records").reference_argument()
                => Rule::NONE.custom(custom::basis_of),
            AnnotationsStanding = v(Annotations,"standing",&STANDINGS,"stands; undermined: it rests on a record that was withdrawn, rejected or challenged; challenged, rejected, withdrawn or replaced itself")
                => Rule::NONE.sql_fn(|a| annotation_sql::standing(&a.row, &annotation_sql::revisions(a.as_of))),
            AnnotationsAnswered = f(Annotations,"answered",Bool,"")
                => Rule::NONE.sql_fn(|a| session_sql::answered(&a.row, &annotation_sql::revisions(a.as_of))),
            AnnotationsOpen = f(Annotations,"open",Bool,"")
                => Rule::NONE.sql_fn(|a| session_sql::open_annotation(&a.row, &annotation_sql::revisions(a.as_of))),
            SessionsMonthDay = f(Sessions,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({s}.last_active_at)"),
            DocumentsMonthDay = f(Documents,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}.at)"),
            MessagesMonthDay = f(Messages,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({m}.at)"),
            BlocksMonthDay = f(Blocks,"month_day",Match,MONTH_DAY_HELP) => Rule::NONE.sql("pl_month_day({m}.at)"),
            ToolCallsMonthDay = f(ToolCalls,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({m}.at)"),
            EventsMonthDay = f(Events,"month_day",Match,MONTH_DAY_HELP) => Rule::NONE.sql("pl_month_day({r}.at)"),
            AnnotationsMonthDay = f(Annotations,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}.created_at)"),
            DeliveriesMonthDay = f(Deliveries,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}.at)"),
            TurnsMonthDay = f(Turns,"month_day",Match,MONTH_DAY_HELP) => Rule::NONE.sql("pl_month_day({r}.start)"),
            LiveIntervalsMonthDay = f(LiveIntervals,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}.started_at)"),
            ProcessesMonthDay = f(Processes,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}.started_at)"),
            AlternatesMonthDay = f(Alternates,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}.created_at)"),
            QueriesMonthDay = f(Queries,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}.saved_at)"),
            RunsMonthDay = f(Runs,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}.started_at)"),
            ResultsMonthDay = f(Results,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}.ran_at)"),
            AlternatesId = f(Alternates,"id",Prefix,"") => Rule::NONE.sql("{r}.id"),
            AlternatesRoot = f(Alternates,"root",Prefix,"") => Rule::NONE.sql("{r}.root"),
            AlternatesBase = f(Alternates,"base",Prefix,"") => Rule::NONE.sql("{r}.base"),
            AlternatesSource = f(Alternates,"source",Match,"").reference_argument()
                => Rule::NONE.sql("{r}.source"),
            AlternatesKind = v(Alternates, "kind", AlternateKind::NAMES, "the kind of alternate")
                => Rule::NONE.sql("{r}.kind"),
            AlternatesFromLang = f(Alternates,"from_lang",Match,"") => Rule::NONE.sql("{r}.from_lang"),
            AlternatesToLang = f(Alternates,"to_lang",Match,"") => Rule::NONE.sql("{r}.to_lang"),
            AlternatesLang = f(Alternates,"lang",Match,"") => Rule::NONE.sql("{r}.to_lang"),
            AlternatesAuthor = f(Alternates,"author",Match,"") => Rule::NONE.sql("{r}.author"),
            AlternatesVia = f(Alternates,"via",Match,"") => Rule::NONE.sql("{r}.via"),
            AlternatesMethod = f(Alternates,"method",Match,"") => Rule::NONE.sql("{r}.method"),
            AlternatesCreatedAt = f(Alternates,"created_at",Time,"") => Rule::NONE.sql("{r}.created_at"),
            AlternatesCurrent = f(Alternates,"current",Bool,"")
                => Rule::NONE.sql_fn(|a| alternates::current_sql(&a.row)),
            AlternatesWithdrawn = f(Alternates,"withdrawn",Bool,"")
                => Rule::NONE.sql_fn(|a| alternates::withdrawn_sql(&a.row)),
            AlternatesSince = sp(Alternates,"since","Time of this row") => Rule::NONE.custom(custom::since),
            AlternatesUntil = sp(Alternates,"until","Time of this row") => Rule::NONE.custom(custom::until),
            QueriesQuery = f(Queries,"query",Prefix,"") => Rule::NONE.sql("'query:'||{r}.hash"),
            QueriesName = f(Queries,"name",Match,"") => Rule::NONE.sql("{r}.name"),
            QueriesRevision = f(Queries,"revision",Prefix,"") => Rule::NONE.sql("{r}.revision"),
            QueriesText = f(Queries,"text",Substring,"") => Rule::NONE.sql("{r}.text"),
            QueriesSavedAt = f(Queries,"saved_at",Time,"") => Rule::NONE.sql("{r}.saved_at"),
            QueriesSavedResult = f(Queries,"saved_result",Match,"")
                => Rule::NONE.sql("(SELECT 'result:'||k.id FROM authored.saved_result k WHERE k.name={r}.name ORDER BY k.id DESC LIMIT 1)"),
            QueriesWatched = f(Queries,"watched",Bool,"")
                => Rule::NONE.sql("EXISTS(SELECT 1 FROM authored.annotation w JOIN authored.revision_standing ws ON ws.kind='annotation' AND ws.id=w.id AND ws.state='current' WHERE w.kind='notice_rule' AND w.key={r}.name)"),
            QueriesSince = sp(Queries,"since","Time of this row") => Rule::NONE.custom(custom::since),
            QueriesUntil = sp(Queries,"until","Time of this row") => Rule::NONE.custom(custom::until),
            RunsId = f(Runs,"id",Prefix,"") => Rule::NONE.sql("'run:'||{r}.id"),
            RunsQuery = f(Runs,"query",Match,"") => Rule::NONE.sql("'query:'||{r}.query"),
            RunsStartedAt = f(Runs,"started_at",Time,"when the run began") => Rule::NONE.sql("{r}.started_at"),
            RunsFinishedAt = f(Runs,"finished_at",Time,"when the run ended; empty while it runs or when only its begin is stored")
                => Rule::NONE.sql("{r}.finished_at"),
            RunsReadPosition = f(Runs,"read_position",Match,"the read position the run answered from: INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES")
                => Rule::NONE.sql("{r}.read_position"),
            RunsAuthor = f(Runs,"author",Match,"") => Rule::NONE.sql("json_extract({r}.author,'$')"),
            RunsVia = f(Runs,"via",Match,"") => Rule::NONE.sql("{r}.via"),
            RunsCount = f(Runs,"count",Number,"") => Rule::NONE.sql("CAST({r}.count AS INTEGER)"),
            RunsExact = f(Runs,"exact",Bool,"") => Rule::NONE.sql("{r}.exact"),
            RunsOutcome = sp(Runs,"outcome","The run outcome state").json()
                => Rule::NONE.sql("{r}.outcome").custom(custom::run_outcome),
            RunsSince = sp(Runs,"since","Time of this row") => Rule::NONE.custom(custom::since),
            RunsUntil = sp(Runs,"until","Time of this row") => Rule::NONE.custom(custom::until),
            ResultsId = f(Results,"id",Prefix,"") => Rule::NONE.sql("'result:'||{r}.id"),
            ResultsName = f(Results,"name",Match,"") => Rule::NONE.sql("{r}.name"),
            ResultsQuery = f(Results,"query",Match,"unknown for a table made outside") => Rule::NONE.sql("nullif({r}.query,'')"),
            ResultsProgram = f(Results,"program",Match,"the program outside that made the table") => Rule::NONE.sql("{r}.origin_json->>'$.program.name'"),
            ResultsProgramHash = f(Results,"program_hash",Prefix,"BLAKE3 of that program") => Rule::NONE.sql("{r}.origin_json->>'$.program.blake3'"),
            ResultsInputs = f(Results,"inputs",Match,"what that program read") => Rule::NONE.sql("(SELECT group_concat(value,' ') FROM json_each({r}.origin_json,'$.inputs'))"),
            ResultsReadPosition = f(Results,"read_position",Match,"the archive position its rows were read at") => Rule::NONE.sql("{r}.read_position"),
            ResultsRanAt = f(Results,"ran_at",Time,"") => Rule::NONE.sql("{r}.ran_at"),
            ResultsRows = f(Results,"rows",Number,"") => Rule::NONE.sql("{r}.row_count"),
            ResultsSince = sp(Results,"since","Time of this row") => Rule::NONE.custom(custom::since),
            ResultsUntil = sp(Results,"until","Time of this row") => Rule::NONE.custom(custom::until),
            PagesName = f(Pages,"name",Match,"the page's name") => Rule::NONE.sql("{r}.key"),
            PagesReference = f(Pages,"reference",Match,"the page as a reference").reference_argument()
                => Rule::NONE.sql("pl_reference('page',{r}.key)"),
            PagesTitle = f(Pages,"title",Substring,"the title readers see")
                => Rule::NONE.sql("json_extract({r}.value,'$.title')"),
            PagesLayout = v(Pages,"layout",Layout::NAMES,"how the page's slots are laid out")
                => Rule::NONE.sql("json_extract({r}.value,'$.layout')"),
            PagesBrief = v(Pages,"brief",Brief::NAMES,"how the page enters briefs for its scope")
                => Rule::NONE.sql("json_extract({r}.value,'$.brief')"),
            PagesTemplate = f(Pages,"template",Match,"the template revision the page was made from").reference_argument()
                => Rule::NONE.sql("json_extract({r}.value,'$.template')"),
            PagesSlots = f(Pages,"slots",Number,"how many slots the page places")
                => Rule::NONE.sql(super::units::PAGE_SLOT_COUNT),
            PagesLastChange = f(Pages,"last_change",Time,"when the page record or one of its slots was last written")
                => Rule::NONE.sql(super::units::PAGE_LAST_CHANGE),
            PagesRoot = f(Pages,"root",Prefix,"the first revision of the page record, which stored references hold")
                => Rule::NONE.sql("{r}.root"),
            PagesAuthor = f(Pages,"author",Match,"who wrote the current page record")
                => Rule::NONE.sql("{r}.author"),
            PagesShows = sp(Pages,"shows","a reference one of the page's slots shows").reference_argument()
                => Rule::NONE.custom(custom::pages::shows),
            PagesSince = sp(Pages,"since","Time of this row") => Rule::NONE.custom(custom::since),
            PagesUntil = sp(Pages,"until","Time of this row") => Rule::NONE.custom(custom::until),
            PagesMonthDay = f(Pages,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql_fn(|a| {
                        format!("pl_month_day({})", a.expand(super::units::PAGE_LAST_CHANGE))
                    }),
            SlotsId = f(Slots,"id",Prefix,"slot revision ID or a unique prefix") => Rule::NONE.sql("{r}.id"),
            SlotsReference = f(Slots,"reference",Match,"the slot's annotation reference, which withdraw takes").reference(Annotations).reference_argument()
                => Rule::NONE.sql("pl_reference('annotation',{r}.root,{r}.id)"),
            SlotsRoot = f(Slots,"root",Prefix,"the slot's first revision") => Rule::NONE.sql("{r}.root"),
            SlotsPage = f(Slots,"page",Match,"the name of the page the slot is on")
                => Rule::NONE.sql_fn(super::units::slot_page),
            SlotsParent = f(Slots,"parent",Match,"the heading slot it sits under").reference_argument()
                => Rule::NONE.sql("json_extract({r}.value,'$.parent')"),
            SlotsPos = f(Slots,"pos",Match,"its order key among the slots under the same heading")
                => Rule::NONE.sql("json_extract({r}.value,'$.position')"),
            SlotsMode = v(Slots,"mode",SlotMode::NAMES,"current follows what it shows; fixed shows one revision")
                => Rule::NONE.sql("json_extract({r}.value,'$.mode')"),
            SlotsForm = v(Slots,"form",SlotForm::NAMES,"how it shows what it holds, when not the default")
                => Rule::NONE.sql("json_extract({r}.value,'$.form')"),
            SlotsShows = f(Slots,"shows",Match,"the reference it shows").reference_argument()
                => Rule::NONE.sql_fn(super::units::slot_shows),
            SlotsShowsKind = f(Slots,"shows_kind",Match,"the kind of reference it shows: session, message, annotation, page, …")
                => Rule::NONE.sql_fn(super::units::slot_shows_kind),
            SlotsHeading = f(Slots,"heading",Substring,"a heading slot's title")
                => Rule::NONE.sql_fn(super::units::slot_heading),
            SlotsIsQuery = f(Slots,"is_query",Bool,"it holds a query")
                => Rule::NONE.sql_fn(super::units::slot_is_query),
            SlotsQuery = f(Slots,"query",Substring,"the query it holds")
                => Rule::NONE.sql_fn(super::units::slot_query),
            SlotsAuthor = f(Slots,"author",Match,"who placed it") => Rule::NONE.sql("{r}.author"),
            SlotsCreatedAt = f(Slots,"created_at",Time,"when its current revision was written")
                => Rule::NONE.sql("{r}.created_at"),
            SlotsSince = sp(Slots,"since","Time of this row") => Rule::NONE.custom(custom::since),
            SlotsUntil = sp(Slots,"until","Time of this row") => Rule::NONE.custom(custom::until),
            SlotsMonthDay = f(Slots,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}.created_at)"),
            LinksRecord = f(Links,"record",Match,"the annotation revision that makes the link").reference(Annotations).reference_argument()
                => Rule::NONE.sql("pl_reference('annotation',{r}a.root,{r}a.id)"),
            LinksRecordKind = f(Links,"record_kind",Match,"the kind of that annotation")
                => Rule::NONE.sql("{r}a.kind"),
            LinksRecordValue = f(Links,"record_value",Substring,"the value of the exact annotation revision making the link").json()
                => Rule::NONE.sql("{r}a.value"),
            LinksRole = v(Links,"role",LinkRole::NAMES,"what the link says: about, evidence, mentions, cites, embeds, slot_of, …")
                => Rule::NONE.sql("{r}.role"),
            LinksTarget = f(Links,"target",Match,"the reference linked to").reference_argument()
                => Rule::NONE.sql_fn(super::units::link_target),
            LinksTargetKind = f(Links,"target_kind",Match,"the kind of reference linked to")
                => Rule::NONE.sql_fn(super::units::link_target_kind),
            LinksPage = sp(Links,"page","the name of a page that places the record")
                => Rule::NONE.sql_fn(super::units::link_page).custom(custom::pages::link_page),
            LinksAuthor = f(Links,"author",Match,"who wrote the record") => Rule::NONE.sql("{r}a.author"),
            LinksAt = f(Links,"at",Time,"when the record was written") => Rule::NONE.sql("{r}a.created_at"),
            LinksSince = sp(Links,"since","Time of this row") => Rule::NONE.custom(custom::since),
            LinksUntil = sp(Links,"until","Time of this row") => Rule::NONE.custom(custom::until),
            LinksMonthDay = f(Links,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}a.created_at)"),
            SourcesName = f(Sources,"name",Match,"the capture origin") => Rule::NONE.sql("{r}.name"),
            SourcesState = f(Sources,"state",Match,"capturing, quiet, unavailable, stalled or degraded") => Rule::NONE.sql_clock(super::units::source_state),
            SourcesReason = f(Sources,"reason",Match,"what prevents or limits capture") => Rule::NONE.sql_clock(super::units::source_reason),
            SourcesFailed = f(Sources,"failed",Number,"files whose last parse failed or that could not be stored") => Rule::NONE.sql("{r}.failed"),
            SourcesFiles = f(Sources,"files",Number,"stored revision chains") => Rule::NONE.sql("{r}.files"),
            SourcesBytes = f(Sources,"bytes",Number,"bytes in stored chains") => Rule::NONE.sql("{r}.bytes"),
            SourcesNewest = f(Sources,"newest",Time,"latest admitted observation, to the minute") => Rule::NONE.sql("{r}.newest"),
            SourcesSessions = f(Sources,"sessions",Number,"sessions with transcripts") => Rule::NONE.sql("{r}.sessions"),
            SourcesNewestActive = f(Sources,"newest_active",Time,"latest activity in a transcript") => Rule::NONE.sql("{r}.newest_active"),
            SourcesUnrecognized = f(Sources,"unrecognized",Number,"unrecognized files in the latest walks of these roots") => Rule::NONE.sql("{r}.unrecognized"),
            SourcesRoots = f(Sources,"roots",Match,"last discovery by root and machine, including watch failures") => Rule::NONE.sql("{r}.roots"),
            PricesName = f(Prices,"name",Match,"the catalog model name") => Rule::NONE.sql("{r}.name"),
            PricesEffective = f(Prices,"effective",Match,"first day at this price, absent for a timeless rate") => Rule::NONE.sql("{r}.effective"),
            PricesSource = f(Prices,"source",Match,"builtin or prices.toml") => Rule::NONE.sql("{r}.source"),
            PricesInput = f(Prices,"input",Number,"input USD per million tokens") => Rule::NONE.sql("{r}.input"),
            PricesCachedInput = f(Prices,"cached_input",Number,"cached input USD per million tokens") => Rule::NONE.sql("{r}.cached_input"),
            PricesCacheWrite = f(Prices,"cache_write",Number,"default cache writes USD per million tokens") => Rule::NONE.sql("{r}.cache_write"),
            PricesCacheWriteLong = f(Prices,"cache_write_long",Number,"longer cache writes USD per million tokens") => Rule::NONE.sql("{r}.cache_write_long"),
            PricesOutput = f(Prices,"output",Number,"output USD per million tokens") => Rule::NONE.sql("{r}.output"),
            PricesLong = f(Prices,"long",Match,"long context threshold and rates") => Rule::NONE.sql("{r}.long"),
            PricesTiers = f(Prices,"tiers",Match,"service tier multipliers") => Rule::NONE.sql("{r}.tiers"),
            ImportJobsId = f(ImportJobs,"id",Prefix,"import job ID") => Rule::NONE.sql("{r}.id"),
            ImportJobsProvider = f(ImportJobs,"provider",Match,"the web chat, by the extension's name for it")
                => Rule::NONE.sql("{r}.provider"),
            ImportJobsChangedSince = f(ImportJobs,"changed_since",Time,"only conversations the provider changed at or after this time")
                => Rule::NONE.sql("{r}.since"),
            ImportJobsState = v(ImportJobs,"state",ImportJobStatus::NAMES,"where the job stands now; a claim held past its lifetime reads as waiting")
                => Rule::NONE.sql_clock(super::units::import_job_state),
            ImportJobsListed = f(ImportJobs,"listed",Number,"conversations the provider listed")
                => Rule::NONE.sql(super::units::import_job_count!("listed")),
            ImportJobsCaptured = f(ImportJobs,"captured",Number,"conversations captured and stored")
                => Rule::NONE.sql(super::units::import_job_count!("captured")),
            ImportJobsUnchanged = f(ImportJobs,"unchanged",Number,"conversations already in the archive as the provider has them")
                => Rule::NONE.sql(super::units::import_job_count!("unchanged")),
            ImportJobsFailed = f(ImportJobs,"failed",Number,"conversations that could not be captured")
                => Rule::NONE.sql(super::units::import_job_count!("failed")),
            ImportJobsDetail = f(ImportJobs,"detail",Substring,"the latest event's detail")
                => Rule::NONE.sql(super::units::import_job_count!("detail")),
            ImportJobsCreatedAt = f(ImportJobs,"created_at",Time,"when the job was started")
                => Rule::NONE.sql("{r}.created_at"),
            ImportJobsUpdatedAt = f(ImportJobs,"updated_at",Time,"when its latest event was recorded")
                => Rule::NONE.sql(super::units::IMPORT_JOB_UPDATED),
            ImportJobsClaimedBy = f(ImportJobs,"claimed_by",Match,"the extension instance holding an unexpired claim")
                => Rule::NONE.sql_clock(super::units::import_job_holder),
            ImportJobsSince = sp(ImportJobs,"since","Time of this row") => Rule::NONE.custom(custom::since),
            ImportJobsUntil = sp(ImportJobs,"until","Time of this row") => Rule::NONE.custom(custom::until),
            ImportJobsMonthDay = f(ImportJobs,"month_day",Match,MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({r}.created_at)"),
            MessagesAtTimeQuality = v(
                    Messages,
                    "at.time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(Messages, "at",TimeAttribute::Quality),
            MessagesAtPrecision = v(
                    Messages,
                    "at.precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(Messages, "at",TimeAttribute::Precision),
            BlocksAtTimeQuality = v(
                    Blocks,
                    "at.time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(Blocks, "at",TimeAttribute::Quality),
            BlocksAtPrecision = v(
                    Blocks,
                    "at.precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(Blocks, "at",TimeAttribute::Precision),
            ToolCallsAtTimeQuality = v(
                    ToolCalls,
                    "at.time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(ToolCalls, "at",TimeAttribute::Quality),
            ToolCallsAtPrecision = v(
                    ToolCalls,
                    "at.precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(ToolCalls, "at",TimeAttribute::Precision),
            EventsAtTimeQuality = v(
                    Events,
                    "at.time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(Events, "at",TimeAttribute::Quality),
            EventsAtPrecision = v(
                    Events,
                    "at.precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(Events, "at",TimeAttribute::Precision),
            DeliveriesAtTimeQuality = v(
                    Deliveries,
                    "at.time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(Deliveries, "at",TimeAttribute::Quality),
            DeliveriesAtPrecision = v(
                    Deliveries,
                    "at.precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(Deliveries, "at",TimeAttribute::Precision),
            SessionsStartedAtTimeQuality = v(
                    Sessions,
                    "started_at.time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(Sessions, "started",TimeAttribute::Quality),
            SessionsStartedAtPrecision = v(
                    Sessions,
                    "started_at.precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(Sessions, "started",TimeAttribute::Precision),
            DocumentsSourceTimeTimeQuality = v(
                    Documents,
                    "source_time.time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(Documents, "source_time",TimeAttribute::Quality),
            DocumentsSourceTimePrecision = v(
                    Documents,
                    "source_time.precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(Documents, "source_time",TimeAttribute::Precision),
            SessionsLastActiveTimeQuality = v(
                    Sessions,
                    "last_active.time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(Sessions, "last_active",TimeAttribute::Quality),
            SessionsLastActivePrecision = v(
                    Sessions,
                    "last_active.precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(Sessions, "last_active",TimeAttribute::Precision),
            ToolCallsResultAtTimeQuality = v(
                    ToolCalls,
                    "result_at.time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(ToolCalls, "result_at",TimeAttribute::Quality),
            ToolCallsResultAtPrecision = v(
                    ToolCalls,
                    "result_at.precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(ToolCalls, "result_at",TimeAttribute::Precision),
            DocumentsTimeQuality = v(
                    Documents,
                    "time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(Documents, "source_time",TimeAttribute::Quality),
            DocumentsPrecision = v(
                    Documents,
                    "precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(Documents, "source_time",TimeAttribute::Precision),
            MessagesTimeQuality = v(
                    Messages,
                    "time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(Messages, "at",TimeAttribute::Quality),
            MessagesPrecision = v(
                    Messages,
                    "precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(Messages, "at",TimeAttribute::Precision),
            BlocksTimeQuality = v(
                    Blocks,
                    "time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(Blocks, "at",TimeAttribute::Quality),
            BlocksPrecision = v(
                    Blocks,
                    "precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(Blocks, "at",TimeAttribute::Precision),
            ToolCallsTimeQuality = v(
                    ToolCalls,
                    "time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(ToolCalls, "at",TimeAttribute::Quality),
            ToolCallsPrecision = v(
                    ToolCalls,
                    "precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(ToolCalls, "at",TimeAttribute::Precision),
            EventsTimeQuality = v(
                    Events,
                    "time_quality",
                    &TIME_QUALITIES,
                    SOURCE_TIME_QUALITY_HELP,
                )
                => Rule::NONE.time_attribute(Events, "at",TimeAttribute::Quality),
            EventsPrecision = v(
                    Events,
                    "precision",
                    &TIME_PRECISIONS,
                    SOURCE_TIME_PRECISION_HELP,
                )
                => Rule::NONE.time_attribute(Events, "at",TimeAttribute::Precision),
            DocumentsId = f(Documents, "id", Prefix, "document ID or a unique prefix").reference(Documents)
                => Rule::NONE.sql("{r}.id"),
            DocumentsOrigin = f(Documents, "origin", Match, "the provider export family").origins()
                => Rule::NONE.sql("{r}.origin"),
            DocumentsPurpose = v(
                    Documents,
                    "purpose",
                    DocumentPurpose::NAMES,
                    "instruction, context, memory or transcript",
                )
                => Rule::NONE.sql("{r}.purpose"),
            DocumentsAuthorship = v(
                    Documents,
                    "authorship",
                    DocumentAuthorship::NAMES,
                    "who wrote the text; unknown when the source does not say",
                )
                .stored_unknown("unknown")
                => Rule::NONE.sql("{r}.authorship"),
            DocumentsTitle = f(Documents, "title", Substring, "the supplied source title")
                => Rule::NONE.sql("{r}.title"),
            DocumentsSince = sp(
                    Documents,
                    "since",
                    "source-record time on or after the time",
                )
                => Rule::NONE.custom(custom::since),
            DocumentsUntil = sp(
                    Documents,
                    "until",
                    "source-record time before the instant or through the logical day",
                )
                => Rule::NONE.custom(custom::until),
            DocumentsSourceTime = f(
                    Documents,
                    "source_time",
                    Time,
                    "the provider's source-record time",
                )
                => Rule::NONE.sql("{r}.at"),
            DocumentsVersions = f(
                    Documents,
                    "versions",
                    Number,
                    "the number of distinct versions its sources hold",
                )
                => Rule::NONE.sql("(SELECT count(DISTINCT ds.hash) FROM document_parse ds WHERE ds.document_id={r}.id)"),
            SessionsId = f(Sessions, "id", Prefix, "session ID or a unique prefix").reference(Sessions)
                => Rule::NONE.sql("{s}.id"),
            SessionsOrigin = f(Sessions, "origin", Match, "the origins declared by the daemon").origins()
                => Rule::NONE.sql("{s}.origin"),
            SessionsPhysical = f(
                    Sessions,
                    "physical",
                    Bool,
                    "list physical sessions one by one instead of logical sessions",
                )
                => Rule::NONE.sql("1").custom(custom::physical),
            SessionsKind = v(
                    Sessions,
                    "kind",
                    SessionKind::NAMES,
                    "who started the session: main, or one another session spawned",
                )
                => Rule::NONE.sql("{s}.kind"),
            SessionsTitle = f(Sessions, "title", Substring, "the displayed title")
                => Rule::NONE.sql_fn(sessions_title),
            SessionsRepo = sp(Sessions, "repo", "the repository: name, owner/name or URL").scalar()
                => Rule::NONE.custom(custom::repo).sql_fn(|a| places::session(&a.s, "repo")),
            SessionsRepoBasis = v(
                    Sessions,
                    "repo_basis",
                    &["record", "nearest", "unknown"],
                    "how the shown repository is known: a record of that time, or the nearest one",
                )
                .stored_unknown("unknown")
                => Rule::NONE.sql_fn(|a| places::session_basis(&a.s)),
            SessionsBranch = f(Sessions, "branch", Match, "the git branch, as recorded")
                => Rule::NONE.sql("{s}.branch"),
            SessionsCommit = sp(
                    Sessions,
                    "commit",
                    "reported Git commit ID (prefix comparison, 7+ hex digits, not authorship)",
                )
                => Rule::NONE.custom(custom::commit),
            SessionsIssue = sp(Sessions,"issue","a GitHub issue URL witnessed in tool output")
                => Rule::NONE.custom(custom::issue),
            SessionsPr = sp(Sessions, "pr", "a pull request linked to the session")
                => Rule::NONE.custom(custom::pr),
            SessionsOutcome = v(
                    Sessions,
                    "outcome",
                    SESSION_OUTCOMES,
                    "the session's outcome note",
                )
                => Rule::NONE.sql_fn(sessions_outcome),
            SessionsHidden = f(Sessions, "hidden", Bool, "has a hidden note")
                => Rule::NONE.sql_fn(sessions_hidden),
            SessionsCwd = sp(
                    Sessions,
                    "cwd",
                    "working directory, and the directories below it",
                )
                .scalar()
                => Rule::NONE.custom(custom::cwd).sql("{s}.cwd"),
            // Gone: an export that lists every conversation of the session's account
            // (one input, or every input of its import) holds messages newer than the
            // session's last activity and does not hold the session; or the newest
            // chain of an input that states the session states it gone (the Drive
            // collector's listing of a removed prompt).
            SessionsSource = v(
                    Sessions,
                    "source",
                    &["present", "missing", "gone"],
                    "whether a transcript was stored, and whether its source (a newer export of its account, the Drive folder) still holds it",
                )
                => Rule::NONE.sql("CASE WHEN {s}.has_transcript = 0 THEN 'missing' WHEN EXISTS(SELECT 1 FROM session_parse {s}_g WHERE {s}_g.session_id={s}.id AND json_extract({s}_g.session_json,'$.gone')=1 AND {s}_g.chain=(SELECT max({s}_n.chain) FROM session_parse {s}_n WHERE {s}_n.input_pk={s}_g.input_pk AND {s}_n.session_id={s}_g.session_id)) THEN 'gone' WHEN EXISTS(SELECT 1 FROM complete_export {s}_e JOIN input_key {s}_ei ON {s}_ei.pk={s}_e.input_pk WHERE {s}_e.origin={s}.origin AND {s}_e.latest_at>{s}.last_active_at AND NOT EXISTS(SELECT 1 FROM session_parse {s}_p JOIN input_key {s}_pi ON {s}_pi.pk={s}_p.input_pk WHERE {s}_p.session_id={s}.id AND ({s}_pi.pk={s}_e.input_pk OR {s}_pi.id IN (SELECT {s}_m.input FROM import_member {s}_m JOIN import_member {s}_x ON {s}_x.import_id={s}_m.import_id WHERE {s}_x.input={s}_ei.id)))) THEN 'gone' ELSE 'present' END"),
            SessionsLive = sv(
                    Sessions,
                    "live",
                    LIVE_STATES,
                    "the live state now, from hook events, processes and the registry",
                )
                => Rule::NONE.custom(custom::live).sql_clock(sessions_live),
            SessionsWaiting = sp(Sessions, "waiting", "the live state is waiting").boolean()
                => Rule::NONE.custom(custom::waiting).sql_clock(sessions_waiting),
            SessionsRunning = sp(
                    Sessions,
                    "running",
                    "the live state is working, waiting, idle or unknown",
                )
                .boolean()
                => Rule::NONE.custom(custom::running).sql_clock(sessions_running),
            SessionsWaitingOn = v(
                    Sessions,
                    "waiting_on",
                    polylogue_model::live::WaitingOn::NAMES,
                    "what a waiting session waits for from the operator",
                )
                => Rule::NONE.sql_clock(sessions_waiting_on),
            SessionsStall = v(
                    Sessions,
                    "stall",
                    polylogue_model::live::Stall::NAMES,
                    "what a stalled session waits for that is not the operator",
                )
                => Rule::NONE.sql_clock(sessions_stall),
            SessionsProcessAlive = f(
                    Sessions,
                    "process_alive",
                    Bool,
                    "whether the session's harness process is alive; empty when no process was observed",
                )
                => Rule::NONE.sql_clock(sessions_process_alive),
            SessionsHarnessStatus = f(
                    Sessions,
                    "harness_status",
                    Match,
                    "the harness registry's own word for the session's status",
                )
                => Rule::NONE.sql("json_extract({s}.live_facts, '$.harness_status.word')"),
            SessionsOpenTool = f(
                    Sessions,
                    "open_tool",
                    Match,
                    "the tool of the call running now",
                )
                => Rule::NONE.sql("json_extract({s}.live_facts, '$.open_call.tool')"),
            SessionsEditedFiles = f(
                    Sessions,
                    "edited_files",
                    Substring,
                    "structured edit paths since the last observed commit touching each path",
                )
                => Rule::NONE.sql("(SELECT group_concat(fp.value, char(10)) FROM json_each({s}.live_facts, '$.edited_files') fp)"),
            SessionsTask = f(
                    Sessions,
                    "task",
                    Match,
                    "the live task, when a task is stated explicitly",
                )
                => Rule::NONE.sql("json_extract({s}.live_facts, '$.task')"),
            SessionsLiveUntil = f(
                    Sessions,
                    "live_until",
                    Time,
                    "when the live state or stall changes with no new events; empty when only new events can change it",
                )
                => Rule::NONE.sql_clock(sessions_live_until),
            SessionsLiveSince = f(
                    Sessions,
                    "live_since",
                    Time,
                    "when the current live activity began",
                )
                => Rule::NONE.sql_clock(sessions_live_since),
            SessionsLastEventAt = f(
                    Sessions,
                    "last_event_at",
                    Time,
                    "time of the last recorded live event, including hooks",
                )
                => Rule::NONE.sql("{s}.live_last_at"),
            SessionsTodo = f(
                    Sessions,
                    "todo",
                    Substring,
                    "the harness's in-progress todo item, as recorded",
                )
                => Rule::NONE.sql("json_extract({s}.live_facts, '$.todo')"),
            SessionsLiveRank = f(
                    Sessions,
                    "live_rank",
                    Number,
                    "0 waiting, 1 working, 2 idle, 3 unknown, 4 stale, 5 ended: the order the running list uses",
                )
                => Rule::NONE.sql_clock(sessions_live_rank),
            SessionsPeers = f(
                    Sessions,
                    "peers",
                    Substring,
                    "other working, waiting or idle sessions in the same repository, or the same working directory without one",
                )
                => Rule::NONE.sql_clock(sessions_peers),
            SessionsHarness = f(
                    Sessions,
                    "harness",
                    Match,
                    "Claude Code or the originating client named by this Codex thread, unknown without consistent evidence",
                )
                => Rule::NONE.sql("{s}.harness"),
            SessionsModel = sp(Sessions, "model", "a model that wrote at least one message").scalar()
                => Rule::NONE.custom(custom::model).sql_fn(|a| session_sql::model(&a.s)),
            SessionsProject = sp(
                    Sessions,
                    "project",
                    "a project it worked in: a repository or directory name, or a path",
                )
                .scalar()
                => Rule::NONE.custom(custom::project).sql_fn(|a| places::session(&a.s, "project")),
            SessionsStartedIn = sp(
                    Sessions,
                    "started_in",
                    "the project its tree's root session started in",
                )
                .scalar()
                => Rule::NONE.custom(custom::started_in).sql_fn(|a| places::started_in(&a.s)),
            SessionsTag = sp(
                    Sessions,
                    "tag",
                    "a tag note; tag:key:value for key:value tags",
                )
                => Rule::NONE.custom(custom::tag),
            SessionsHas = sv(
                    Sessions,
                    "has",
                    &SESSION_HAS_NAMES,
                    "the session has thinking, tool calls, errors, …",
                )
                => Rule::NONE.custom(custom::has),
            SessionsParent = sp(Sessions, "parent", "sessions linked from the given session")
                => Rule::NONE.custom(custom::parent),
            SessionsRoot = sp(
                    Sessions,
                    "root",
                    "sessions whose explicit ancestry has the given root",
                ).reference(Sessions)
                => Rule::NONE.custom(custom::root).sql_fn(sessions_root),
            SessionsDepth = f(Sessions, "depth", Number, "depth in the explicit provider lineage")
                => Rule::NONE.sql_fn(sessions_depth),
            SessionsLink = sp(
                    Sessions,
                    "link",
                    "the kind of an incoming link; link:fork, link:resume",
                )
                => Rule::NONE.custom(custom::link),
            SessionsContinues = sp(
                    Sessions,
                    "continues",
                    "sessions continuing the given session",
                )
                => Rule::NONE.custom(custom::continues),
            SessionsContinuedBy = sp(
                    Sessions,
                    "continued_by",
                    "sessions the given session continues",
                )
                => Rule::NONE.custom(custom::continued_by),
            SessionsConnected = sp(
                    Sessions,
                    "connected",
                    "every session connected to the given one through links",
                )
                => Rule::NONE.custom(custom::connected),
            SessionsFamily = sp(
                    Sessions,
                    "family",
                    "the given session's parent and the parent's other children",
                )
                => Rule::NONE.custom(custom::family),
            SessionsPath = sp(
                    Sessions,
                    "path",
                    "a file path the session read, wrote or edited",
                )
                => Rule::NONE.custom(custom::session_tool_call),
            SessionsTool = sp(Sessions, "tool", "the session made such a tool call")
                => Rule::NONE.custom(custom::session_tool_call),
            SessionsAction = sp(Sessions, "action", "the session made such a tool call")
                => Rule::NONE.custom(custom::session_tool_call),
            SessionsStarted = f(Sessions, "started", Time, "first own message or event")
                => Rule::NONE.sql("{s}.started_at"),
            SessionsFirstSeen = f(
                    Sessions,
                    "first_seen",
                    Time,
                    "when Polylogue first had any of its messages",
                )
                => Rule::NONE.sql_fn(session_first_seen),
            SessionsSeenBy = sp(
                    Sessions,
                    "seen_by",
                    "what Polylogue had seen by the time (asked of messages, blocks, tool calls, events and notes)",
                )
                => Rule::NONE.custom(custom::seen_by),
            SessionsLastActive = f(Sessions, "last_active", Time, "latest recorded message time across the listed session")
                => Rule::NONE.sql("{s}.last_active_at"),
            SessionsLogicalLastActive = f(Sessions, "logical_last_active", Time, "latest activity across the logical session, recorded on its root")
                => Rule::NONE.sql("{s}.logical_active_at"),
            SessionsSince = sp(Sessions, "since", "active on or after the time")
                => Rule::NONE.custom(custom::since),
            SessionsUntil = sp(
                    Sessions,
                    "until",
                    "begun before the instant or through the logical day",
                )
                => Rule::NONE.custom(custom::until),
            SessionsMessages = f(Sessions, "messages", Number, "own messages")
                => Rule::NONE.summary(Expr::Count("message_count")),
            SessionsHumanPrompts = f(Sessions, "human_prompts", Number, "own prose prompts")
                => Rule::NONE.summary(Expr::Count("human_prompt_count")),
            SessionsHumanCommands = f(Sessions, "human_commands", Number, "own typed commands")
                => Rule::NONE.summary(Expr::Count("human_command_count")),
            SessionsWords = f(Sessions, "words", Number, "words in own prose")
                => Rule::NONE.summary(Expr::Count("word_count")),
            SessionsToolCalls = f(Sessions, "tool_calls", Number, "own tool calls")
                => Rule::NONE.summary(Expr::Count("tool_call_count")),
            SessionsErrors = f(
                    Sessions,
                    "errors",
                    Number,
                    "own tool calls with outcome error",
                )
                => Rule::NONE.summary(Expr::Count("error_count")),
            SessionsInputTokens = f(Sessions, "input_tokens", Number, "summed over own model responses; unknown when none reports it")
                => Rule::NONE.sql_fn(sessions_input_tokens),
            SessionsOutputTokens = f(
                    Sessions,
                    "output_tokens",
                    Number,
                    "without reasoning_tokens; summed over own model responses; unknown when none reports it",
                )
                => Rule::NONE.sql_fn(sessions_output_tokens),
            SessionsReasoningTokens = f(
                    Sessions,
                    "reasoning_tokens",
                    Number,
                    "reasoning the source counts apart from output_tokens, summed over own model responses; unknown when none reports it",
                )
                => Rule::NONE.sql_fn(sessions_reasoning_tokens),
            SessionsCacheReadTokens = f(
                    Sessions,
                    "cache_read_tokens",
                    Number,
                    "summed over own model responses; unknown when none reports it",
                )
                => Rule::NONE.sql_fn(sessions_cache_read_tokens),
            SessionsCacheWriteTokens = f(
                    Sessions,
                    "cache_write_tokens",
                    Number,
                    "summed over own model responses; unknown when none reports it",
                )
                => Rule::NONE.sql_fn(sessions_cache_write_tokens),
            SessionsCost = f(
                    Sessions,
                    "cost",
                    Money,
                    "own cost; a lower bound when unpriced_responses is above 0; unknown when nothing is priced",
                )
                => Rule::NONE.sql_fn(sessions_cost),
            SessionsUnpricedResponses = f(
                    Sessions,
                    "unpriced_responses",
                    Number,
                    "own responses without a price",
                )
                => Rule::NONE.sql_fn(sessions_unpriced_responses),
            SessionsTreeCost = f(
                    Sessions,
                    "tree_cost",
                    Money,
                    "own cost plus every session below in the subagent tree",
                )
                => Rule::NONE.sql_fn(sessions_tree_cost),
            SessionsTreeUnpricedResponses = f(
                    Sessions,
                    "tree_unpriced_responses",
                    Number,
                    "responses without a price in the session and every session below in the subagent tree",
                )
                => Rule::NONE.sql_fn(sessions_tree_unpriced_responses),
            SessionsWallSpan = f(
                    Sessions,
                    "wall_span",
                    Duration,
                    "Elapsed time between first and last own recorded time",
                )
                => Rule::NONE.summary(Expr::Span("wall_ms")),
            SessionsClusteredTime = f(
                    Sessions,
                    "clustered_time",
                    Duration,
                    "Union of consecutive message gaps at most 5 minutes, extended across paired tools",
                )
                => Rule::NONE.summary(Expr::Span("clustered_ms")),
            SessionsToolTime = f(
                    Sessions,
                    "tool_time",
                    Duration,
                    "Sum of strictly positive paired tool intervals; untimed calls counted separately",
                )
                => Rule::NONE.summary(Expr::Span("tool_sum_ms")),
            SessionsToolTimeUnion = f(
                    Sessions,
                    "tool_time_union",
                    Duration,
                    "Union of strictly positive paired tool intervals",
                )
                => Rule::NONE.summary(Expr::Span("tool_union_ms")),
            SessionsToolUntimed = f(
                    Sessions,
                    "tool_untimed",
                    Number,
                    "Own tool calls whose durations are unknown; shown beside tool-time sums",
                )
                => Rule::NONE.summary(Expr::Span("tool_untimed")),
            SessionsEndsWith = f(
                    Sessions,
                    "ends_with",
                    Match,
                    "Kind of the last recorded own item",
                )
                .stored_unknown("unknown")
                => Rule::NONE.summary(Expr::Span("ends_with")),
            SessionsLastStopReason = f(
                    Sessions,
                    "last_stop_reason",
                    Match,
                    "Last model stop reason as recorded",
                )
                => Rule::NONE.summary(Expr::Span("last_stop_reason")),
            SessionsTimeSource = f(
                    Sessions,
                    "time_source",
                    Match,
                    "Messages, or events when there are no messages",
                )
                .stored_unknown("absent")
                => Rule::NONE.summary(Expr::Span("time_source")),
            SessionsWaitingModel = f(
                    Sessions,
                    "waiting_model",
                    Duration,
                    "Wall time waiting for the model",
                )
                => Rule::NONE.summary(Expr::Waiting("model")),
            SessionsWaitingHuman = f(
                    Sessions,
                    "waiting_human",
                    Duration,
                    "Wall time waiting for the human",
                )
                => Rule::NONE.summary(Expr::Waiting("human")),
            SessionsHumanWords = f(Sessions, "human_words", Number, "Own human words")
                => Rule::NONE.summary(Expr::Count("human_word_count")),
            SessionsModelWords = f(Sessions, "model_words", Number, "Own model words")
                => Rule::NONE.summary(Expr::Count("model_word_count")),
            SessionsThinkingMessages = f(
                    Sessions,
                    "thinking_messages",
                    Number,
                    "Own thinking messages",
                )
                => Rule::NONE.summary(Expr::Count("thinking_count")),
            SessionsCompactions = f(Sessions, "compactions", Number, "Own compactions")
                => Rule::NONE.summary(Expr::Count("compaction_count")),
            SessionsSimilar = sp(Sessions, "similar", "semantic similarity (a ranking)")
                => Rule::NONE.custom(custom::near),
            SessionsOutput = sp(Sessions, "output", "words in tool output") => Rule::NONE.custom(custom::output),
            SessionsThinking = sp(Sessions, "thinking", "words in thinking")
                => Rule::NONE.custom(custom::thinking),
            MessagesId = f(Messages, "id", Prefix, "message ID").reference(Messages) => Rule::NONE.sql("{m}.id"),
            MessagesRole = v(Messages, "role", Role::NAMES, "who the source says spoke")
                => Rule::NONE.sql("{m}.role"),
            MessagesWrittenBy = v(Messages, "written_by", WrittenBy::NAMES, "who wrote it").stored_unknown("unknown")
                => Rule::NONE.sql("{m}.written_by"),
            MessagesPromptKind = v(
                    Messages,
                    "prompt_kind",
                    PromptKind::NAMES,
                    "for user messages: prose, command, or text the harness or another model wrote",
                )
                => Rule::NONE.sql("{m}.prompt_kind"),
            MessagesModel = f(Messages, "model", Match, "the model that wrote it") => Rule::NONE.sql("{m}.model"),
            MessagesWorkedIn = sp(
                    Messages,
                    "worked_in",
                    "for model responses: the project worked on; several share one response",
                )
                .scalar()
                => Rule::NONE.custom(custom::worked_in).sql_fn(|a| places::response(&a.m, &a.s)),
            MessagesWorkBasis = v(
                    Messages,
                    "work_basis",
                    &["stated", "command", "same_turn", "carried", "start", "unknown"],
                    "how worked_in is known: its own calls, paths in its commands, the turn's, an earlier turn's, or the starting directory",
                )
                .stored_unknown("unknown")
                => Rule::NONE.sql_fn(|a| places::response_basis(&a.m, &a.s)),
            MessagesStartedIn = sp(
                    Messages,
                    "started_in",
                    "the project its session's tree started in",
                )
                .scalar()
                => Rule::NONE.custom(custom::started_in).sql_fn(|a| places::started_in(&a.s)),
            MessagesAt = f(Messages, "at", Time, "provider time") => Rule::NONE.sql("{m}.at"),
            MessagesFirstSeen = f(
                    Messages,
                    "first_seen",
                    Time,
                    "when Polylogue first had its bytes",
                )
                => Rule::NONE.sql_fn(message_first_seen),
            MessagesSeenBy = sp(
                    Messages,
                    "seen_by",
                    "first seen by the time: what Polylogue had seen then",
                )
                => Rule::NONE.custom(custom::seen_by),
            MessagesDuplicate = f(
                    Messages,
                    "duplicate",
                    Bool,
                    "a turn another input of the session also holds, shown from that input",
                )
                => Rule::NONE.sql("({m}.duplicate_of IS NOT NULL)"),
            MessagesActive = f(Messages, "active", Bool, "on the active path")
                => Rule::NONE.sql("{m}.on_active_path"),
            MessagesHas = sv(
                    Messages,
                    "has",
                    &MESSAGE_HAS_NAMES,
                    "the message has thinking, tool calls, attachments or code",
                )
                => Rule::NONE.custom(custom::has),
            MessagesWords = f(Messages, "words", Number, "words in its text") => Rule::NONE.sql("{m}.words"),
            MessagesInputTokens = f(Messages, "input_tokens", Number, "") => Rule::NONE.sql("{m}.input_tokens"),
            MessagesOutputTokens = f(Messages, "output_tokens", Number, "without reasoning_tokens")
                => Rule::NONE.sql("{m}.output_tokens"),
            MessagesReasoningTokens = f(
                    Messages,
                    "reasoning_tokens",
                    Number,
                    "reasoning the source counts apart from output_tokens",
                )
                => Rule::NONE.sql("{m}.reasoning_tokens"),
            MessagesCacheReadTokens = f(Messages, "cache_read_tokens", Number, "")
                => Rule::NONE.sql("{m}.cache_read_tokens"),
            MessagesCacheWriteTokens = f(Messages, "cache_write_tokens", Number, "")
                => Rule::NONE.sql("{m}.cache_write_tokens"),
            MessagesCost = f(
                    Messages,
                    "cost",
                    Money,
                    "per message; unknown when unpriced",
                )
                // Priced on read under the archive's catalog (store `cost.rs`).
                => Rule::NONE.sql(
                    "pl_cost({m}.model,{m}.at,{m}.input_tokens,{m}.output_tokens,\
                     {m}.cache_read_tokens,{m}.cache_write_tokens,{m}.reasoning_tokens,\
                     {m}.cache_write_long_tokens,{m}.service_tier,{m}.speed)",
                ),
            MessagesStopReason = f(Messages, "stop_reason", Match, "") => Rule::NONE.sql("{m}.stop_reason"),
            MessagesSince = sp(Messages, "since", "at or after the time") => Rule::NONE.custom(custom::since),
            MessagesUntil = sp(
                    Messages,
                    "until",
                    "before the instant or through the logical day",
                )
                => Rule::NONE.custom(custom::until),
            MessagesSimilar = sp(Messages, "similar", "semantic similarity (a ranking)")
                => Rule::NONE.custom(custom::near),
            MessagesOutput = sp(Messages, "output", "words in tool output") => Rule::NONE.custom(custom::output),
            MessagesThinking = sp(Messages, "thinking", "words in thinking")
                => Rule::NONE.custom(custom::thinking),
            BlocksId = f(Blocks, "id", Special, "the block as a reference").reference_argument()
                => Rule::NONE.sql("pl_reference('block',{m}.id,coalesce({b}.source_position,{b}.position))").custom(custom::block_id),
            BlocksMessage = f(
                    Blocks,
                    "message",
                    Prefix,
                    "the message containing the block",
                )
                .reference(Messages)
                => Rule::NONE.sql("{m}.id"),
            BlocksKind = v(Blocks, "kind", BlockKind::NAMES, "the block kind") => Rule::NONE.sql("{b}.kind"),
            BlocksMediaType = f(Blocks, "media_type", Match, "") => Rule::NONE.sql("{b}.media_type"),
            BlocksFileName = f(Blocks, "file_name", Substring, "") => Rule::NONE.sql("{b}.file_name"),
            BlocksAt = f(Blocks, "at", Time, "the message's time") => Rule::NONE.sql("{m}.at"),
            BlocksFirstSeen = f(
                    Blocks,
                    "first_seen",
                    Time,
                    "when Polylogue first had its message's bytes",
                )
                => Rule::NONE.sql_fn(message_first_seen),
            BlocksSeenBy = sp(
                    Blocks,
                    "seen_by",
                    "its message first seen by the time",
                )
                => Rule::NONE.custom(custom::seen_by),
            BlocksSince = sp(Blocks, "since", "at or after the time") => Rule::NONE.custom(custom::since),
            BlocksUntil = sp(
                    Blocks,
                    "until",
                    "before the instant or through the logical day",
                )
                => Rule::NONE.custom(custom::until),
            AttachmentsMessage = f(Attachments, "message", Prefix, "the message holding the attachment").reference(Messages)
                => Rule::NONE.sql("{m}.id"),
            AttachmentsBlock = f(Attachments, "block", Number, "original block position")
                => Rule::NONE.sql("json_extract({r}.value,'$.block')"),
            AttachmentsPosition = f(Attachments, "position", Number, "attachment position within its block")
                => Rule::NONE.sql("{r}.key"),
            AttachmentsName = f(Attachments, "name", Substring, "file name as recorded")
                => Rule::NONE.sql("json_extract({r}.value,'$.name')"),
            AttachmentsMediaType = f(Attachments, "media_type", Match, "recorded media type")
                => Rule::NONE.sql("json_extract({r}.value,'$.media_type')"),
            AttachmentsSize = f(Attachments, "size", Number, "stored length or stated byte count when known")
                => Rule::NONE.sql("json_extract({r}.value,'$.size')"),
            AttachmentsAvailability = v(Attachments, "availability", &["present", "unavailable", "failed"], "whether this read can open the attachment")
                => Rule::NONE.sql("json_extract({r}.value,'$.availability')"),
            AttachmentsSupplier = v(Attachments, "supplied_by", &["operator", "model", "tool"], "who supplied the file")
                => Rule::NONE.sql(ATTACHMENT_SUPPLIER),
            AttachmentsReason = f(Attachments, "reason", Substring, "why the file cannot be opened")
                => Rule::NONE.sql("json_extract({r}.value,'$.reason')"),
            AttachmentsBlob = f(Attachments, "blob", Prefix, "the body hash named by the source")
                => Rule::NONE.sql("json_extract({r}.value,'$.blob')"),
            AttachmentsStatedSize = f(Attachments, "stated_size", Number, "size stated when the stored length differs or the named body is missing")
                => Rule::NONE.sql("json_extract({r}.value,'$.stated_size')"),
            AttachmentsSourceId = f(Attachments, "source_id", Match, "file identifier from the provider")
                => Rule::NONE.sql("json_extract({r}.value,'$.source_id')"),
            AttachmentsAt = f(Attachments, "at", Time, "the message time")
                => Rule::NONE.sql("{m}.at"),
            AttachmentsDuplicate = f(Attachments, "duplicate", Bool, "its message is duplicated in another input")
                => Rule::NONE.sql("({m}.duplicate_of IS NOT NULL)"),
            AttachmentsActive = f(Attachments, "active", Bool, "its message is on the active path")
                => Rule::NONE.sql("{m}.on_active_path"),
            AttachmentsMonthDay = f(Attachments, "month_day", Match, MONTH_DAY_HELP)
                => Rule::NONE.sql("pl_month_day({m}.at)"),
            AttachmentsAtTimeQuality = v(Attachments, "at.time_quality", &TIME_QUALITIES, SOURCE_TIME_QUALITY_HELP)
                => Rule::NONE.time_attribute(Attachments, "at", TimeAttribute::Quality),
            AttachmentsAtPrecision = v(Attachments, "at.precision", &TIME_PRECISIONS, SOURCE_TIME_PRECISION_HELP)
                => Rule::NONE.time_attribute(Attachments, "at", TimeAttribute::Precision),
            AttachmentsTimeQuality = v(Attachments, "time_quality", &TIME_QUALITIES, SOURCE_TIME_QUALITY_HELP)
                => Rule::NONE.time_attribute(Attachments, "at", TimeAttribute::Quality),
            AttachmentsPrecision = v(Attachments, "precision", &TIME_PRECISIONS, SOURCE_TIME_PRECISION_HELP)
                => Rule::NONE.time_attribute(Attachments, "at", TimeAttribute::Precision),
            AttachmentsSince = sp(Attachments, "since", "at or after the time") => Rule::NONE.custom(custom::since),
            AttachmentsUntil = sp(Attachments, "until", "before the instant or through the logical day") => Rule::NONE.custom(custom::until),
            AttachmentsSeenBy = sp(Attachments, "seen_by", "its message first seen by the time") => Rule::NONE.custom(custom::seen_by),
            ToolCallsId = f(ToolCalls, "id", Special, "the call as a reference").reference_argument()
                => Rule::NONE.sql("pl_reference('tool',{s}.id,{t}.call_id)").custom(custom::tool_call_id),
            ToolCallsBlock = f(ToolCalls, "block", Match, "the exact call block for read and trace").reference_argument()
                => Rule::NONE.sql("pl_reference('block',{m}.id,coalesce({cb}.source_position,{cb}.position))"),
            ToolCallsMessage = f(
                    ToolCalls,
                    "message",
                    Prefix,
                    "the message containing the call",
                )
                .reference(Messages)
                => Rule::NONE.sql("{m}.id"),
            ToolCallsTool = f(ToolCalls, "tool", Match, "the tool name as written") => Rule::NONE.sql("{t}.tool"),
            ToolCallsMcpServer = sp(
                    ToolCalls,
                    "mcp_server",
                    "for MCP tools, the server part of the name",
                )
                .scalar()
                => Rule::NONE.custom(custom::mcp_server).sql_fn(|a| mcp_server_name(&format!("{}.tool", a.t))),
            ToolCallsAction = v(
                    ToolCalls,
                    "action",
                    polylogue_model::ToolAction::NAMES,
                    "shell, file_read, file_write, file_edit, search, web, …",
                )
                => Rule::NONE.sql("{t}.action"),
            ToolCallsCommand = sp(ToolCalls, "command", "the shell command (substring)").scalar()
                => Rule::NONE.custom(custom::tool_call_text).sql("{t}.command"),
            ToolCallsCommandNorm = f(
                    ToolCalls,
                    "command_norm",
                    Match,
                    "the normalized command: cargo test, git commit",
                )
                => Rule::NONE.sql("{t}.command_norm"),
            ToolCallsInput = sp(ToolCalls, "input", "text inside the arguments (substring)")
                => Rule::NONE.custom(custom::input),
            ToolCallsOutput = sp(ToolCalls, "output", "words in the result") => Rule::NONE.custom(custom::output),
            ToolCallsPath = sp(
                    ToolCalls,
                    "path",
                    "a file path in the arguments (substring)",
                )
                .scalar()
                => Rule::NONE.custom(custom::tool_call_text).sql("{t}.path"),
            ToolCallsRepo = sp(
                    ToolCalls,
                    "repo",
                    "a repository the call names, else its response's: name, owner/name or URL",
                )
                .scalar()
                => Rule::NONE.custom(custom::repo).sql_fn(|a| places::call(&a.t, &a.m, &a.s, "repo")),
            ToolCallsProject = sp(
                    ToolCalls,
                    "project",
                    "a project the call names, else its response's",
                )
                .scalar()
                => Rule::NONE.custom(custom::project).sql_fn(|a| places::call(&a.t, &a.m, &a.s, "project")),
            ToolCallsOutcome = v(
                    ToolCalls,
                    "outcome",
                    CallOutcome::NAMES,
                    "ok, error, pending or unknown",
                )
                .stored_unknown("unknown")
                => Rule::NONE.custom(custom::tool_call_outcome).sql_fn(call_outcome),
            ToolCallsIdx = f(
                    ToolCalls,
                    "idx",
                    Number,
                    "the call block position in its message",
                )
                => Rule::NONE.sql("{cb}.position"),
            ToolCallsPosition = f(
                    ToolCalls,
                    "position",
                    Number,
                    "the call position in the complete session call order",
                )
                => Rule::NONE.sql_fn(super::units::call_position),
            ToolCallsExitCode = f(ToolCalls, "exit_code", Number, "") => Rule::NONE.sql("{t}.exit_code"),
            ToolCallsAt = f(ToolCalls, "at", Time, "") => Rule::NONE.sql("{t}.at"),
            ToolCallsResultAt = f(
                    ToolCalls,
                    "result_at",
                    Time,
                    "source time of the message or notification reporting the result",
                )
                => Rule::NONE.sql("{t}.result_at"),
            ToolCallsReportedDuration = f(
                    ToolCalls,
                    "reported_duration",
                    Duration,
                    "provider-reported tool duration in milliseconds; unknown when absent",
                )
                => Rule::NONE.sql("{t}.reported_duration_ms"),
            ToolCallsLogicalReadBytes = f(
                    ToolCalls,
                    "logical_read_bytes",
                    Number,
                    "bytes read calls returned, from the page cache, pipes and terminals as well as storage, by the harness process and children it waited for during the call",
                )
                => Rule::NONE.sql_fn(|a| tool_call_used(a, "logical_read_bytes")),
            ToolCallsLogicalWriteBytes = f(
                    ToolCalls,
                    "logical_write_bytes",
                    Number,
                    "bytes passed to write calls, whatever they went to, by the harness process and children it waited for during the call",
                )
                => Rule::NONE.sql_fn(|a| tool_call_used(a, "logical_write_bytes")),
            ToolCallsStorageReadBytes = f(
                    ToolCalls,
                    "storage_read_bytes",
                    Number,
                    "bytes the kernel fetched from storage, by the harness process and children it waited for during the call",
                )
                => Rule::NONE.sql_fn(|a| tool_call_used(a, "storage_read_bytes")),
            ToolCallsStorageWriteBytes = f(
                    ToolCalls,
                    "storage_write_bytes",
                    Number,
                    "bytes it caused to be sent to storage, by the harness process and children it waited for during the call",
                )
                => Rule::NONE.sql_fn(|a| tool_call_used(a, "storage_write_bytes")),
            ToolCallsCpuTime = f(
                    ToolCalls,
                    "cpu_time",
                    Duration,
                    "processor time of the harness process and children it waited for during the call",
                )
                => Rule::NONE.sql_fn(|a| tool_call_used(a, "cpu_ms")),
            ToolCallsIoAttribution = v(
                    ToolCalls,
                    "io_attribution",
                    &["exclusive", "overlapped", "shared", "unmeasured"],
                    "what else the figures can include: nothing known, another call of the session, or another session in the same process",
                )
                => Rule::NONE.sql_fn(tool_call_io_attribution),
            ToolCallsIoUnavailable = f(
                    ToolCalls,
                    "io_unavailable",
                    Substring,
                    "why it has no I/O figures",
                )
                => Rule::NONE.sql_fn(tool_call_io_unavailable),
            ToolCallsHeadCommit = sp(
                    ToolCalls,
                    "head_commit",
                    "a commit that appeared in a HEAD log while the call ran (ID prefix, 7+ hex digits); see head_attribution",
                )
                => Rule::NONE.custom(custom::head_commit),
            ToolCallsHeadCommits = f(
                    ToolCalls,
                    "head_commits",
                    Substring,
                    "the commits that appeared in the HEAD logs of the worktrees it names while it ran, by full ID",
                )
                => Rule::NONE.sql_fn(tool_call_head_commits),
            ToolCallsHeadAttribution = v(
                    ToolCalls,
                    "head_attribution",
                    &["reported", "during", "overlapped", "none", "unmeasured"],
                    "how far those commits are the call's: its output reported them, they appeared while it ran and no other recorded call had them, or another call had or may have had them too",
                )
                => Rule::NONE.sql_fn(tool_call_head_attribution),
            ToolCallsHeadUnavailable = f(
                    ToolCalls,
                    "head_unavailable",
                    Substring,
                    "why it is not known whether a commit appeared while it ran",
                )
                => Rule::NONE.sql_fn(tool_call_head_unavailable),
            ToolCallsFirstSeen = f(
                    ToolCalls,
                    "first_seen",
                    Time,
                    "when Polylogue first had the bytes of the message that made the call",
                )
                => Rule::NONE.sql_fn(message_first_seen),
            ToolCallsSeenBy = sp(
                    ToolCalls,
                    "seen_by",
                    "its call first seen by the time",
                )
                => Rule::NONE.custom(custom::seen_by),
            ToolCallsSince = sp(
                    ToolCalls,
                    "since",
                    "ended at or after the time, or still open",
                )
                => Rule::NONE.custom(custom::since),
            ToolCallsUntil = sp(
                    ToolCalls,
                    "until",
                    "started before the instant or through the logical day",
                )
                => Rule::NONE.custom(custom::until),
            ToolCallsChild = sp(ToolCalls, "child", "for subagent calls: the child session")
                => Rule::NONE.custom(custom::spawned_child),
            ToolCallsNext = sp(ToolCalls, "next", "the session's next tool call")
                => Rule::NONE.custom(custom::adjacent_call),
            ToolCallsPrevious = sp(ToolCalls, "previous", "the session's previous tool call")
                => Rule::NONE.custom(custom::adjacent_call),
            FilesPath = f(Files, "path", Substring, "the file path") => Rule::NONE.sql("{r}.path"),
            FilesReads = f(Files, "reads", Number, "") => Rule::NONE.sql("{r}.reads"),
            FilesWrites = f(Files, "writes", Number, "") => Rule::NONE.sql("{r}.writes"),
            FilesEdits = f(Files, "edits", Number, "") => Rule::NONE.sql("{r}.edits"),
            FilesFirstAt = f(Files, "first_at", Time, "") => Rule::NONE.sql("{r}.first_at"),
            FilesLastAt = f(Files, "last_at", Time, "") => Rule::NONE.sql("{r}.last_at"),
            PastesEvent = f(Pastes, "event", Prefix, "the prompt history event").reference(Events)
                => Rule::NONE.sql("{r}.id"),
            PastesSlot = f(Pastes, "slot", Match, "the source entry key within the event")
                => Rule::NONE.sql("{r}x.key"),
            PastesHash = f(Pastes, "hash", Prefix, "the namespaced digest of the pasted text")
                => Rule::NONE.sql("json_extract({r}x.value,'$.hash')"),
            PastesState = v(Pastes, "state", &["exact", "hash_only"], "whether the history supplied text or only a provider hash")
                => Rule::NONE.sql("json_extract({r}x.value,'$.state')"),
            PastesAt = f(Pastes, "at", Time, "the history event time")
                => Rule::NONE.sql("{r}.at"),
            DriftOrigin = f(Drift, "origin", Match, "the source format")
                => Rule::NONE.sql("json_extract({r}.value,'$.field.format')"),
            DriftParseVersion = f(Drift, "parse_version", Match, "the parser version")
                => Rule::NONE.sql("json_extract({r}.value,'$.field.parse_version')"),
            DriftRecordKind = f(Drift, "record_kind", Match, "the source record kind")
                => Rule::NONE.sql("json_extract({r}.value,'$.field.record_kind')"),
            DriftSourceTable = f(Drift, "source_table", Match, "the source table when known")
                => Rule::NONE.sql("json_extract({r}.value,'$.field.table')"),
            DriftPath = f(Drift, "path", Match, "the field path")
                => Rule::NONE.sql("json_extract({r}.value,'$.field.path')"),
            DriftKind = f(Drift, "kind", Match, "the kind of format change")
                => Rule::NONE.sql("json_extract({r}.value,'$.kind')"),
            DriftReason = f(Drift, "reason", Match, "the evidence for the change")
                => Rule::NONE.sql("json_extract({r}.value,'$.reason')"),
            DriftCoverage = f(Drift, "coverage", Match, "how completely the source was read")
                => Rule::NONE.sql("json_extract({r}.value,'$.coverage')"),
            DriftParses = f(Drift, "parses", Number, "the number of chains holding the field")
                => Rule::NONE.sql("json_extract({r}.value,'$.field.parses')"),
            DriftInput = f(Drift, "input", Match, "last input holding this field")
                => Rule::NONE.sql("json_extract({r}.value,'$.field.last.input')"),
            EventsId = f(Events, "id", Prefix, "the observation ID or its prefix").reference(Events)
                => Rule::NONE.sql("{r}.id"),
            EventsText = sp(
                    Events,
                    "text",
                    "a substring in one textual observation value",
                )
                => Rule::NONE.custom(custom::event_text),
            EventsInput = f(
                    Events,
                    "input",
                    Match,
                    "the input this observation came from",
                )
                => Rule::NONE.sql("{r}i.id"),
            EventsSource = f(Events, "source", Match, "the input's source parser")
                => Rule::NONE.sql("{r}i.origin"),
            EventsOrigin = f(
                    Events,
                    "origin",
                    Match,
                    "conversation origin, or source format when unbound",
                ).origins()
                => Rule::NONE.sql("COALESCE({s}.origin,{r}i.origin)"),
            EventsData = f(Events, "data", Substring, "the observation payload").json()
                => Rule::NONE.sql(EVENT_DATA_SQL),
            EventsSourceChain = f(Events, "source_chain", Number, "the source revision chain")
                => Rule::NONE.sql("{r}p.chain"),
            EventsSourceStart = f(Events, "source_start", Number, "record byte start")
                => Rule::NONE.sql("{r}p.source_start"),
            EventsSourceEnd = f(Events, "source_end", Number, "record byte end")
                => Rule::NONE.sql("({r}p.source_start + {r}p.source_length)"),
            EventsKind = f(
                    Events,
                    "kind",
                    Match,
                    "compaction, model_switch, permission, …",
                )
                => Rule::NONE.sql("{r}.kind"),
            EventsAt = f(Events, "at", Time, "") => Rule::NONE.sql("{r}.at"),
            EventsFirstSeen = f(
                    Events,
                    "first_seen",
                    Time,
                    "when Polylogue first had its bytes",
                )
                => Rule::NONE.sql_fn(event_first_seen),
            EventsSeenBy = sp(Events, "seen_by", "first seen by the time") => Rule::NONE.custom(custom::seen_by),
            EventsSince = sp(Events, "since", "at or after the time") => Rule::NONE.custom(custom::since),
            EventsUntil = sp(
                    Events,
                    "until",
                    "before the instant or through the logical day",
                )
                => Rule::NONE.custom(custom::until),
            SessionLinksKind = v(
                    SessionLinks,
                    "kind",
                    LINK_KIND_NAMES,
                    "the recorded session relationship",
                )
                => Rule::NONE.sql("{r}.kind"),
            SessionLinksReason = v(SessionLinks, "reason", LINK_REASON_NAMES, "why the sessions reference each other")
                => Rule::NONE.sql("{r}.reason"),
            SessionLinksCopiesPrefix = f(SessionLinks, "copies_prefix", Bool, "the child holds a copy of the parent's prefix")
                => Rule::NONE.sql("{r}.copies_prefix"),
            SessionLinksParent = sp(SessionLinks, "parent", "the parent session").reference(Sessions)
                => Rule::NONE.custom(custom::session_id).sql("{r}.parent_id"),
            SessionLinksChild = sp(SessionLinks, "child", "the child session").reference(Sessions)
                => Rule::NONE.custom(custom::session_id).sql("{r}.child_id"),
            SessionLinksPending = f(SessionLinks, "pending", Bool, "the parent is not in the archive")
                => Rule::NONE.sql("(NOT EXISTS (SELECT 1 FROM session lp WHERE lp.id = {r}.parent_id))"),
            SessionLinksEvidence = f(
                    SessionLinks,
                    "evidence",
                    Match,
                    "the input field that established it",
                )
                => Rule::NONE.sql("{r}.evidence"),
            SessionLinksBranchPoint = f(
                    SessionLinks,
                    "branch_point",
                    Prefix,
                    "the message where the child branched off",
                )
                .reference(Messages)
                => Rule::NONE.sql("{r}.branch_point"),
            AnnotationsId = f(
                    Annotations,
                    "id",
                    Prefix,
                    "annotation revision ID or a unique prefix",
                )
                => Rule::NONE.sql("{r}.id"),
            AnnotationsReference = f(
                    Annotations,
                    "reference",
                    Match,
                    "the natural reference",
                )
                .reference(Annotations).reference_argument()
                => Rule::NONE.sql("pl_reference('annotation',{r}.root,{r}.id)"),
            AnnotationsKind = f(
                    Annotations,
                    "kind",
                    Match,
                    "tag, note, title, decision, claim, …",
                )
                => Rule::NONE.sql("{r}.kind"),
            AnnotationsOn = f(Annotations,"on",Match,"dimension of a comparison")
                => Rule::NONE.sql("CASE WHEN {r}.kind='comparison' THEN {r}.key END"),
            AnnotationsKey = f(Annotations, "key", Match, "") => Rule::NONE.sql("{r}.key"),
            AnnotationsValue = f(Annotations, "value", Substring, "").json() => Rule::NONE.sql("{r}.value"),
            AnnotationsAuthor = f(
                    Annotations,
                    "author",
                    Match,
                    "operator, a session ID, agent or script",
                )
                => Rule::NONE.sql("{r}.author"),
            AnnotationsAgent = f(Annotations, "agent", Bool, "an agent wrote it")
                => Rule::NONE.sql("({r}.author = 'agent' OR {r}.author LIKE 'agent:%')"),
            AnnotationsVia = f(Annotations, "via", Match, "the channel it was written through")
                => Rule::NONE.sql("{r}.via"),
            AnnotationsJudged = f(
                    Annotations,
                    "judged",
                    Match,
                    "the operator's judgment of this revision: accepted, rejected, deferred or conflict",
                ).stored_unknown("unknown")
                => Rule::NONE.sql_fn(notes_judged),
            AnnotationsApplies = sp(Annotations,"applies","method conditions hold in here, repo:NAME or cwd:PATH").reference_argument()
                => Rule::NONE.custom(custom::applies),
            AnnotationsAbout = sp(
                    Annotations,
                    "about",
                    "a reference it is about: session:ID, repo:NAME, cwd:PATH, …",
                ).reference_argument()
                => Rule::NONE.custom(custom::annotation_about).sql("(SELECT group_concat(ref, ' ') FROM (SELECT nt.ref FROM authored.annotation_link nt WHERE nt.annotation = {r}.id AND nt.role = 'about' ORDER BY nt.ref))"),
            AnnotationsWriteCounter = f(
                    Annotations,
                    "write_counter",
                    Number,
                    "the archive's write counter when it was written",
                )
                => Rule::NONE.sql("{r}.commit_number"),
            AnnotationsCreatedAt = f(Annotations, "created_at", Time, "") => Rule::NONE.sql("{r}.created_at"),
            AnnotationsRoot = f(
                    Annotations,
                    "root",
                    Prefix,
                    "the first note of its revisions",
                ).reference_argument()
                => Rule::NONE.sql("{r}.root"),
            AnnotationsCurrent = f(
                    Annotations,
                    "current",
                    Bool,
                    "a current head of the revision graph",
                )
                => Rule::NONE.sql_fn(notes_current),
            AnnotationsConflict = f(
                    Annotations,
                    "conflict",
                    Bool,
                    "the family has multiple current heads",
                )
                => Rule::NONE.sql_fn(|a| annotation_sql::in_conflict(&a.row, &annotation_sql::revisions(a.as_of))),
            AnnotationsWithdrawn = f(Annotations, "withdrawn", Bool, "a withdrawal names it")
                => Rule::NONE.sql_fn(notes_withdrawn),
            AnnotationsSince = sp(Annotations, "since", "created at or after the time")
                => Rule::NONE.custom(custom::since),
            AnnotationsSeenBy = sp(
                    Annotations,
                    "seen_by",
                    "the notes stored by the time, each family at its revision then",
                )
                => Rule::NONE.custom(custom::seen_by),
            AnnotationsUntil = sp(
                    Annotations,
                    "until",
                    "created before the instant or through the logical day",
                )
                => Rule::NONE.custom(custom::until),
            DeliveriesId = f(Deliveries, "id", Prefix, "").reference(Deliveries) => Rule::NONE.sql("{r}.id"),
            DeliveriesRecipient = sp(Deliveries, "recipient", "the receiving session").reference(Sessions)
                => Rule::NONE.custom(custom::session_id).sql("{r}.recipient_id"),
            DeliveriesEvent = v(
                    Deliveries,
                    "event",
                    DeliveryEvent::NAMES,
                    "what the delivery answered",
                )
                => Rule::NONE.sql("{r}.event"),
            DeliveriesSender = v(
                    Deliveries,
                    "sender",
                    DeliverySender::NAMES,
                    "what prepared it; signal notices have sender signal",
                )
                => Rule::NONE.sql("{r}.sender"),
            DeliveriesOutcome = v(
                    Deliveries,
                    "outcome",
                    DELIVERY_STATES,
                    "what last happened to it; prepared until a delivery event says more",
                )
                => Rule::NONE.sql_fn(deliveries_outcome),
            DeliveriesDetail = f(
                    Deliveries,
                    "detail",
                    Substring,
                    "the latest event's detail: a failure's reason, or what used it",
                )
                => Rule::NONE.sql_fn(deliveries_detail),
            DeliveriesText = f(Deliveries, "text", Substring, "the delivered text")
                => Rule::NONE.sql("pl_text({r}.body)"),
            DeliveriesRefs = sp(Deliveries, "refs", "a reference the delivery included").reference_argument()
                => Rule::NONE.custom(custom::refs),
            DeliveriesLeftOut = sp(Deliveries, "left_out", "a reference left out for budget").reference_argument()
                => Rule::NONE.custom(custom::left_out),
            DeliveriesAt = f(Deliveries, "at", Time, "") => Rule::NONE.sql("{r}.at"),
            DeliveriesBytes = f(Deliveries, "bytes", Number, "") => Rule::NONE.sql("{r}.bytes"),
            DeliveriesChat = f(Deliveries,"chat",Substring,"a web-chat turn as the browser extension has it: provider, conversation, model, whether to submit it, state, text, files, the last step's detail and who holds it").json()
                => Rule::NONE.sql_clock(super::units::chat_turn),
            DeliveriesChatState = v(Deliveries,"chat_state",ChatStatus::NAMES,"where a web-chat turn stands now; a claim held past its lifetime reads as queued, or outcome_unknown once sending began")
                => Rule::NONE.sql_clock(super::units::chat_turn_state),
            IntervalsSession = sp(Intervals,"session","the session the interval belongs to") => Rule::NONE.custom(custom::session_id).sql("{s}.id"),
            IntervalsMonthDay = f(Intervals,"month_day",Match,MONTH_DAY_HELP) => Rule::NONE.sql("pl_month_day({r}.started_at)"),
            IntervalsOrdinal = f(Intervals,"ordinal",Number,"zero based position in transcript order") => Rule::NONE.sql("{r}.ordinal"),
            IntervalsMessage = f(Intervals,"message",Match,"source message") => Rule::NONE.sql("{r}.message"),
            IntervalsPosition = f(Intervals,"position",Number,"call block position") => Rule::NONE.sql("{r}.position"),
            IntervalsCall = f(Intervals,"call",Match,"provider call ID") => Rule::NONE.sql("{r}.call"),
            IntervalsParty = f(Intervals,"party",Match,"who or what the interval waits on") => Rule::NONE.sql("{r}.party"),
            IntervalsActivity = f(Intervals,"activity",Match,"recorded activity or wait") => Rule::NONE.sql("{r}.activity"),
            IntervalsMode = f(Intervals,"mode",Match,"foreground call, background task or recorded poll") => Rule::NONE.sql("{r}.mode"),
            IntervalsStart = f(Intervals,"start",Time,"lower endpoint") => Rule::NONE.sql("{r}.started_at"),
            IntervalsEnd = f(Intervals,"end",Time,"exclusive upper endpoint") => Rule::NONE.sql("{r}.ended_at"),
            IntervalsDurationMs = f(Intervals,"duration_ms",Number,"elapsed milliseconds of a complete interval") => Rule::NONE.sql("(CASE WHEN {r}.coverage='observed' THEN {r}.ended_at-{r}.started_at END)"),
            IntervalsCoverage = f(Intervals,"coverage",Match,"clock coverage or reason for no duration") => Rule::NONE.sql("{r}.coverage"),
            IntervalsEvidence = f(Intervals,"evidence",Match,"source of the interval clocks") => Rule::NONE.sql("{r}.evidence"),
            IntervalsCause = f(Intervals,"cause",Match,"message that ended the wait") => Rule::NONE.sql("{r}.cause"),
            IntervalsTokens = f(Intervals,"tokens",Number,"recorded response output tokens") => Rule::NONE.sql("{r}.tokens"),
            IntervalsNextCheck = f(Intervals,"next_check",Match,"nearest subsequent check after an edit") => Rule::NONE.sql("{r}.next_check"),
            LiveIntervalsSession = sp(
                    LiveIntervals,
                    "session",
                    "the session the interval belongs to",
                )
                => Rule::NONE.custom(custom::session_id).sql("{s}.id"),
            LiveIntervalsAspect = v(
                    LiveIntervals,
                    "aspect",
                    polylogue_model::live::Aspect::NAMES,
                    "what the interval measures: activity, waiting_on or stall",
                )
                => Rule::NONE.sql("{r}.aspect"),
            LiveIntervalsValue = f(
                    LiveIntervals,
                    "value",
                    Match,
                    "the activity, wait or stall during the interval",
                )
                => Rule::NONE.sql("{r}.value"),
            LiveIntervalsStart = f(LiveIntervals, "start", Time, "when the interval began")
                => Rule::NONE.sql("{r}.started_at"),
            LiveIntervalsEnd = f(LiveIntervals, "end", Time, "when an event closed it")
                => Rule::NONE.sql("{r}.ended_at"),
            LiveIntervalsDurationMs = f(
                    LiveIntervals,
                    "duration_ms",
                    Number,
                    "its length in milliseconds",
                )
                => Rule::NONE.sql("({r}.ended_at - {r}.started_at)"),
            LiveIntervalsClosedBy = f(
                    LiveIntervals,
                    "closed_by",
                    Match,
                    "the kind of event that closed it",
                )
                => Rule::NONE.sql("{r}.closed_by"),
            ProcessesSession = sp(
                    Processes,
                    "session",
                    "the session whose process tree it is in",
                )
                => Rule::NONE.custom(custom::session_id).sql("{s}.id"),
            ProcessesBootId = f(Processes, "boot_id", Match, "the boot it ran in")
                => Rule::NONE.sql("{r}.boot_id"),
            ProcessesPid = f(Processes, "pid", Number, "") => Rule::NONE.sql("{r}.pid"),
            ProcessesStart = f(
                    Processes,
                    "start",
                    Number,
                    "its start time in clock ticks after boot",
                )
                => Rule::NONE.sql("{r}.start"),
            ProcessesParentPid = f(Processes, "parent_pid", Number, "") => Rule::NONE.sql("{r}.parent_pid"),
            ProcessesComm = f(
                    Processes,
                    "comm",
                    Match,
                    "the kernel's name for its command",
                )
                => Rule::NONE.sql("{r}.comm"),
            ProcessesArgv = f(
                    Processes,
                    "argv",
                    Substring,
                    "its arguments, as a JSON array",
                )
                => Rule::NONE.sql("{r}.argv"),
            ProcessesCwd = f(
                    Processes,
                    "cwd",
                    Subtree,
                    "its working directory, and the directories below it",
                )
                => Rule::NONE.sql("{r}.cwd"),
            ProcessesStartedAt = f(
                    Processes,
                    "started_at",
                    Time,
                    "when the watcher first saw it",
                )
                => Rule::NONE.sql("{r}.started_at"),
            ProcessesEndedAt = f(Processes, "ended_at", Time, "when it was seen gone or watched no longer (ended_by)")
                => Rule::NONE.sql("{r}.ended_at"),
            ProcessesRole = v(
                    Processes,
                    "role",
                    &["harness", "child"],
                    "the harness root or one of its descendants",
                )
                => Rule::NONE.sql("{r}.role"),
            ProcessesToolCall = f(
                    Processes,
                    "tool_call",
                    Prefix,
                    "the tool call it started during: between that call's start and its result",
                )
                => Rule::NONE.sql_fn(processes_tool_call),
            ProcessesLogicalReadBytes = f(
                    Processes,
                    "logical_read_bytes",
                    Number,
                    "bytes read calls returned, from the page cache, pipes and terminals as well as storage; includes children it waited for",
                )
                => Rule::NONE.sql_fn(|a| process_used(a, "logical_read_bytes")),
            ProcessesLogicalWriteBytes = f(
                    Processes,
                    "logical_write_bytes",
                    Number,
                    "bytes passed to write calls, whatever they went to; includes children it waited for",
                )
                => Rule::NONE.sql_fn(|a| process_used(a, "logical_write_bytes")),
            ProcessesReadCalls = f(
                    Processes,
                    "read_calls",
                    Number,
                    "read calls made; includes children it waited for",
                )
                => Rule::NONE.sql_fn(|a| process_used(a, "read_calls")),
            ProcessesWriteCalls = f(
                    Processes,
                    "write_calls",
                    Number,
                    "write calls made; includes children it waited for",
                )
                => Rule::NONE.sql_fn(|a| process_used(a, "write_calls")),
            ProcessesStorageReadBytes = f(
                    Processes,
                    "storage_read_bytes",
                    Number,
                    "bytes the kernel fetched from storage; includes children it waited for",
                )
                => Rule::NONE.sql_fn(|a| process_used(a, "storage_read_bytes")),
            ProcessesStorageWriteBytes = f(
                    Processes,
                    "storage_write_bytes",
                    Number,
                    "bytes it caused to be sent to storage; includes children it waited for",
                )
                => Rule::NONE.sql_fn(|a| process_used(a, "storage_write_bytes")),
            ProcessesCancelledWriteBytes = f(
                    Processes,
                    "cancelled_write_bytes",
                    Number,
                    "storage writes counted but dropped before they were written; includes children it waited for",
                )
                => Rule::NONE.sql_fn(|a| process_used(a, "cancelled_write_bytes")),
            ProcessesCpuTime = f(
                    Processes,
                    "cpu_time",
                    Duration,
                    "processor time, user and system; includes children it waited for",
                )
                => Rule::NONE.sql_fn(|a| process_used(a, "cpu_ms")),
            ProcessesResidentBytes = f(
                    Processes,
                    "resident_bytes",
                    Number,
                    "the most memory resident at any reading, not the true peak",
                )
                => Rule::NONE.sql_fn(process_resident_bytes),
            ProcessesCountersAt = f(
                    Processes,
                    "counters_at",
                    Time,
                    "when its counters were last read",
                )
                => Rule::NONE.sql_fn(process_counters_at),
            ProcessesIoAttribution = v(
                    Processes,
                    "io_attribution",
                    &["exclusive", "shared", "unmeasured"],
                    "whether its figures are this session's alone or another session ran in the process as well",
                )
                => Rule::NONE.sql_fn(process_io_attribution),
            ProcessesIoUnavailable = f(
                    Processes,
                    "io_unavailable",
                    Substring,
                    "why it has no I/O figures",
                )
                => Rule::NONE.sql_fn(process_io_unavailable),
            ProcessesEndedBy = v(
                    Processes,
                    "ended_by",
                    &["exit", "harness_exited", "session_ended"],
                    "whether it was seen gone, or only watched no longer because the harness or the session ended",
                )
                => Rule::NONE.sql_fn(|a| a.expand("{r}.ended_by")),
            FeedKind = v(
                    Feed,
                    "kind",
                    &["session", "removed", "annotation", "delivery"],
                    "what changed",
                )
                => Rule::NONE.sql("{r}.kind"),
            FeedRef = f(Feed, "ref", Prefix, "the session, annotation or delivery ID").reference_argument()
                => Rule::NONE.sql("{r}.ref"),
            FeedSeq = f(
                    Feed,
                    "seq",
                    Number,
                    "the write counter of the change: index.db's for sessions, authored.db's for annotations and deliveries",
                )
                => Rule::NONE.sql("{r}.seq"),
            FeedAnnotationKind = f(Feed, "annotation_kind", Match, "an annotation's kind")
                => Rule::NONE.sql("{r}.annotation_kind"),
            FeedSince = sv(Feed, "since", &["seen"], "since:seen shows changes after the caller's marks")
                => Rule::NONE.custom(custom::since),
            FeedAfter = sp(
                    Feed,
                    "after",
                    "changes after a query read_position.cursor or a completed feed position",
                )
                => Rule::NONE.custom(custom::changes_after),
            FeedSessions = sp(
                    Feed,
                    "sessions",
                    "selection array, available as output only",
                )
                .ids()
                .reference(Sessions)
                => Rule::NONE.custom(custom::selection),
            FeedMessages = sp(
                    Feed,
                    "messages",
                    "selection array, available as output only",
                )
                .ids()
                .reference(Messages)
                => Rule::NONE.custom(custom::selection),
            TurnsId = f(Turns, "id", Prefix, "its first prompt's message ID").reference(Messages)
                => Rule::NONE.sql("{r}.id"),
            TurnsThinkingMs = f(Turns,"thinking_ms",Number,"recorded model thinking milliseconds, unknown when absent") => Rule::NONE.sql("{r}.thinking_ms"),
            TurnsChars = f(Turns,"chars",Number,"Unicode scalar count of prompt and model prose") => Rule::NONE.sql("{r}.chars"),
            TurnsStart = f(Turns, "start", Time, "the first message's time") => Rule::NONE.sql("{r}.start"),
            TurnsEnd = f(
                    Turns,
                    "end",
                    Time,
                    "the latest time of any message in the turn",
                )
                => Rule::NONE.sql("{r}.end"),
            TurnsBurst = f(Turns, "burst", Number, "how many prompts it has") => Rule::NONE.sql("{r}.burst"),
            TurnsPrompts = f(
                    Turns,
                    "prompts",
                    Substring,
                    "the human prompt messages of the turn, in order (`prompts:ID` holds that message)",
                )
                => Rule::NONE.sql("{r}.prompts"),
            TurnsSlashCommand = f(Turns, "slash_command", Bool, "starts with a typed command")
                => Rule::NONE.sql("{r}.slash_command"),
            TurnsAnswer = f(
                    Turns,
                    "answer",
                    Prefix,
                    "the model's final message in the turn",
                )
                .reference(Messages)
                => Rule::NONE.sql("{r}.answer"),
            TurnsAttempts = f(
                    Turns,
                    "attempts",
                    Number,
                    "replies under the turn's last prompt, abandoned branches included",
                )
                => Rule::NONE.sql("{r}.attempts"),
            TurnsPath = v(
                    Turns,
                    "path",
                    &["active", "unknown"],
                    "unknown when the session's active path is unknown",
                )
                .stored_unknown("unknown")
                => Rule::NONE.sql("{r}.path"),
            TurnsLatency = f(
                    Turns,
                    "latency",
                    Duration,
                    "from the last prompt to the first model message",
                )
                => Rule::NONE.sql("{r}.latency"),
            TurnsToolCalls = f(Turns, "tool_calls", Number, "") => Rule::NONE.sql("{r}.tool_calls"),
            TurnsSourceErrors = f(Turns, "source_errors", Substring, "recorded error payloads belonging to this turn").json()
                => Rule::NONE.sql_fn(turns_source_errors),
            TurnsErrors = f(Turns, "errors", Number, "tool calls with outcome error")
                => Rule::NONE.sql("{r}.errors"),
            TurnsInputTokens = f(Turns, "input_tokens", Number, "") => Rule::NONE.sql("{r}.input_tokens"),
            TurnsOutputTokens = f(Turns, "output_tokens", Number, "without reasoning_tokens")
                => Rule::NONE.sql("{r}.output_tokens"),
            TurnsReasoningTokens = f(
                    Turns,
                    "reasoning_tokens",
                    Number,
                    "reasoning the source counts apart from output_tokens",
                )
                => Rule::NONE.sql("{r}.reasoning_tokens"),
            TurnsCost = f(Turns, "cost", Money, "") => Rule::NONE.sql("{r}.cost_nusd"),
            TurnsCostComplete = f(Turns, "cost_complete", Bool, "Every own model response in the turn has a known cost")
                => Rule::NONE.sql("{r}.cost_complete"),
            TurnsUnpricedResponses = f(Turns, "unpriced_responses", Number, "Own responses in the turn without a price")
                => Rule::NONE.sql("{r}.unpriced_responses"),
            TurnsAbandoned = f(
                    Turns,
                    "abandoned",
                    Bool,
                    "the turn ended the session with no answer",
                )
                => Rule::NONE.sql("{r}.abandoned"),
            TurnsCorrected = f(
                    Turns,
                    "corrected",
                    Bool,
                    "a current correction note targets the turn's answer",
                )
                => Rule::NONE.sql_fn(turns_corrected),
            OrdersId = f(
                    Orders,
                    "id",
                    Prefix,
                    "the instruction's message ID",
                )
                .reference(Messages)
                => Rule::NONE.sql("{r}.id"),
            OrdersFrom = f(
                    Orders,
                    "from",
                    Prefix,
                    "the session whose agent started this one",
                )
                .reference(Sessions)
                => Rule::NONE.sql_fn(orders::from_session),
            OrdersStart = f(
                    Orders,
                    "start",
                    Time,
                    "when the instruction was given",
                )
                => Rule::NONE.sql("{r}.at"),
            OrdersEnd = f(
                    Orders,
                    "end",
                    Time,
                    "the latest time of any message before the next instruction",
                )
                => Rule::NONE.sql_fn(orders::end),
            OrdersModel = f(
                    Orders,
                    "model",
                    Match,
                    "the model of the order's latest response",
                )
                => Rule::NONE.sql_fn(orders::model),
            OrdersAnswer = f(
                    Orders,
                    "answer",
                    Prefix,
                    "the order's latest response with text",
                )
                .reference(Messages)
                => Rule::NONE.sql_fn(orders::answer),
            OrdersToolCalls = f(
                    Orders,
                    "tool_calls",
                    Number,
                    "",
                )
                => Rule::NONE.sql_fn(orders::tool_calls),
            OrdersErrors = f(
                    Orders,
                    "errors",
                    Number,
                    "tool calls with outcome error",
                )
                => Rule::NONE.sql_fn(orders::errors),
            OrdersInputTokens = f(
                    Orders,
                    "input_tokens",
                    Number,
                    "",
                )
                => Rule::NONE.sql_fn(orders::input_tokens),
            OrdersOutputTokens = f(
                    Orders,
                    "output_tokens",
                    Number,
                    "without reasoning_tokens",
                )
                => Rule::NONE.sql_fn(orders::output_tokens),
            OrdersReasoningTokens = f(
                    Orders,
                    "reasoning_tokens",
                    Number,
                    "reasoning the source counts apart from output_tokens",
                )
                => Rule::NONE.sql_fn(orders::reasoning_tokens),
            OrdersCost = f(
                    Orders,
                    "cost",
                    Money,
                    "the session's cost from this instruction to the next; its orders add up to it",
                )
                => Rule::NONE.sql_fn(orders::cost),
            OrdersCostComplete = f(
                    Orders,
                    "cost_complete",
                    Bool,
                    "Every own model response in the order has a known cost",
                )
                => Rule::NONE.sql_fn(orders::cost_complete),
            OrdersUnpricedResponses = f(
                    Orders,
                    "unpriced_responses",
                    Number,
                    "Own responses in the order without a price",
                )
                => Rule::NONE.sql_fn(orders::unpriced_responses),
        }
    };
}
