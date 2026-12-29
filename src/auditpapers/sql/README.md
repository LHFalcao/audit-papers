# The SQL of the schema

The migration files of the database: `core/` is read by both engines, `sqlite/` and
`postgres/` hold what each engine writes in its own way.

## The order the files are applied in

`Database.migrate` (`db.py`) applies every pending file of `core/` by name, then every pending
file of the engine's folder by name. The number in a name orders the files inside one folder
only: on a new database `core/020` runs before `sqlite/002`.

So one core file meets two orders. On a new database it runs before every guard of the engine;
on a database that already holds earlier migrations it runs after all the guards those applied.
A core file must work in both: it does not rely on a trigger of the engine, and it does not do
what an existing trigger would refuse or lose. Updating rows of a guarded table is refused only
where the guard is already there, and rebuilding a table on SQLite drops its triggers, which the
engine's files, already applied, will not create again. `tests/test_coretests_history.py`
rehearses the second order.

## What the numbers pair

From 005 on, a core file and the engine file of the same number belong together: the core file
creates tables or columns, the engine file guards them (`core/005_literature.sql` and
`005_literature_guards.sql`). A number may exist on one side only: 006 and 009 add a column that
needs no guard, and the three files numbered 014 are guards over tables of earlier migrations.

Below 005 the numbers pair nothing:

- `002_guards.sql` of each engine guards the tables of `core/001_core.sql`.
- `core/003_submission_spec.sql` adds `submission.spec_sha256`; `postgres/003_metric_precision.sql`
  widens `metric.value` (see below). SQLite has no 003.
- `core/004_experiment_lineage.sql` adds `experiment.protocol_signed` and rebuilds the lineage
  view; `004_claim_evidence.sql` of each engine, which has no header, refuses a row of
  `claim_evidence` whose claim, metric or artifact is of another project.

## Which definition is in force

An applied file is never edited: `migrate` keeps the hash of its text and refuses the file if any
of it changed, a comment included. A correction is therefore a new file, and an old file may
show a definition that no longer holds. The rule: of the files that create a name, the last one
applied is in force (search the folder for the name). The cases today:

- `v_claim_lineage` is created in `core/001_core.sql` and rebuilt in
  `core/004_experiment_lineage.sql`. The one in force is that of 004: its `protocol_signed` is
  what the experiment recorded when it ran (the protocol's own flag where nothing was recorded),
  and it has a `WHERE` that keeps only rows of the claim's own project and the predictions file
  of the same run. The comment at the top of 004 speaks of the new column only.
- `binding_names_a_record` is created in `013_manuscript_guards.sql` and replaced in
  `019_review_product_guards.sql`: SQLite drops the trigger and creates it again, PostgreSQL
  keeps the trigger and replaces the function it calls.
- The guards of one table may be spread over two files, and a comment of the first may say less
  than both do together. `002_guards.sql` freezes the identity of a run and says that only
  `status` and `finished_at` move; `014_state_guards.sql` adds that `actor`, `source` and
  `run_ref` are frozen too, that a run which ended keeps how it ended and that no run is
  deleted. The same two files hold the guards of `claim`, `approval` and `lesson`.

## A check on who wrote a row

A check that tells a person from an agent or a tool reads the prefix of `actor`. The checks of
core 001, 005, 007 and 008 do it with `LIKE` (`actor LIKE 'human:%'`), which ignores the case of
ASCII letters on SQLite and does not on PostgreSQL: a prefix in capitals passes or fails such a
check depending on the engine. No code can send one, because `provenance.py` refuses every actor
that is not `human:`, `agent:` or `tool:` in lower case before a row is written; only a raw
connection shows the difference. The files from 013 on compare with
`substr(actor, 1, 6) = 'human:'`, which both engines read alike. Write a new check with `substr`.

## A list of values that may grow

A column that takes one of a few words has that list written in the database. The first
migrations write it as an inline `CHECK` on the column. SQLite cannot drop or change a `CHECK`,
so from core 013 on a list that a later migration may need to extend is held by a trigger or an
index instead, which a migration can drop and create again (the header of
`core/013_manuscript.sql` states it; 016 and 020 follow it). Two later lists are still in a
`CHECK`: `charter.article_type` (core 015, the three tracks of `charter.TRACKS`) and
`response_item.action` (core 018, the four actions of `response.ACTIONS`). Adding a value to
either means rebuilding the table on SQLite and creating its triggers again. A new list that
may grow goes in a trigger.

## A view nothing reads

`v_information` (the end of `core/001_core.sql`) is read by no code and no test. It puts in one
listing the four kinds of information the header of that file names (evidence in `metric` and
`artifact`, interpretation in `claim`, decision in `decision`, lesson in `lesson`), for a person
at a SQL prompt. It does not know the tables added by later migrations.

## postgres/003: the guard goes and comes back

`postgres/003_metric_precision.sql` widens `metric.value` to double precision. PostgreSQL refuses
to change the type of a column that a trigger's `UPDATE OF` list names, so the file reads the
definition of the guard `metric_immutable`, drops it, changes the type and executes the saved
definition again. The view `v_claim_lineage` goes the same way: it is saved from whatever
definition is in force (that of `core/004`, since every core file runs first) and created again.
The file carries no comment of this in place because a changed file is refused on a PostgreSQL
database that already applied it.
