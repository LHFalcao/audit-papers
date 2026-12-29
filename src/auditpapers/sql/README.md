# The SQL of the schema

The migration files of the database: `core/` is read by both engines, `sqlite/` and
`postgres/` hold what each engine writes in its own way.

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
