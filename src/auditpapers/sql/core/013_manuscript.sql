-- The manuscript (ADR-060): what the text of an article says, the outline the owner approved
-- for it, the evidence each factual statement is tied to, and the builds made from them.
-- Additive: no existing table, view or row is changed.
--
--   manuscript                one article of a project
--   manuscript_outline        a version of its outline: the sections in order, what each one
--                             is to say, whose it is, and what only the owner can supply
--   manuscript_section        a section, by key, from the first outline that named it; its role
--                             (introduction, methods, results, discussion, other) never changes
--   statement                 one statement of a section, with who wrote it (a person or an agent)
--   binding                   ties a key the statement uses (`\res{<key>}`, a citation key), or a
--                             claim it rests on, to one record
--   manuscript_build          a LaTeX text built from the records, with its hash
--   manuscript_build_binding  the bindings a build was made from, with the value it printed
--
-- A statement's text is never edited: a new wording is a new row that supersedes the old one
-- and takes its place; a withdrawal is a row that supersedes it with the reason. Only `stale`
-- and its reason change, once, from fresh to stale, when a record the statement is bound to is
-- invalidated; a build is stale when a statement it holds is.
--
-- Every rule a later migration may need to change (the kinds of record a binding names, the
-- roles of a section, the place of a statement) is a trigger or an index, not an inline CHECK
-- that SQLite cannot drop.

CREATE TABLE manuscript (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  name        TEXT NOT NULL CHECK (length(trim(name)) > 0),
  actor       TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:' OR substr(actor, 1, 5) = 'tool:'),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  UNIQUE (project_id, id)
);

CREATE UNIQUE INDEX uq_manuscript_name ON manuscript (project_id, name);

CREATE TABLE manuscript_outline (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  manuscript_id TEXT NOT NULL,
  version       INTEGER NOT NULL CHECK (version >= 1),
  body_json     TEXT NOT NULL,
  body_sha256   TEXT NOT NULL CHECK (length(body_sha256) = 64),
  actor         TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:' OR substr(actor, 1, 5) = 'tool:'),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  UNIQUE (project_id, id),
  UNIQUE (project_id, manuscript_id, id),
  FOREIGN KEY (project_id, manuscript_id) REFERENCES manuscript (project_id, id)
);

CREATE UNIQUE INDEX uq_outline_version ON manuscript_outline (manuscript_id, version);

CREATE TABLE manuscript_section (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  manuscript_id TEXT NOT NULL,
  -- The outline that first named the section. Its title and place come from the outline the
  -- owner approved last; its key and its role do not change.
  outline_id    TEXT NOT NULL,
  key           TEXT NOT NULL CHECK (length(key) > 0),
  role          TEXT NOT NULL CHECK (length(role) > 0),
  actor         TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:' OR substr(actor, 1, 5) = 'tool:'),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  UNIQUE (project_id, id),
  UNIQUE (project_id, manuscript_id, id),
  FOREIGN KEY (project_id, manuscript_id, outline_id) REFERENCES manuscript_outline (project_id, manuscript_id, id)
);

CREATE UNIQUE INDEX uq_section_key ON manuscript_section (manuscript_id, key);

CREATE TABLE statement (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  manuscript_id TEXT NOT NULL,
  section_id    TEXT NOT NULL,
  -- The place of the statement in its section. A row that supersedes another keeps its place.
  position      INTEGER NOT NULL CHECK (position >= 1),
  -- The wording; for a withdrawal, the reason the statement was taken out.
  text          TEXT NOT NULL CHECK (length(trim(text)) > 0),
  supersedes_id TEXT UNIQUE,
  withdrawn     INTEGER NOT NULL DEFAULT 0 CHECK (withdrawn IN (0,1)),
  stale         INTEGER NOT NULL DEFAULT 0 CHECK (stale IN (0,1)),
  stale_reason  TEXT,
  -- Who wrote it: a person or an agent (ADR-060). A tool writes no statement.
  actor         TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:' OR substr(actor, 1, 6) = 'agent:'),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  UNIQUE (project_id, id),
  UNIQUE (project_id, manuscript_id, id),
  UNIQUE (section_id, position, id),
  -- The section is a section of this manuscript, in this project.
  FOREIGN KEY (project_id, manuscript_id, section_id)
    REFERENCES manuscript_section (project_id, manuscript_id, id),
  -- A new wording or a withdrawal replaces a statement of the same section, in the same place.
  FOREIGN KEY (section_id, position, supersedes_id) REFERENCES statement (section_id, position, id),
  CHECK (supersedes_id IS NULL OR supersedes_id <> id),
  CHECK (withdrawn = 0 OR supersedes_id IS NOT NULL),
  CHECK ((stale = 0) OR (stale_reason IS NOT NULL AND length(stale_reason) > 0))
);

-- One first wording per place; each wording is replaced at most once (supersedes_id is unique).
CREATE UNIQUE INDEX uq_statement_place ON statement (section_id, position) WHERE supersedes_id IS NULL;
CREATE INDEX ix_statement_manuscript ON statement (manuscript_id, section_id, position);

CREATE TABLE binding (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  manuscript_id TEXT NOT NULL,
  statement_id  TEXT NOT NULL,
  key           TEXT NOT NULL CHECK (length(key) > 0),
  -- The kinds, and what each may name, are listed by the guard of each dialect.
  kind          TEXT NOT NULL CHECK (length(kind) > 0),
  record_id     TEXT NOT NULL CHECK (length(record_id) > 0),
  -- For a test: which of its numbers the result macro prints. Empty for the other kinds.
  field         TEXT,
  -- What a statement is evidence-bound to is established by code or by a person.
  actor         TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:' OR substr(actor, 1, 5) = 'tool:'),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  UNIQUE (project_id, id),
  UNIQUE (project_id, manuscript_id, id),
  FOREIGN KEY (project_id, manuscript_id, statement_id) REFERENCES statement (project_id, manuscript_id, id)
);

-- A statement binds each of its keys once. That a key means the same record in every statement
-- of the manuscript that holds it is checked by code when a statement is recorded, and again by
-- the build.
CREATE UNIQUE INDEX uq_binding_key ON binding (statement_id, key);
CREATE INDEX ix_binding_key ON binding (manuscript_id, key);
CREATE INDEX ix_binding_record ON binding (project_id, kind, record_id);

CREATE TABLE manuscript_build (
  id               TEXT PRIMARY KEY,
  project_id       TEXT NOT NULL REFERENCES project(id),
  manuscript_id    TEXT NOT NULL,
  outline_id       TEXT NOT NULL,
  -- The LaTeX text and the bibliography, as written under the home, and their hashes.
  tex_uri          TEXT NOT NULL CHECK (length(tex_uri) > 0),
  tex_sha256       TEXT NOT NULL CHECK (length(tex_sha256) = 64),
  bib_uri          TEXT NOT NULL CHECK (length(bib_uri) > 0),
  bib_sha256       TEXT NOT NULL CHECK (length(bib_sha256) = 64),
  -- The statements in the order of the text, and who wrote each wording.
  made_from_json   TEXT NOT NULL,
  made_from_sha256 TEXT NOT NULL CHECK (length(made_from_sha256) = 64),
  stale            INTEGER NOT NULL DEFAULT 0 CHECK (stale IN (0,1)),
  stale_reason     TEXT,
  actor            TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:' OR substr(actor, 1, 5) = 'tool:'),
  source           TEXT NOT NULL CHECK (length(source) > 0),
  run_ref          TEXT,
  created_at       TEXT NOT NULL,
  UNIQUE (project_id, id),
  UNIQUE (project_id, manuscript_id, id),
  FOREIGN KEY (project_id, manuscript_id, outline_id) REFERENCES manuscript_outline (project_id, manuscript_id, id),
  CHECK ((stale = 0) OR (stale_reason IS NOT NULL AND length(stale_reason) > 0))
);

CREATE TABLE manuscript_build_binding (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  manuscript_id TEXT NOT NULL,
  build_id      TEXT NOT NULL,
  binding_id    TEXT NOT NULL,
  -- The value the build printed for the key, as it appears in the text; empty for a binding
  -- that prints nothing (a claim a statement rests on, a citation).
  printed       TEXT,
  actor         TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:' OR substr(actor, 1, 5) = 'tool:'),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  UNIQUE (project_id, id),
  FOREIGN KEY (project_id, manuscript_id, build_id) REFERENCES manuscript_build (project_id, manuscript_id, id),
  FOREIGN KEY (project_id, manuscript_id, binding_id) REFERENCES binding (project_id, manuscript_id, id)
);

CREATE UNIQUE INDEX uq_build_binding ON manuscript_build_binding (build_id, binding_id);
