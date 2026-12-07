-- Leads: what a discovery channel suggested, before anyone knows whether it exists.
-- Additive: no existing table, view or row is changed.
--
--   lead             a channel said "there is a paper": an identifier, a link or a title
--   lead_resolution  what the issuer of the identifier answered when code asked
--
-- A channel is anything that suggests a paper: the owner, a professor's list, the references
-- of another paper, an AI search assistant, a model's own memory. None of them is trusted.
-- A lead becomes a paper only through a resolution, and a resolution is written by a tool
-- that asked a registry, or by a human. What a model remembers can be a lead; it can never
-- be a paper.

CREATE TABLE lead (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  channel     TEXT NOT NULL CHECK (length(channel) > 0),
  tool        TEXT,
  prompt      TEXT,
  kind        TEXT NOT NULL CHECK (kind IN ('doi','arxiv','url','title')),
  given       TEXT NOT NULL CHECK (length(given) > 0),
  identifier  TEXT NOT NULL CHECK (length(identifier) > 0),
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  UNIQUE (project_id, id),
  -- The same suggestion from the same channel is one lead, however often it is repeated.
  UNIQUE (project_id, channel, kind, identifier),
  -- The owner's channel is the owner's: nothing else may speak in it.
  CHECK (channel <> 'owner' OR actor LIKE 'human:%')
);

CREATE TABLE lead_resolution (
  id              TEXT PRIMARY KEY,
  project_id      TEXT NOT NULL REFERENCES project(id),
  lead_id         TEXT NOT NULL,
  outcome         TEXT NOT NULL CHECK (outcome IN ('resolved','unresolved')),
  paper_id        TEXT,
  -- 1 when this resolution created the paper, 0 when the paper was already known.
  is_new          INTEGER CHECK (is_new IN (0,1)),
  resolver        TEXT,
  reason          TEXT,
  response_sha256 TEXT,
  response_uri    TEXT,
  actor           TEXT NOT NULL CHECK (length(actor) > 0),
  source          TEXT NOT NULL CHECK (length(source) > 0),
  run_ref         TEXT,
  created_at      TEXT NOT NULL,
  FOREIGN KEY (project_id, lead_id) REFERENCES lead (project_id, id),
  FOREIGN KEY (project_id, paper_id) REFERENCES paper (project_id, id),
  CHECK ((outcome = 'resolved' AND paper_id IS NOT NULL AND is_new IS NOT NULL AND resolver IS NOT NULL)
      OR (outcome = 'unresolved' AND paper_id IS NULL AND is_new IS NULL
          AND reason IS NOT NULL AND length(reason) > 0)),
  -- Whether a suggestion is a real paper is established by asking, never by a model.
  CHECK (actor NOT LIKE 'agent:%')
);

CREATE INDEX ix_lead_resolution_lead ON lead_resolution (lead_id);
