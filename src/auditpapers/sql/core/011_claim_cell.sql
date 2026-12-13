-- The cell of the protocol a claim answers (the `cell_id` of one of its targets), so that
-- the counter-argument review can read the published value and the tolerance of that
-- target. The name of the model does not find it: a model written by an agent is recorded
-- under its own name while the target names the model of the paper.
-- NULL is a claim that answers no cell, and every claim written before this migration:
-- those are not rewritten (ADR-038). The guard of each dialect keeps the cell from changing.
ALTER TABLE claim ADD COLUMN cell_id TEXT CHECK (cell_id IS NULL OR length(cell_id) > 0);
