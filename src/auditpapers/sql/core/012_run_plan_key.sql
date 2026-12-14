-- The key of the plan a run answers (ADR-054): the `key` of one planned run of a study
-- protocol, a final run (`run-...`) or a tuning run (`tune-...`), as `study grid` lists
-- them. With it, what a study planned can be set against what the database has.
-- NULL is a run that answers no plan, and every run written before this migration: those
-- are not rewritten. Two runs may carry the same key: a failed run is tried once more.
-- The guard of each dialect keeps the key from changing.
ALTER TABLE run ADD COLUMN plan_key TEXT CHECK (plan_key IS NULL OR length(plan_key) > 0);
