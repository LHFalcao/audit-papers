-- ADR-038: a cell writes two claims, and each says what kind it is.
--   reproduction  the published value is reproduced; judged against the tolerance
--   mechanism     the component that names the model explains the result; judged against
--                 the ablation
-- NULL is a claim of another kind, and every claim written before this migration: those
-- carry both statements in one sentence, were approved as they are, and are neither
-- rewritten nor reclassified. The guard of each dialect keeps the kind from changing.
ALTER TABLE claim ADD COLUMN kind TEXT CHECK (kind IS NULL OR kind IN ('reproduction', 'mechanism'));
