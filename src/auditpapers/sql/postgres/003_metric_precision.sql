-- Existing binary32 values can only be recovered by recomputing saved predictions.
-- Preserve the lineage query while widening its underlying evidence column.
DO $$
DECLARE
    lineage_query text := pg_get_viewdef('v_claim_lineage'::regclass);
    guard_query text := pg_get_triggerdef((SELECT oid FROM pg_trigger
        WHERE tgrelid = 'metric'::regclass AND tgname = 'metric_immutable'));
BEGIN
    DROP TRIGGER metric_immutable ON metric;
    DROP VIEW v_claim_lineage;
    ALTER TABLE metric ALTER COLUMN value TYPE DOUBLE PRECISION;
    EXECUTE guard_query;
    EXECUTE 'CREATE VIEW v_claim_lineage AS ' || lineage_query;
END $$;
