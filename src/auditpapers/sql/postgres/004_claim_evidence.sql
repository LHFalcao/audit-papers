CREATE FUNCTION ap_claim_evidence_scope() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM claim WHERE id = NEW.claim_id AND project_id = NEW.project_id)
    OR (NEW.metric_id IS NOT NULL AND NOT EXISTS
        (SELECT 1 FROM metric WHERE id = NEW.metric_id AND project_id = NEW.project_id))
    OR (NEW.artifact_id IS NOT NULL AND NOT EXISTS
        (SELECT 1 FROM artifact WHERE id = NEW.artifact_id AND project_id = NEW.project_id)) THEN
        RAISE EXCEPTION 'claim and evidence must belong to the same project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER claim_evidence_scope BEFORE INSERT ON claim_evidence
    FOR EACH ROW EXECUTE FUNCTION ap_claim_evidence_scope();
CREATE TRIGGER claim_evidence_immutable BEFORE UPDATE OR DELETE ON claim_evidence
    FOR EACH ROW EXECUTE FUNCTION ap_forbid('claim evidence is immutable');
