CREATE TRIGGER claim_evidence_scope BEFORE INSERT ON claim_evidence
WHEN NOT EXISTS (SELECT 1 FROM claim WHERE id = NEW.claim_id AND project_id = NEW.project_id)
    OR (NEW.metric_id IS NOT NULL AND NOT EXISTS
        (SELECT 1 FROM metric WHERE id = NEW.metric_id AND project_id = NEW.project_id))
    OR (NEW.artifact_id IS NOT NULL AND NOT EXISTS
        (SELECT 1 FROM artifact WHERE id = NEW.artifact_id AND project_id = NEW.project_id))
BEGIN SELECT RAISE(ABORT, 'claim and evidence must belong to the same project'); END;
CREATE TRIGGER claim_evidence_immutable BEFORE UPDATE ON claim_evidence
BEGIN SELECT RAISE(ABORT, 'claim evidence is immutable'); END;
CREATE TRIGGER claim_evidence_no_delete BEFORE DELETE ON claim_evidence
BEGIN SELECT RAISE(ABORT, 'claim evidence is immutable'); END;
