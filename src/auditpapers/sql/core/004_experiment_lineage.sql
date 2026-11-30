-- Preserve what the runner saw. Older experiments retain their recorded protocol state.
ALTER TABLE experiment ADD COLUMN protocol_signed INTEGER CHECK (protocol_signed IN (0,1));
DROP VIEW v_claim_lineage;
CREATE VIEW v_claim_lineage AS
SELECT
  c.id   AS claim_id, c.project_id, c.text AS claim_text, c.assessment AS claim_assessment,
  c.stale AS claim_stale, ce.relation,
  m.id   AS metric_id, m.name AS metric_name, m.value AS metric_value, m.status AS metric_status,
  m.scale AS metric_scale, m.n_obs, m.formula_ref, m.formula_sha256,
  a.id   AS predictions_artifact_id, a.uri AS predictions_uri, a.sha256 AS predictions_sha256,
  a.format AS predictions_format,
  r.id   AS run_id, r.seed, r.config_sha256, r.config_json, r.code_commit,
  r.code_tree_sha256, r.code_dirty, r.executor,
  mo.name AS model_name, mo.role AS model_role,
  d.id   AS dataset_id, d.name AS dataset_name, d.kind AS dataset_kind,
  d.sha256 AS dataset_sha256, d.license AS dataset_license, d.origin AS dataset_origin,
  e.id   AS experiment_id, e.name AS experiment_name,
  p.id   AS protocol_id, p.sha256 AS protocol_sha256, COALESCE(e.protocol_signed, p.signed) AS protocol_signed
FROM claim c
JOIN claim_evidence ce ON ce.claim_id = c.id
JOIN metric m          ON m.id = ce.metric_id
JOIN artifact a        ON a.id = m.predictions_artifact_id
JOIN run r             ON r.id = m.run_id
JOIN model mo          ON mo.id = r.model_id
JOIN dataset d         ON d.id = r.dataset_id
JOIN experiment e      ON e.id = r.experiment_id
JOIN protocol p        ON p.id = e.protocol_id
WHERE ce.project_id = c.project_id AND m.project_id = c.project_id
  AND a.project_id = c.project_id AND a.run_id = r.id AND r.project_id = c.project_id
  AND mo.project_id = c.project_id AND d.project_id = c.project_id
  AND e.project_id = c.project_id AND p.project_id = c.project_id;
