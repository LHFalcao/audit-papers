-- SQLite guards for leads: same rules as sql/postgres/008_lead_guards.sql.

-- A suggestion that was made and an answer that was given cannot be edited or removed.
-- Asking again later is a new resolution row.
CREATE TRIGGER lead_no_update BEFORE UPDATE ON lead
BEGIN SELECT RAISE(ABORT, 'lead is append-only'); END;
CREATE TRIGGER lead_no_delete BEFORE DELETE ON lead
BEGIN SELECT RAISE(ABORT, 'lead is append-only'); END;

CREATE TRIGGER lead_resolution_no_update BEFORE UPDATE ON lead_resolution
BEGIN SELECT RAISE(ABORT, 'lead_resolution is append-only'); END;
CREATE TRIGGER lead_resolution_no_delete BEFORE DELETE ON lead_resolution
BEGIN SELECT RAISE(ABORT, 'lead_resolution is append-only'); END;
