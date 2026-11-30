-- A legacy intent may adopt its existing remote job, but cannot safely be resent.
ALTER TABLE submission ADD COLUMN spec_sha256 TEXT;
