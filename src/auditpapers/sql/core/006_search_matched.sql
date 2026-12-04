-- How many works the registry said match the query, next to how many were retrieved (n_hits).
-- A search that retrieved fewer than it matched was cut by the protocol limit or by paging,
-- and the report has to say so. Older rows keep NULL: the number was not recorded.
ALTER TABLE search_run ADD COLUMN n_matched INTEGER;
