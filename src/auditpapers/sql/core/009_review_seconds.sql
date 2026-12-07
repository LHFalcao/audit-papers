-- How long the owner took over one screening decision, in seconds, when it was timed
-- (`literature next` starts the clock, `literature decide` stops it). NULL for a decision
-- that was not timed and for every proposal of a model. The owner's time is the scarce
-- resource of a review: it is measured per kind of item, like the minutes per gate.
-- The time over a citation judgment is kept in the details of its check.
ALTER TABLE screening_decision ADD COLUMN review_seconds REAL;
