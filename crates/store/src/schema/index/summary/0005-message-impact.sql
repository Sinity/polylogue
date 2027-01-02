-- An unfinished row edit from before this step may include unpublished
-- messages even before its current checkpoint. Only publication clears it.
ALTER TABLE summary_pending ADD COLUMN message_from BLOB DEFAULT X'';
UPDATE summary_pending SET message_from=NULL WHERE rows_changed=0;
