-- Current manifest for an imported chain whose original header needed
-- normalization. The original, including its selection, stays byte-exact.
ALTER TABLE chain ADD COLUMN bundle_manifest BLOB;
