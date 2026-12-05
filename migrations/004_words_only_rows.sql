-- Rows searched by their words alone: a national register's contracts
-- (Portugal's BASE) and the companies only it knows, by the owner's
-- decisions of 2026-12-05. Each vector is an insert into the HNSW indexes
-- over every row -- ~1,500 pages read, 1.4-2.6 s a row on the search
-- database's memory -- and the register holds ~2.5M contracts and
-- hundreds of thousands of suppliers no other source names. Such a row
-- has no embedding and no encoder_id:
-- the vector branch filters on the query's encoder, so it never sees
-- them, and HNSW indexes no NULL. name_lex finds them as before.
--
-- Applied in every environment by fontem-api's search-migrate PreSync
-- hook (deployment/templates/search-migrate-job.yaml), the same as 002 and
-- 003; here for a database built from these files. Dropping NOT NULL
-- reads no rows and is a no-op once done.
SET lock_timeout = '30s';
ALTER TABLE search.entity_embeddings ALTER COLUMN embedding DROP NOT NULL;
ALTER TABLE search.entity_embeddings ALTER COLUMN encoder_id DROP NOT NULL;
