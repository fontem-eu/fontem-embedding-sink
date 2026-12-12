"""EmbeddingSink — projects entity events into search.entity_embeddings.

Not bracketed. Each event either produces exactly one UPSERT into
search.entity_embeddings (for a supported UpsertX event) or is a no-op
(everything else — Relationships, TaxonomyCodes, Filings, Listings,
AssertSameAs, Begin/EndGraphReplace).

Idempotent by construction: the PRIMARY KEY (entity_type, entity_id)
means re-applying the same event overwrites the same row with the
same (or updated) embedding. Consumer offset persistence follows the
normal fontem-events contract (offset row in events.consumer_offsets,
same Postgres txn as the batch work — crash mid-batch = redo, not loss).

The linguistics /embed calls are the single most expensive thing this
sink does — with LaBSE local, ~50ms / call on CPU + network hop, so
~20/s per worker. Batch size defaults to 100 to keep queue draining
smooth without holding a Postgres txn too long.
"""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import httpx
import psycopg
from fontem_event_schemas import EventEnvelope
from fontem_events import EventConsumer

from .embed_text import COMPOSERS, merge_parts, words_only
from .linguistics import LinguisticsClient

logger = logging.getLogger(__name__)

#: Can a row hold no vector? fontem-api's search-migrate hook makes both
#: columns nullable; until it has run, they are NOT NULL.
_VECTORLESS_SQL = (
    "SELECT count(*) = 2 FROM information_schema.columns "
    "WHERE table_schema = 'search' AND table_name = 'entity_embeddings' "
    "AND column_name IN ('embedding', 'encoder_id') AND is_nullable = 'YES'"
)
#: How long a "not yet" answer stands before the store is asked again.
_VECTORLESS_RECHECK_S = 300.0


def _retirements(batch: list[EventEnvelope]) -> dict[str, int]:
    """Contract row id -> seq of the last event in the batch that retires it:
    a TED notice (RetireContractNotice), or a national register's contract
    (RetireRegisterContract: one of DECP's copies of another)."""
    keys = {"RetireContractNotice": "ted_notice_id", "RetireRegisterContract": "contract_key"}
    return {ev.payload[keys[ev.event_type]]: ev.seq for ev in batch if ev.event_type in keys}


#: RetractMintedEntity's IRI segment -> the row's entity_type.
_RETRACTABLE = {"Company": "company", "Person": "person"}
_ROW_OF_UPSERT = {"UpsertCompany": "company", "UpsertPerson": "person"}


def _retractions(batch: list[EventEnvelope]) -> dict[tuple[str, str], int]:
    """(entity_type, entity_id) -> seq of its last RetractMintedEntity in the
    batch: an entity a loader minted and no longer names."""
    out: dict[tuple[str, str], int] = {}
    for ev in batch:
        if ev.event_type != "RetractMintedEntity":
            continue
        iri = (ev.payload or {}).get("entity_iri", "")
        segment, _, gid = iri.rsplit("/id/", 1)[-1].partition("/")
        kind = _RETRACTABLE.get(segment)
        if kind and gid:
            out[(kind, gid)] = ev.seq
    return out


def _retracted_after(ev: EventEnvelope, retracted: dict[tuple[str, str], int]) -> bool:
    """An UpsertCompany/UpsertPerson that a later retraction in the batch undoes."""
    kind = _ROW_OF_UPSERT.get(ev.event_type)
    if kind is None:
        return False
    seq = retracted.get((kind, (ev.payload or {}).get("gmr_id")))
    return seq is not None and ev.seq < seq


def _retired_after(ev: EventEnvelope, retired: dict[str, int]) -> bool:
    """An UpsertContract that a later retirement in the batch undoes."""
    if ev.event_type != "UpsertContract":
        return False
    payload = ev.payload or {}
    seq = retired.get(payload.get("ted_notice_id") or payload.get("contract_key"))
    return seq is not None and ev.seq < seq


class EmbeddingSink(EventConsumer):
    """Event consumer that embeds Upsert* events into search.entity_embeddings."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._search_dsn = os.environ.get("SEARCH_DATABASE_URL") \
            or os.environ["EVENTS_DATABASE_URL"]
        self._linguistics_url = os.environ["LINGUISTICS_URL"]
        # Backend is configurable so we can flip to mistral for a re-embed
        # pass without a redeploy. Default is labse-local (free, multilingual).
        self._backend = os.environ.get("EMBEDDING_BACKEND", "labse-local")
        # Cache the encoder_id across a run so a mid-batch model roll is
        # visible in the logs (a change here means every subsequent row
        # in this run got a different encoder — start a re-embed job).
        self._encoder_id_seen: set[str] = set()
        #: The encoder the last embed in this run used. A row already
        #: carrying it, whose text is unchanged, does not need re-embedding;
        #: a row carrying a different one does (that is a re-embed pass).
        self._encoder_id: "str | None" = None
        #: Whether the store takes a row with no vector (_store_takes_vectorless).
        self._vectorless = False
        self._vectorless_asked_at: "float | None" = None

    def is_retryable(self, exc: Exception) -> bool:
        """Is this a store being unavailable rather than a bad event?

        EventConsumer skips an event that fails max_attempts times in a
        row. Right for bad data, catastrophic for an outage: nothing
        re-emits a skipped event, so the row is simply never indexed
        and search silently misses it forever. virtuoso_sink lost 4,006
        events this way on 2026-09-06.

        This sink depends on two stores that go away independently —
        the linguistics service (httpx) and the search database
        (psycopg) — and linguistics redeploys often enough that
        linguistics.py used to describe losing a whole batch to it as
        routine. Both are retried here.

        A 4xx other than 429, or a psycopg ProgrammingError/DataError,
        is the payload's fault and stays poison.
        """
        if isinstance(exc, (httpx.TransportError, httpx.StreamError)):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            code = exc.response.status_code
            return code == 429 or 500 <= code < 600
        return isinstance(exc, psycopg.OperationalError)

    def _store_takes_vectorless(self) -> bool:
        """Can search.entity_embeddings hold a row with no vector yet?

        Only once fontem-api's search-migrate hook has made embedding and
        encoder_id nullable. Before that a words-only row fails its insert
        with a NotNullViolation -- the payload's fault as far as
        is_retryable can tell, so its events would be skipped for good --
        and every row is embedded as before. A "no" is asked again after
        _VECTORLESS_RECHECK_S; a "yes" stands."""
        if self._vectorless:
            return True
        now = time.monotonic()
        if self._vectorless_asked_at is not None \
                and now - self._vectorless_asked_at < _VECTORLESS_RECHECK_S:
            return False
        self._vectorless_asked_at = now
        with psycopg.connect(self._search_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(_VECTORLESS_SQL)
                self._vectorless = bool(cur.fetchone()[0])
        if not self._vectorless:
            logger.warning("search.entity_embeddings needs a vector on every row: register "
                           "contracts are embedded until the search-migrate hook has run")
        return self._vectorless

    def _apply_name_lex_i18n(self, rows: list[tuple]) -> None:
        """Update the translations-only lexical lane (name_lex_i18n) for
        authorities. Touches nothing else: Upsert* owns name_lex/embed_text/
        vector, so translations written here can't be clobbered by an
        entity re-load. No re-embedding — the vector adds nothing for
        translated names. Only affects rows that already exist (the
        authority must be in the index first)."""
        with psycopg.connect(self._search_dsn) as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    UPDATE search.entity_embeddings
                    SET name_lex_i18n = to_tsvector('simple', %s),
                        updated_at = now()
                    WHERE entity_type = 'authority' AND entity_id = %s
                    """,
                    rows,
                )
        logger.info("i18n: name_lex_i18n updated for %d authorities", len(rows))

    def _delete_contracts(self, entity_ids: list[str]) -> None:
        """Remove these contracts' rows; search.entity_lex follows by trigger."""
        with psycopg.connect(self._search_dsn) as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    "DELETE FROM search.entity_embeddings "
                    "WHERE entity_type = 'contract' AND entity_id = %s",
                    [(entity_id,) for entity_id in entity_ids],
                )
        logger.info("retire: %d contract rows removed", len(entity_ids))

    def _delete_entities(self, keys: list[tuple[str, str]]) -> None:
        """Remove these companies' and persons' rows; search.entity_lex
        follows by trigger."""
        with psycopg.connect(self._search_dsn) as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    "DELETE FROM search.entity_embeddings "
                    "WHERE entity_type = %s AND entity_id = %s",
                    keys,
                )
        logger.info("retract: %d entity rows removed", len(keys))

    def _stored_rows(self, keys: set) -> dict:
        """What the index already holds for these rows: (parts, embed_text,
        encoder_id), keyed by (entity_type, entity_id). Absent rows are
        simply missing from the mapping."""
        if not keys:
            return {}
        types = [k[0] for k in keys]
        ids = [k[1] for k in keys]
        with psycopg.connect(self._search_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT entity_type, entity_id, parts, embed_text, encoder_id
                      FROM search.entity_embeddings
                     WHERE (entity_type, entity_id) IN (
                               SELECT * FROM unnest(%s::text[], %s::text[]))
                    """,
                    (types, ids),
                )
                return {(r[0], r[1]): (r[2] or {}, r[3], r[4])
                        for r in cur.fetchall()}

    def handle(self, batch: list[EventEnvelope]) -> None:
        # One long, linear batch pipeline — kept inline on purpose.
        # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        #
        # i18n lexical lane: TranslateAuthorityName enriches name_lex_i18n
        # (translations only) — a column no Upsert* event ever writes, so
        # translations survive entity re-loads. Handled off the embed path
        # (no linguistics call); everything else flows through compose+embed.
        i18n: list[tuple] = []
        for ev in batch:
            if ev.event_type != "TranslateAuthorityName":
                continue
            aid = ev.payload.get("authority_id")
            translations = ev.payload.get("translations") or {}
            text = " ".join(
                str(v).strip() for v in translations.values() if v and str(v).strip()
            )
            if aid and text:
                i18n.append((text, aid))
        if i18n:
            self._apply_name_lex_i18n(i18n)

        # A retired contract notice leaves the index (RetireContractNotice:
        # a duplicate the July 2026 backfill made under the notice's Official
        # Journal reference). An upsert of it earlier in this batch would only
        # be undone, so it is dropped; one after the retirement still lands.
        retired = _retirements(batch)
        if retired:
            self._delete_contracts(sorted(retired))
            batch = [ev for ev in batch if not _retired_after(ev, retired)]

        # An entity its loader minted and no longer names leaves the index
        # (RetractMintedEntity: AMF's misread holder names). The graph keeps a
        # node that something else still holds; the emitter checks that
        # before it retracts, so the two stay in step.
        retracted = _retractions(batch)
        if retracted:
            self._delete_entities(sorted(retracted))
            batch = [ev for ev in batch if not _retracted_after(ev, retracted)]

        rows: list[tuple] = []
        skipped = 0
        # linguistics /embed_batch does BLAS-parallel model.encode() over
        # up to 256 texts at once, so we send the whole batch as one
        # request instead of N sequential (or parallel) /embed hops.
        # Cap per-request to keep pod memory bounded on large batches.
        batch_size = int(os.environ.get("EMBED_BATCH_SIZE", "128"))

        with LinguisticsClient(self._linguistics_url, backend=self._backend) as ling:
            # Pass 1: shape everything cheaply; keep skipped events out.
            # Composing the raw payload here is what names the row: a
            # disclosure's entity_type comes out of its own payload, so the
            # identity cannot be looked up from the event type alone.
            shaped_work: list[tuple] = []
            for ev in batch:
                composer = COMPOSERS.get(ev.event_type)
                if composer is None:
                    skipped += 1
                    continue
                shaped = composer(ev.payload)
                if shaped is None:
                    skipped += 1
                    continue
                shaped_work.append((ev, composer, shaped))

            # Pass 1b: fold each event into the fields its row is already
            # composed from, then recompose. An Upsert states a slice of the
            # entity -- load_ted_contracts sends a supplier's name and country
            # -- and composing from the slice alone rebuilt the row without
            # the city, aliases and legal form GLEIF had given it: a thinner
            # search text and a thinner vector, on a row nothing repairs until
            # a full record happens to arrive.
            #
            # A row whose merged text is unchanged keeps its vector. Re-embedding
            # identical text costs a linguistics turn per row and changes
            # nothing; the repair backfills re-state whole records, so most of
            # what they touch composes to exactly what is already stored.
            # (ev, entity_type, entity_id, embed_text, country,
            #  event_date, nuts, sector, meta, parts)
            #
            # A words-only row (embed_text.words_only: a register's contract,
            # or a company only the register knows) gets no vector at all;
            # unchanged means the same text and still no encoder. A row that
            # has a vector, or is given one earlier in this batch, keeps it.
            stored = self._stored_rows({(s[2][0], s[2][1]) for s in shaped_work})
            work: list[tuple] = []
            words: list[tuple] = []
            unchanged: list[tuple] = []
            vectored: set[tuple[str, str]] = set()
            for ev, composer, shaped in shaped_work:
                prev = stored.get((shaped[0], shaped[1]))
                parts = merge_parts(ev.event_type, prev[0] if prev else None, ev.payload)
                entity_type, entity_id, embed_text, country, event_date, nuts, sector, meta = (
                    composer(parts) or shaped
                )
                item = (ev, entity_type, entity_id, embed_text, country, event_date,
                        nuts, sector, meta, parts)
                same_text = prev is not None and prev[1] == embed_text
                has_vector = (prev is not None and prev[2] is not None) \
                    or (entity_type, entity_id) in vectored
                if words_only(ev.event_type, parts, ev.producer, has_vector) \
                        and self._store_takes_vectorless():
                    (unchanged if same_text and prev[2] is None else words).append(item)
                elif same_text and prev[2] is not None and prev[2] == self._encoder_id:
                    unchanged.append(item)
                else:
                    work.append(item)
                    vectored.add((entity_type, entity_id))

            # Pass 2: batched embed. Chunks sized by EMBED_BATCH_SIZE and
            # dispatched in parallel through a small ThreadPoolExecutor
            # so a single ling pod's spare cores are actually used.
            # Concurrency defaults to 4: linguistics is BLAS-bound per
            # batch, so a handful of concurrent chunks saturates one pod
            # without over-queuing.
            chunk_workers = int(os.environ.get("EMBED_BATCH_CONCURRENCY", "4"))
            chunks = [work[i:i + batch_size] for i in range(0, len(work), batch_size)]
            embed_results: list[dict] = [None] * len(work)  # type: ignore[list-item]
            first_exc: BaseException | None = None
            failed_chunk_idx: int | None = None
            if chunks:
                with ThreadPoolExecutor(max_workers=chunk_workers) as pool:
                    fut_meta = {
                        pool.submit(ling.embed_batch, [w[3] for w in chunk]): (ci, chunk)
                        for ci, chunk in enumerate(chunks)
                    }
                    for fut in as_completed(fut_meta):
                        ci, chunk = fut_meta[fut]
                        try:
                            part = fut.result()
                        except Exception as exc:  # noqa: BLE001  pylint: disable=broad-exception-caught
                            if first_exc is None:
                                first_exc = exc
                                failed_chunk_idx = ci
                            continue
                        base = ci * batch_size
                        for j, r in enumerate(part):
                            embed_results[base + j] = r
            if first_exc is not None:
                first_ev = chunks[failed_chunk_idx][0][0]
                logger.exception(
                    "linguistics /embed_batch failed near seq=%s (chunk_idx=%d)",
                    first_ev.seq, failed_chunk_idx,
                )
                raise first_exc

            for i, w in enumerate(work):
                (_, entity_type, entity_id, embed_text, country, event_date,
                 nuts, sector, meta, parts) = w
                result = embed_results[i]
                encoder_id = result["encoder_id"]
                if encoder_id not in self._encoder_id_seen:
                    logger.info("using encoder_id=%s", encoder_id)
                    self._encoder_id_seen.add(encoder_id)
                self._encoder_id = encoder_id
                vector_lit = "[" + ",".join(f"{x:.6f}" for x in result["vector"]) + "]"
                # psycopg serialises dicts to jsonb via Json adapter; import lazily to avoid
                # touching psycopg types when meta is None everywhere.
                from psycopg.types.json import Json  # pylint: disable=import-outside-toplevel
                meta_col = Json(meta) if meta is not None else None
                rows.append((
                    entity_type, entity_id, encoder_id, embed_text,
                    vector_lit, embed_text,  # embed_text also seeds name_lex
                    country, event_date,
                    nuts, sector, meta_col, Json(parts),
                    w[0].seq,
                ))

            # Words-only rows: searched by name_lex alone, no vector, no encoder.
            if words:
                from psycopg.types.json import Json  # pylint: disable=import-outside-toplevel
                for (ev, entity_type, entity_id, embed_text, country, event_date,
                     nuts, sector, meta, parts) in words:
                    rows.append((
                        entity_type, entity_id, None, embed_text, None, embed_text,
                        country, event_date, nuts, sector,
                        Json(meta) if meta is not None else None, Json(parts), ev.seq,
                    ))

        # Rows whose text did not move: keep vector, embed_text and name_lex,
        # refresh the fields an event can still change.
        touch: list[dict] = []
        if unchanged:
            from psycopg.types.json import Json  # pylint: disable=import-outside-toplevel
            for (ev, entity_type, entity_id, _text, country, event_date,
                 nuts, sector, meta, parts) in unchanged:
                touch.append({
                    "country": country, "event_date": event_date, "nuts": nuts,
                    "sector": sector, "meta": Json(meta) if meta is not None else None,
                    "parts": Json(parts), "seq": ev.seq,
                    "entity_type": entity_type, "entity_id": entity_id,
                })

        if not rows and not touch:
            if skipped:
                logger.debug("batch of %d events, all skipped (non-embeddable)", skipped)
            return

        # One transaction, one round-trip. copy would be faster but a
        # per-batch UPSERT with executemany is simple and idempotent.
        # tsvector uses `simple` config for now — per-language analyzers
        # come in phase-two once the sink's stable.
        with psycopg.connect(self._search_dsn) as conn:
            with conn.cursor() as cur:
                if rows:
                    cur.executemany(
                        """
                        INSERT INTO search.entity_embeddings
                          (entity_type, entity_id, encoder_id, embed_text,
                           embedding, name_lex, country, event_date,
                           nuts, sector, meta, parts,
                           last_seq)
                        VALUES
                          (%s, %s, %s, %s,
                           %s::vector, to_tsvector('simple', %s), %s, %s,
                           %s, %s, %s, %s,
                           %s)
                        ON CONFLICT (entity_type, entity_id) DO UPDATE SET
                          encoder_id = EXCLUDED.encoder_id,
                          embed_text = EXCLUDED.embed_text,
                          embedding  = EXCLUDED.embedding,
                          name_lex   = EXCLUDED.name_lex,
                          country    = EXCLUDED.country,
                          event_date = EXCLUDED.event_date,
                          nuts       = EXCLUDED.nuts,
                          sector     = EXCLUDED.sector,
                          meta       = EXCLUDED.meta,
                          parts      = EXCLUDED.parts,
                          last_seq   = EXCLUDED.last_seq,
                          updated_at = now()
                        """,
                        rows,
                    )
                if touch:
                    # Only where the event changes something. An UPDATE writes
                    # a new tuple, an entry in every index (the HNSW ones too)
                    # and, by trigger, the entity_lex row, and leaves a dead
                    # tuple for VACUUM. Most events for an indexed entity
                    # (repair backfills, re-stated records) change nothing
                    # here: on fontem-shared they left 1.7M dead rows of 5.2M,
                    # and the vacuum that followed read the search store for
                    # hours and timed out search (2026-12-06). last_seq is
                    # bookkeeping, not a reason to write.
                    cur.executemany(
                        """
                        UPDATE search.entity_embeddings
                           SET country = %(country)s, event_date = %(event_date)s,
                               nuts = %(nuts)s, sector = %(sector)s,
                               meta = %(meta)s::jsonb, parts = %(parts)s::jsonb,
                               last_seq = %(seq)s, updated_at = now()
                         WHERE entity_type = %(entity_type)s
                           AND entity_id = %(entity_id)s
                           AND (country, event_date, nuts, sector, meta, parts)
                               IS DISTINCT FROM
                               (%(country)s::text, %(event_date)s::date, %(nuts)s::text,
                                %(sector)s::text, %(meta)s::jsonb, %(parts)s::jsonb)
                        """,
                        touch,
                    )
        logger.info(
            "batch: %d embedded, %d words only, %d unchanged (vector kept), %d skipped "
            "(last_seq=%s)",
            len(rows) - len(words), len(words), len(touch), skipped, batch[-1].seq,
        )
