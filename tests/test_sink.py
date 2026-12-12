"""Batch-flow tests for EmbeddingSink.handle with a fake linguistics
client and a fake DB — no network, no Postgres."""
from __future__ import annotations

import logging

import pytest
from fontem_event_schemas import EventEnvelope
from fontem_events.consumer import ConsumerConfig

import embedding_sink.sink as sink_mod
from embedding_sink.sink import EmbeddingSink

ENCODER = "minilm@1.0.0-test"


class FakeLinguistics:
    """Stands in for LinguisticsClient; records embed_batch calls."""

    instances: list["FakeLinguistics"] = []

    def __init__(self, base_url, backend="minilm-local", **_kw):
        self.base_url = base_url
        self.backend = backend
        self.batch_calls: list[list[str]] = []
        FakeLinguistics.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def embed_batch(self, texts):
        """Return one deterministic 2-d vector per text."""
        self.batch_calls.append(list(texts))
        return [
            {"vector": [0.1, 0.2], "dim": 2, "encoder_id": ENCODER, "cached": False}
            for _ in texts
        ]


class FakeCursor:
    """Records executemany(sql, rows) into the shared store, and answers the
    sink's "what does the index already hold" SELECT from `stored_rows`."""

    #: (entity_type, entity_id) -> (parts, embed_text, encoder_id). Set by a
    #: test; empty means every row in the batch is new to the index.
    stored_rows: dict = {}
    selects: list = []
    #: The answer to the sink's "does the store take vectorless rows" check.
    vectorless: bool = True

    def __init__(self, store):
        self._store = store
        self._rows: list = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def executemany(self, sql, rows):
        """Capture the statement and its rows."""
        self._store.append((sql, list(rows)))

    def execute(self, sql, params=None):
        """Answer the stored-rows lookup. Kept out of the write store so a
        test still reads writes by position."""
        FakeCursor.selects.append((sql, params))
        if "information_schema" in sql:
            self._rows = [(FakeCursor.vectorless,)]
            return
        types, ids = params if params else ([], [])
        self._rows = [(t, i, *FakeCursor.stored_rows[(t, i)])
                      for t, i in zip(types, ids)
                      if (t, i) in FakeCursor.stored_rows]

    def fetchall(self):
        """Rows for the last execute()."""
        return self._rows

    def fetchone(self):
        """The first row of the last execute()."""
        return self._rows[0] if self._rows else None


class FakeConn:
    """Context-manager stand-in for psycopg.connect(...)."""

    def __init__(self, store):
        self._store = store

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def cursor(self):
        """Return a recording cursor."""
        return FakeCursor(self._store)


def _envelope(event_type: str, payload: dict, seq: int,
              producer: str = "test") -> EventEnvelope:
    return EventEnvelope(
        event_type=event_type,
        iri=f"iri:{seq}",
        domain="test",
        op="upsert",
        payload=payload,
        producer=producer,
        seq=seq,
    )


@pytest.fixture(name="sink")
def _sink(monkeypatch):
    """EmbeddingSink wired to FakeLinguistics + a recording fake DB.

    Yields (sink, db_store) where db_store collects executemany calls.
    """
    monkeypatch.setenv("EVENTS_DATABASE_URL", "postgresql://fake/fake")
    monkeypatch.setenv("LINGUISTICS_URL", "http://ling.test")
    monkeypatch.setenv("EMBEDDING_BACKEND", "minilm-local")
    monkeypatch.delenv("SEARCH_DATABASE_URL", raising=False)
    monkeypatch.delenv("EMBED_BATCH_SIZE", raising=False)

    FakeLinguistics.instances = []
    FakeCursor.stored_rows = {}
    FakeCursor.selects = []
    FakeCursor.vectorless = True
    monkeypatch.setattr(sink_mod, "LinguisticsClient", FakeLinguistics)

    store: list = []
    monkeypatch.setattr(
        sink_mod.psycopg, "connect", lambda _dsn: FakeConn(store),
    )

    instance = EmbeddingSink(
        ConsumerConfig(name="embedding_sink", dsn="postgresql://fake/fake"),
    )
    return instance, store


def _batch() -> list[EventEnvelope]:
    return [
        _envelope("UpsertCompany",
                  {"gmr_id": "c-1", "name": "Siemens AG", "country": "DE"}, 10),
        _envelope("UpsertContract",
                  {"ted_notice_id": "n-1", "title": "Road works",
                   "country": "PT", "publication_date": "2026-05-01"}, 11),
        # No composer for relationships — must be skipped.
        _envelope("UpsertRelationship", {"from": "a", "to": "b"}, 12),
        # Composer present but empty name — must be skipped.
        _envelope("UpsertCompany", {"gmr_id": "c-2", "name": ""}, 13),
    ]


def test_translation_event_writes_name_lex_i18n_only(sink):
    """A TranslateAuthorityName event updates ONLY the name_lex_i18n lane
    (translations), off the embed path — no linguistics call, no
    embed_text/vector/name_lex write. Durable against entity re-loads."""
    instance, store = sink
    batch = [
        _envelope("UpsertAuthority",
                  {"authority_id": "a-1", "name": "Urząd Miasta",
                   "country": "PL", "nuts": "PL91"}, 20),
        _envelope("TranslateAuthorityName",
                  {"authority_id": "a-1", "name": "Urząd Miasta",
                   "source_lang": "pl",
                   "translations": {"de": "Stadtamt", "en": "City Office"}}, 21),
    ]
    instance.handle(batch)

    # Two executemany calls: the i18n UPDATE (pre-pass) + the authority's
    # full upsert. Neither the translation event embeds.
    i18n = [(sql, rows) for sql, rows in store if "name_lex_i18n" in sql]
    assert len(i18n) == 1, "translation must write name_lex_i18n exactly once"
    sql, rows = i18n[0]
    assert "UPDATE search.entity_embeddings" in sql
    # SET only name_lex_i18n (+ updated_at) — nothing else touched
    set_clause = sql.split("SET", 1)[1].split("WHERE", 1)[0]
    for col in ("embed_text", "embedding", "name_lex ", "country", "nuts", "sector", "meta"):
        assert col not in set_clause, f"i18n update must not touch {col}"
    # params are (translations_text, authority_id)
    text, aid = rows[0]
    assert aid == "a-1"
    assert "Stadtamt" in text and "City Office" in text
    # linguistics embed_batch was called only for the 1 authority (not the translation)
    assert len(FakeLinguistics.instances[-1].batch_calls) == 1
    assert sum(len(c) for c in FakeLinguistics.instances[-1].batch_calls) == 1


def test_handle_writes_rows_with_encoder_id_and_counts_skips(sink, caplog):
    """2 embeddable + 2 skipped events → 2 rows, both stamped with the
    encoder_id the linguistics backend returned."""
    instance, store = sink
    with caplog.at_level(logging.INFO, logger="embedding_sink.sink"):
        instance.handle(_batch())

    assert len(store) == 1
    sql, rows = store[0]
    assert "search.entity_embeddings" in sql
    assert len(rows) == 2

    by_id = {(r[0], r[1]): r for r in rows}
    assert set(by_id) == {("company", "c-1"), ("contract", "n-1")}
    for row in rows:
        assert row[2] == ENCODER                      # encoder_id column
        assert row[4] == "[0.100000,0.200000]"        # vector literal
    assert by_id[("contract", "n-1")][7] == "2026-05-01"  # event_date
    # cols [8..11] = nuts, sector, meta, parts; last_seq last
    assert by_id[("company", "c-1")][12] == 10

    # Skips are counted and logged.
    assert "2 embedded" in caplog.text and "2 skipped" in caplog.text


def test_handle_upserts_on_pk_for_replay_idempotency(sink):
    """Replaying the same batch issues the same PK-upsert — the
    ON CONFLICT (entity_type, entity_id) clause makes redo safe."""
    instance, store = sink
    instance.handle(_batch())
    instance.handle(_batch())

    assert len(store) == 2
    for sql, _rows in store:
        assert "ON CONFLICT (entity_type, entity_id) DO UPDATE" in sql
    # Identical rows both times → replay converges to the same state.
    # parts rides as a psycopg Json wrapper, which compares by identity.
    def _plain(rows):
        return [tuple(c.obj if hasattr(c, "obj") else c for c in r) for r in rows]
    assert _plain(store[0][1]) == _plain(store[1][1])


def test_handle_all_skipped_batch_never_touches_db(sink):
    """A batch with no embeddable events must not open a DB txn."""
    instance, store = sink
    instance.handle([
        _envelope("UpsertRelationship", {"from": "a", "to": "b"}, 20),
        _envelope("UpsertTaxonomyCode", {"code": "45.2"}, 21),
    ])
    assert store == []
    assert FakeLinguistics.instances[-1].batch_calls == []


def test_handle_chunks_by_embed_batch_size(sink, monkeypatch):
    """EMBED_BATCH_SIZE caps texts per /embed_batch call."""
    instance, store = sink
    monkeypatch.setenv("EMBED_BATCH_SIZE", "1")
    batch = [
        _envelope("UpsertCompany", {"gmr_id": f"c-{i}", "name": f"Co {i}"}, 30 + i)
        for i in range(3)
    ]
    instance.handle(batch)
    ling = FakeLinguistics.instances[-1]
    assert [len(c) for c in ling.batch_calls] == [1, 1, 1]
    assert len(store[0][1]) == 3


def test_a_partial_event_keeps_the_context_the_row_already_had(sink):
    """The bug this column exists for. load_ted_contracts states a
    supplier's name and country as one notice spells them; composing the
    row from that slice alone dropped the city, aliases and legal form
    GLEIF had given it, and the vector with them."""
    instance, store = sink
    FakeCursor.stored_rows[("company", "c-9")] = (
        {"gmr_id": "c-9", "name": "Siemens AG", "aliases": ["Siemens"],
         "city": "Munchen", "country": "DEU", "legal_form": "AG", "lei": "L1"},
        "Siemens AG — Siemens — Munchen — DEU — AG", ENCODER,
    )
    instance.handle([_envelope(
        "UpsertCompany",
        {"gmr_id": "c-9", "name": "SIEMENS AKTIENGESELLSCHAFT", "country": "DEU"},
        40)])

    _sql, rows = store[0]
    text = rows[0][3]
    assert "SIEMENS AKTIENGESELLSCHAFT" in text, "a stated value must win"
    for kept in ("Munchen", "AG", "Siemens"):
        assert kept in text, f"{kept} was dropped by a partial event"
    parts = rows[0][11].obj
    assert parts["name"] == "SIEMENS AKTIENGESELLSCHAFT"
    assert parts["city"] == "Munchen" and parts["lei"] == "L1"


def test_a_null_in_the_event_does_not_erase_a_stored_field(sink):
    """Absent and null are both "not stated" — the rule the Neo4j sink
    applies when it builds a node's SET map."""
    instance, store = sink
    FakeCursor.stored_rows[("company", "c-7")] = (
        {"gmr_id": "c-7", "name": "Acme SA", "city": "Lisboa", "country": "PRT"},
        "Acme SA — Lisboa — PRT", ENCODER,
    )
    instance.handle([_envelope(
        "UpsertCompany",
        {"gmr_id": "c-7", "name": "Acme SA", "city": None, "country": "PRT"}, 41)])
    assert store[0][1][0][11].obj["city"] == "Lisboa"


def test_an_unchanged_row_keeps_its_vector(sink):
    """Re-stating a record composes the text the row already has. Embedding
    it again costs a linguistics turn per row and changes nothing — and the
    repair backfills re-state whole records by the million."""
    instance, store = sink
    payload = {"gmr_id": "c-8", "name": "Acme SA", "country": "FRA"}
    instance.handle([_envelope("UpsertCompany", payload, 42)])  # learns the encoder
    text = store[0][1][0][3]

    FakeCursor.stored_rows[("company", "c-8")] = (dict(payload), text, ENCODER)
    store.clear()
    instance.handle([_envelope("UpsertCompany", payload, 43)])

    assert FakeLinguistics.instances[-1].batch_calls == [], "must not re-embed"
    assert len(store) == 1
    sql, rows = store[0]
    assert sql.strip().startswith("UPDATE")
    set_clause = sql.split("SET", 1)[1].split("WHERE", 1)[0]
    for untouched in ("embedding", "embed_text", "name_lex"):
        assert untouched not in set_clause, \
            f"an unchanged row must not rewrite {untouched}"
    assert rows[0]["seq"] == 43                   # last_seq advances with a change
    assert (rows[0]["entity_type"], rows[0]["entity_id"]) == ("company", "c-8")
    where = sql.split("WHERE", 1)[1]
    assert "IS DISTINCT FROM" in where, "an event that changes nothing must not write"


def test_a_different_encoder_re_embeds_even_unchanged_text(sink):
    """A re-embed pass (EMBEDDING_BACKEND flipped) must not be skipped by
    the unchanged check: same text, different model, new vector."""
    instance, store = sink
    payload = {"gmr_id": "c-6", "name": "Acme SA", "country": "FRA"}
    instance.handle([_envelope("UpsertCompany", payload, 44)])
    text = store[0][1][0][3]
    FakeCursor.stored_rows[("company", "c-6")] = (dict(payload), text, "labse@old")
    store.clear()
    instance.handle([_envelope("UpsertCompany", payload, 45)])
    assert FakeLinguistics.instances[-1].batch_calls == [[text]]
    assert "INSERT INTO search.entity_embeddings" in store[0][0]


def _retire(nid: str, seq: int) -> EventEnvelope:
    return _envelope("RetireContractNotice",
                     {"ted_notice_id": nid, "superseded_by": "484950-2019",
                      "reason": "ojs_reference_twin"}, seq)


def test_a_retired_contract_leaves_the_index(sink):
    """RetireContractNotice deletes the contract's row (the lexical table
    follows by trigger), with no linguistics call."""
    instance, store = sink
    instance.handle([_retire("2019/S 200-484950", 30)])
    deletes = [(sql, rows) for sql, rows in store if sql.startswith("DELETE")]
    assert deletes == [(
        "DELETE FROM search.entity_embeddings "
        "WHERE entity_type = 'contract' AND entity_id = %s",
        [("2019/S 200-484950",)],
    )]
    assert all(not ling.batch_calls for ling in FakeLinguistics.instances)


def test_a_registers_merged_copy_leaves_the_index(sink):
    """RetireRegisterContract (a DECP copy tied to another contract) deletes
    the copy's row and drops its earlier upsert; what stays lands."""
    instance, store = sink
    kept, copy = ({"contract_key": f"decp-fr:{k}", "source": "decp-fr", "source_id": k,
                   "title": "Réfection de la chaussée", "country": "FRA"} for k in "ab")
    instance.handle([
        _envelope("UpsertContract", kept, 50), _envelope("UpsertContract", copy, 51),
        _envelope("RetireRegisterContract",
                  {"contract_key": "decp-fr:b", "source": "decp-fr",
                   "superseded_by": "decp-fr:a", "reason": "merged_copy"}, 52)])
    assert [rows for sql, rows in store if sql.startswith("DELETE")] == [[("decp-fr:b",)]]
    upserts = [rows for sql, rows in store if "INSERT INTO search.entity_embeddings" in sql]
    assert [r[1] for rows in upserts for r in rows] == ["decp-fr:a"]
    assert all(not ling.batch_calls for ling in FakeLinguistics.instances)


def test_an_upsert_before_its_retirement_is_not_embedded(sink):
    """Within a batch, an upsert the retirement undoes is dropped; the
    other rows of the batch land as before."""
    instance, store = sink
    instance.handle([
        _envelope("UpsertContract",
                  {"ted_notice_id": "2019/S 200-484950", "title": "Contrat-cadre",
                   "country": "FR"}, 40),
        _envelope("UpsertContract",
                  {"ted_notice_id": "484950-2019", "title": "Contrat-cadre",
                   "country": "FR"}, 41),
        _retire("2019/S 200-484950", 42),
    ])
    upserts = [rows for sql, rows in store if "INSERT INTO search.entity_embeddings" in sql]
    assert [r[1] for r in upserts[0]] == ["484950-2019"]
    assert any(sql.startswith("DELETE") for sql, _ in store)


def test_an_upsert_after_its_retirement_still_lands(sink):
    """A contract re-upserted after it was retired is indexed again."""
    instance, store = sink
    instance.handle([
        _retire("2019/S 200-484950", 50),
        _envelope("UpsertContract",
                  {"ted_notice_id": "2019/S 200-484950", "title": "Contrat-cadre",
                   "country": "FR"}, 51),
    ])
    upserts = [rows for sql, rows in store if "INSERT INTO search.entity_embeddings" in sql]
    assert [r[1] for r in upserts[0]] == ["2019/S 200-484950"]


_BASE = {"contract_key": "base-pt:11486932", "source": "base-pt",
         "title": "Construção de Pavilhão", "country": "PRT",
         "publication_date": "2025-06-09", "title_lang": "pt", "value_eur": 73000.0}


def test_a_register_contract_is_searched_by_its_words_alone(sink):
    """No vector: the linguistics service is not asked, and the row carries
    neither embedding nor encoder -- the vector branch, which filters on
    the query's encoder, never sees it. Its words still feed name_lex."""
    instance, store = sink
    instance.handle([_envelope("UpsertContract", _BASE, 50),
                     _envelope("UpsertContract", {"ted_notice_id": "n-9", "title": "Road works",
                                                  "country": "PRT"}, 51)])
    assert FakeLinguistics.instances[-1].batch_calls == [["Road works — PRT"]]
    rows = {r[1]: r for r in store[0][1]}
    base = rows["base-pt:11486932"]
    assert (base[2], base[4]) == (None, None)
    assert base[3] == base[5] == "Construção de Pavilhão — PRT"
    assert rows["n-9"][2] == ENCODER and rows["n-9"][4] is not None


def test_an_unchanged_register_contract_is_only_touched(sink):
    """Same text, still no encoder: the metadata is refreshed, nothing else."""
    instance, store = sink
    text = "Construção de Pavilhão — PRT"
    FakeCursor.stored_rows[("contract", "base-pt:11486932")] = (dict(_BASE), text, None)
    instance.handle([_envelope("UpsertContract", _BASE, 52)])
    assert FakeLinguistics.instances[-1].batch_calls == []
    assert store[0][0].strip().startswith("UPDATE")


def test_a_register_contract_embedded_before_drops_its_vector(sink):
    """The rows indexed before words-only (about 700 on shared) are
    rewritten without a vector on their next event."""
    instance, store = sink
    text = "Construção de Pavilhão — PRT"
    FakeCursor.stored_rows[("contract", "base-pt:11486932")] = (dict(_BASE), text, ENCODER)
    instance.handle([_envelope("UpsertContract", _BASE, 53)])
    assert FakeLinguistics.instances[-1].batch_calls == []
    sql, rows = store[0]
    assert "INSERT INTO search.entity_embeddings" in sql
    assert (rows[0][2], rows[0][4]) == (None, None)


def test_until_the_store_takes_a_row_without_a_vector_it_gets_one(sink):
    """Before the search-migrate hook has run, a NULL vector would fail the
    insert and its events would be skipped for good: embed instead, and ask
    the store again only after a while."""
    instance, store = sink
    FakeCursor.vectorless = False
    instance.handle([_envelope("UpsertContract", _BASE, 54)])
    instance.handle([_envelope("UpsertContract", {**_BASE, "title": "Outra obra"}, 55)])
    assert FakeLinguistics.instances[-1].batch_calls == [["Outra obra — PRT"]]
    assert FakeLinguistics.instances[0].batch_calls == [["Construção de Pavilhão — PRT"]]
    assert store[0][1][0][2] == ENCODER
    asked = [q for q, _ in FakeCursor.selects if "information_schema" in q]
    assert len(asked) == 1


_SUPPLIER = {"gmr_id": "pt-1", "name": "Infância 0-9 - Consultoria e Inovação, Lda",
             "country": "PRT", "vat": "PT517870002"}


def test_a_company_only_the_register_knows_gets_no_vector(sink):
    """A Portuguese supplier no other source names: words only."""
    instance, store = sink
    instance.handle([_envelope("UpsertCompany", _SUPPLIER, 60, producer="load_base_pt")])
    assert FakeLinguistics.instances[-1].batch_calls == []
    row = store[0][1][0]
    assert (row[1], row[2], row[4]) == ("pt-1", None, None)


def test_another_source_gives_a_register_company_its_vector(sink):
    """GLEIF or TED naming the company: the rest of the corpus knows it, so
    it is searched by meaning as well."""
    instance, store = sink
    text = "Infância 0-9 - Consultoria e Inovação, Lda — PRT"
    FakeCursor.stored_rows[("company", "pt-1")] = (dict(_SUPPLIER), text, None)
    instance.handle([_envelope("UpsertCompany", _SUPPLIER, 61, producer="load_ted_contracts")])
    assert len(FakeLinguistics.instances[-1].batch_calls) == 1
    assert store[0][1][0][2] == ENCODER


def test_a_company_with_a_vector_keeps_it_when_the_register_restates_it(sink):
    """Changed text from the register re-embeds; it never drops a vector."""
    instance, store = sink
    FakeCursor.stored_rows[("company", "pt-1")] = (
        {**_SUPPLIER, "name": "Infancia 0-9 Lda"}, "Infancia 0-9 Lda — PRT", ENCODER)
    instance.handle([_envelope("UpsertCompany", _SUPPLIER, 62, producer="load_base_pt")])
    assert len(FakeLinguistics.instances[-1].batch_calls) == 1
    assert store[0][1][0][2] == ENCODER


def test_a_vector_given_earlier_in_the_batch_is_kept(sink):
    """TED names a new company, then the register restates it, in one batch:
    the row the batch ends with still has its vector."""
    instance, store = sink
    instance.handle([
        _envelope("UpsertCompany", _SUPPLIER, 63, producer="load_ted_contracts"),
        _envelope("UpsertCompany", {**_SUPPLIER, "name": "Infância 0-9, Lda"}, 64,
                  producer="load_base_pt"),
    ])
    rows = store[0][1]
    assert [r[2] for r in rows] == [ENCODER, ENCODER]


def _retract(seg: str, gid: str, seq: int) -> EventEnvelope:
    return _envelope("RetractMintedEntity",
                     {"entity_iri": f"http://data.fontem.eu/id/{seg}/{gid}",
                      "source_dataset": "amf-bdif", "reason": "no_longer_asserted"}, seq)


def test_a_retracted_company_and_person_leave_the_index(sink):
    """RetractMintedEntity deletes the entity's row (the lexical table
    follows by trigger), with no linguistics call; other kinds are ignored."""
    instance, store = sink
    instance.handle([_retract("Company", "junk-dior", 60), _retract("Person", "p-junk", 61),
                     _retract("Authority", "auth-1", 62)])
    deletes = [(sql, rows) for sql, rows in store if sql.startswith("DELETE")]
    assert deletes == [(
        "DELETE FROM search.entity_embeddings WHERE entity_type = %s AND entity_id = %s",
        [("company", "junk-dior"), ("person", "p-junk")],
    )]
    assert all(not ling.batch_calls for ling in FakeLinguistics.instances)


def test_an_upsert_before_its_retraction_is_not_embedded(sink):
    """Within a batch, a company upsert the retraction undoes is dropped; the
    other rows land as before, and an upsert after a retraction still does."""
    instance, store = sink
    instance.handle([
        _envelope("UpsertCompany", {"gmr_id": "junk-dior", "name": "Christian Dior2&",
                                    "country": "FRA"}, 70),
        _envelope("UpsertCompany", {"gmr_id": "dior", "name": "Christian Dior",
                                    "country": "FRA"}, 71),
        _retract("Company", "junk-dior", 72),
        _retract("Company", "later", 73),
        _envelope("UpsertCompany", {"gmr_id": "later", "name": "Later SA",
                                    "country": "FRA"}, 74),
    ])
    upserts = [rows for sql, rows in store if "INSERT INTO search.entity_embeddings" in sql]
    assert sorted(r[1] for rows in upserts for r in rows) == ["dior", "later"]
