"""Unit tests for the embed_text composers.

Composers must return a Row when the payload has a name/title, and
None otherwise. The join must skip nan/none/null sentinels that show
up in real GLEIF / TED / ESEF payloads.
"""
import pytest

from embedding_sink import embed_text
from embedding_sink.embed_text import (
    company, authority, contract, disclosure,
    sanctioned_entity, petition, investment_fund, COMPOSERS,
)


def test_company_composes_name_aliases_city_country():
    """Name, aliases and city/country/legal_form context all land in the text."""
    row = company({
        "gmr_id": "abc-123",
        "name": "Siemens AG",
        "aliases": ["Siemens", "SIE"],
        "city": "Munich",
        "country": "DE",
        "legal_form": "AG",
    })
    assert row is not None
    entity_type, entity_id, text, country, date, *_ = row
    assert entity_type == "company"
    assert entity_id == "abc-123"
    assert "Siemens AG" in text
    assert "Siemens · SIE" in text
    assert "Munich" in text
    assert country == "DE"
    assert date is None


def test_company_skips_when_name_missing():
    """None / empty / whitespace-only names compose to None (event skipped)."""
    assert company({"gmr_id": "x", "name": None}) is None
    assert company({"gmr_id": "x", "name": ""}) is None
    assert company({"gmr_id": "x", "name": "  "}) is None


def test_composer_skips_sentinel_placeholders():
    """'nan' / 'None' / 'N/A' appear in the raw GLEIF / TED data — must
    not survive into the embedding text where they'd become noise the
    model would try to associate with the company."""
    row = company({
        "gmr_id": "x", "name": "Real Name",
        "city": "nan", "country": "None", "legal_form": "-",
    })
    _, _, text, country, *_ = row
    assert "nan" not in text.lower()
    assert "none" not in text.lower()
    assert text == "Real Name"
    assert country == "None"  # country field is passed through raw for the filter column


def test_authority_composer():
    """UpsertAuthority composes name + context into an authority row."""
    row = authority({
        "authority_id": "auth-1", "name": "Bundeskanzleramt",
        "city": "Berlin", "country": "DE", "authority_type": "national",
    })
    assert row is not None
    assert row[0] == "authority"
    assert "Bundeskanzleramt" in row[2]


def test_contract_uses_title_and_publication_date():
    """UpsertContract keys on title and carries publication_date."""
    row = contract({
        "ted_notice_id": "n1", "title": "Cleaning services for HQ",
        "country": "PT", "publication_date": "2026-05-01",
    })
    assert row is not None
    assert row[0] == "contract"
    assert row[4] == "2026-05-01"


def test_a_register_contract_is_keyed_by_its_contract_key():
    """Portugal's BASE contracts carry no TED notice id: KeyError on every one
    used to dead-letter it, one per 75 s, and held up everything behind it."""
    base = {"contract_key": "base-pt:11486932", "source": "base-pt",
            "title": "Aquisição de serviços de limpeza", "country": "PRT",
            "publication_date": "2025-03-04", "title_lang": "pt", "cpv": "90910000"}
    row = contract(base)
    assert row[0] == "contract" and row[1] == "base-pt:11486932"
    assert row[7]["language"] == "pt"
    # The row is recomposed from its merged parts: the key must survive that.
    assert contract(embed_text.merge_parts("UpsertContract", None, base))[1] == "base-pt:11486932"
    # A TED contract keeps its notice id even where a contract_key is stated.
    assert contract({**base, "ted_notice_id": "n1"})[1] == "n1"


def test_only_a_registers_contracts_are_words_only():
    """A TED contract keeps its vector; so does every other entity type,
    and a company once anyone but the register has described it."""
    assert embed_text.words_only("UpsertContract", {"source": "base-pt", "title": "x"})
    assert not embed_text.words_only("UpsertContract", {"ted_notice_id": "n1", "title": "x"})
    assert not embed_text.words_only("UpsertCompany", {"source": "base-pt", "name": "x"})
    # A company: only one the register's loader creates, and only until it has a vector.
    assert embed_text.words_only("UpsertCompany", {"name": "x"}, "load_base_pt")
    assert embed_text.words_only("UpsertCompany", {"name": "x"}, "load_decp_fr")
    assert not embed_text.words_only("UpsertCompany", {"name": "x"}, "load_base_pt", True)
    assert not embed_text.words_only("UpsertCompany", {"name": "x"}, "load_gleif")
    # The merged parts keep the mark, so a partial event cannot lose it.
    assert embed_text.merge_parts("UpsertContract", {"source": "base-pt"},
                                  {"title": "y"})["source"] == "base-pt"


def test_a_contract_with_no_id_is_skipped_not_raised():
    """Nothing to key the row on: no row, rather than a poison event."""
    assert contract({"title": "x"}) is None


def test_disclosure_maps_system_to_entity_type():
    """eu_cohesion → cohesion; eu_lobbying → lobbying (matches search.py
    handlers which use those keys for facet buckets)."""
    row = disclosure({
        "system": "eu_cohesion", "disclosure_id": "d1",
        "title": "Bike path in Coimbra",
    })
    assert row[0] == "cohesion"

    row = disclosure({
        "system": "eu_lobbying", "disclosure_id": "d2",
        "title": "Big Tech lobbying",
    })
    assert row[0] == "lobbying"


def test_a_registrants_long_texts_stay_out_of_its_search_row():
    """The Transparency Register's free texts run to thousands of
    characters and its client lists to hundreds of names; a search row's
    meta goes out with every hit. The short facts stay."""
    row = disclosure({
        "system": "eu-lobbying", "disclosure_id": "9218245390-27",
        "title": "Beispiel Brauer-Bund e.V.",
        "details": {"goals": "Die Interessen der Brauwirtschaft vertreten. " * 40,
                    "country": "GERMANY", "category": "Trade and business associations",
                    "cost_max": 24999, "active": True, "interests": ["Taxation"],
                    "client_names": [f"Client {i}" for i in range(200)]},
    })
    assert row[7]["details"] == {"country": "GERMANY",
                                 "category": "Trade and business associations",
                                 "cost_max": 24999, "active": True, "interests": ["Taxation"]}


def test_sanctioned_entity_composer():
    """Aliases, nationality and designation_date survive into the row."""
    row = sanctioned_entity({
        "entity_id": "s1", "name": "Sanctioned Corp",
        "aliases": ["SC", "SanCorp"], "subject_type": "company",
        "sanction_regime": "EU FSD", "nationality": "RU",
        "designation_date": "2026-01-15",
    })
    assert row is not None
    assert "SC · SanCorp" in row[2]
    assert row[3] == "RU"
    assert row[4] == "2026-01-15"


OBJECTIVES = ("Require publishers that sell or license videogames to consumers in the "
              "European Union to leave said videogames in a working (playable) state.\n"
              "• Prevent the remote disabling of videogames by the publishers")


def test_a_petition_is_found_by_what_it_asks_for():
    """Regression: UpsertPetition.objectives is one text, and the composer
    read it as a list, taking its first three characters ("Req") for three
    objectives. Every petition was embedded as little more than its title,
    so a search for what an initiative asks for could not find it."""
    row = petition({
        "petition_id": "ECI(2024)000007", "title": "Stop Destroying Videogames",
        "objectives": OBJECTIVES, "organizer_countries": ["", "", "de"],
        "registration_date": "2024-06-19",
    })
    assert row is not None
    assert row[2] == ("Stop Destroying Videogames — Require publishers that sell or license "
                      "videogames to consumers in the European Union to leave said videogames "
                      "in a working (playable) state. • Prevent the remote disabling of "
                      "videogames by the publishers")


def test_a_petition_is_placed_where_its_representative_lives():
    """Most organisers carry no country upstream (an empty string): the
    representative's is the one the register states."""
    p = {"petition_id": "p1", "title": "Clean air", "objectives": "Cleaner air.",
         "organizer_countries": ["", "", "pt"]}
    assert petition({**p, "representative_country": "de"})[3] == "de"
    assert petition(p)[3] == "pt"
    assert petition({**p, "organizer_countries": ["", ""]})[3] is None


def test_investment_fund_composer():
    """UpsertInvestmentFund composes into a fund row."""
    row = investment_fund({
        "gmr_id": "f1", "name": "Test Fund", "country": "LU",
        "fund_type": "UCITS",
    })
    assert row is not None
    assert row[0] == "fund"


def test_composers_index_matches_module_functions():
    """Every event type in COMPOSERS resolves to a real function.
    Guard against dangling entries after a rename."""
    for event_type, fn in COMPOSERS.items():
        assert callable(fn), f"{event_type} composer is not callable"
        assert event_type.startswith("Upsert")


# ---------- advanced-filter fields (nuts, sector, meta jsonb) ----------

def test_contract_projects_nuts_sector_and_value_tier_meta():
    """Contract composer pulls NUTS + CPV-top-2 as sector + value_tier
    into meta. Filter surface for the advanced-search panel."""
    row = contract({
        "ted_notice_id": "TED-1", "title": "Cleaning services HQ",
        "country": "PT", "nuts": "PT18",
        "cpv": "90910000", "value_eur": 350_000,
        "authority_id": "AUTH-42", "publication_date": "2026-05-01",
    })
    assert row is not None
    # positional: (type, id, text, country, event_date, nuts, sector, meta)
    assert row[5] == "PT18"
    assert row[6] == "90"                # CPV top-2 = "sewage/refuse services"
    assert row[7]["value_tier"] == "M"   # 100k-1M
    assert row[7]["value_eur"] == 350_000
    assert row[7]["authority_id"] == "AUTH-42"


def test_authority_projects_nuts_and_authority_type_as_sector():
    """UpsertAuthority: nuts direct + authority_type as sector; meta carries url/national_id."""
    row = authority({
        "authority_id": "AUTH-9", "name": "Ministry of Defence",
        "country": "IE", "nuts": "IE04", "authority_type": "ministry",
        "national_id": "9999", "url": "https://gov.ie/def", "city": "Dublin",
    })
    assert row is not None
    assert row[5] == "IE04"
    assert row[6] == "ministry"
    assert row[7]["national_id"] == "9999"
    assert row[7]["url"] == "https://gov.ie/def"


def test_disclosure_cohesion_pulls_nuts_from_details():
    """eu_cohesion projects put NUTS + theme in payload.details. Kohesio
    ships the key as `nuts_code`; the legacy `nuts` key is still accepted
    so old loader test fixtures keep working."""
    row = disclosure({
        "system": "eu_cohesion", "disclosure_id": "COH-1",
        "title": "Rail electrification NUTS PT16",
        "filed_date": "2026-05-01",
        "details": {"nuts_code": "PT16", "theme_code": "TO7", "country": "PT"},
    })
    assert row is not None
    assert row[0] == "cohesion"
    assert row[3] == "PT"    # country pulled from details
    assert row[5] == "PT16"
    assert row[6] == "TO7"

    # legacy key still works
    row_legacy = disclosure({
        "system": "eu_cohesion", "disclosure_id": "COH-2",
        "title": "Legacy fixture",
        "details": {"nuts": "PT17"},
    })
    assert row_legacy is not None
    assert row_legacy[5] == "PT17"


def test_company_leaves_nuts_none_but_populates_meta():
    """Companies don't ship a NUTS field yet; ensure it stays None
    and doesn't accidentally get filled from unrelated fields."""
    row = company({
        "gmr_id": "abc", "name": "Siemens AG",
        "country": "DE", "legal_form": "AG",
        "lei": "LEI-DE-1234567890",
    })
    assert row is not None
    assert row[5] is None                          # no nuts
    assert row[6] == "AG"                          # legal_form as coarse sector
    assert row[7]["lei"] == "LEI-DE-1234567890"


def test_meta_drops_none_and_empty_values():
    """`_compact_meta` shouldn't preserve None/empty entries — they'd
    bloat the jsonb column without adding filter or display value."""
    row = investment_fund({
        "gmr_id": "f1", "name": "Test Fund", "country": "LU",
        "fund_type": None, "lei": "", "legal_form": None,
    })
    assert row is not None
    # All optionals None/empty -> meta itself becomes None
    assert row[7] is None


def test_contract_value_tier_boundaries():
    """Boundary check on the tier bucketing."""
    tests = [(50_000, "S"), (100_000, "M"), (999_999, "M"),
             (1_000_000, "L"), (10_000_000, "XL")]
    for value, expected in tests:
        row = contract({
            "ted_notice_id": f"T-{value}", "title": "x",
            "country": "PT", "value_eur": value,
        })
        assert row is not None
        assert row[7]["value_tier"] == expected, f"value={value}"


# ── parts: what a row is composed from, merged across events ──────────

#: A payload stating every key its composer reads, per event type. The
#: drift guard below composes from these, so a key a composer reads but
#: PARTS does not declare shows up as a failure rather than as a field
#: that silently disappears from search the next time a partial producer
#: touches the row.
_FULL_PAYLOADS = {
    "UpsertCompany": {
        "gmr_id": "c1", "name": "Siemens AG", "aliases": ["Siemens"],
        "city": "Munchen", "country": "DEU", "legal_form": "AG", "lei": "L1",
        "vat": "V1", "hq_country": "DEU", "registration_status": "ACTIVE",
    },
    "UpsertAuthority": {
        "authority_id": "a1", "name": "Camara Municipal", "city": "Lisboa",
        "country": "PRT", "authority_type": "MUNICIPALITY", "national_id": "N1",
        "url": "https://example.test", "postal_code": "1000", "nuts": "PT17",
    },
    "UpsertContract": {
        "ted_notice_id": "n1", "title": "Road works", "cpv": "45000000",
        "value_eur": 1000, "estimated_value_eur": 900, "authority_id": "a1",
        "company_gmr_id": "c1", "language": "EN", "country": "PRT",
        "publication_date": "2026-05-01", "nuts": "PT17",
        "contract_key": "k1", "title_lang": "en", "source": "base-pt",
    },
    "UpsertDisclosure": {
        "disclosure_id": "d1", "title": "Bridge renewal", "system": "eu_cohesion",
        "details": {"nuts_code": "PT11", "theme_code": "01", "country": "PRT"},
        "disclosure_type": "grant", "year": 2024, "filed_date": "2026-01-01",
    },
    "UpsertSanctionedEntity": {
        "entity_id": "s1", "name": "Some Entity", "aliases": ["Alias"],
        "eu_reference": "EU.1", "sanction_regime": "RU", "legal_basis": "Reg 1",
        "listing_reason": "Reason", "subject_type": "entity",
        "nationality": "RUS", "designation_date": "2026-01-01",
    },
    "UpsertPetition": {
        "petition_id": "p1", "title": "Clean air", "objectives": "Cleaner air in cities.",
        "organizer_countries": ["PRT"],
        "representative_country": "pt", "status": "OPEN", "total_supporters": 5,
        "answered_date": "2026-02-01", "funding_total_eur": 10,
        "registration_date": "2026-01-01",
    },
    "UpsertInvestmentFund": {
        "gmr_id": "f1", "name": "A Fund", "lei": "L2", "legal_form": "SICAV",
        "fund_type": "ETF", "country": "LUX",
    },
    "UpsertPerson": {
        "gmr_id": "p1", "name": "Mārtiņš Balodis", "first_name": "Mārtiņš",
        "last_name": "Balodis", "aliases": ["Balodis Mārtiņš"], "nationality": "LVA",
        "country": "LVA", "birth_date": "1989-03", "id_number": "270389-*****",
        "source_dataset": "lv_business_register", "ftm_id": "lv-1",
    },
}


class _Recording(dict):
    """A payload that remembers every key the composer asked it for."""

    def __init__(self, data):
        super().__init__(data)
        self.seen = set()

    def get(self, key, default=None):
        self.seen.add(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self.seen.add(key)
        return super().__getitem__(key)


@pytest.mark.parametrize("event_type", sorted(embed_text.COMPOSERS))
def test_every_key_a_composer_reads_is_declared_in_parts(event_type):
    """PARTS drives what the sink stores and merges. A key read but not
    declared is dropped from `parts`, so the next partial event composes
    without it — the exact regression this column exists to stop."""
    payload = _Recording(_FULL_PAYLOADS[event_type])
    assert embed_text.COMPOSERS[event_type](payload) is not None
    undeclared = payload.seen - set(embed_text.PARTS[event_type])
    assert not undeclared, f"{event_type} reads undeclared keys: {sorted(undeclared)}"


@pytest.mark.parametrize("event_type", sorted(embed_text.COMPOSERS))
def test_declared_parts_are_real_payload_keys(event_type):
    """The other direction: a typo in PARTS would quietly never merge."""
    unknown = set(embed_text.PARTS[event_type]) - set(_FULL_PAYLOADS[event_type])
    assert not unknown, f"{event_type} declares keys no payload has: {sorted(unknown)}"


def test_merge_keeps_what_the_event_does_not_state():
    """The merge rule itself: stated wins, unstated survives."""
    stored = {"gmr_id": "c1", "name": "Siemens AG", "city": "Munchen",
              "legal_form": "AG"}
    merged = embed_text.merge_parts(
        "UpsertCompany", stored, {"gmr_id": "c1", "name": "SIEMENS AG", "country": "DEU"})
    assert merged["name"] == "SIEMENS AG", "a stated value wins"
    assert merged["country"] == "DEU", "a new field is added"
    assert merged["city"] == "Munchen" and merged["legal_form"] == "AG"


def test_a_null_is_not_a_statement():
    """The Neo4j sink builds its SET map from non-null values only; this
    store has to take the same fields from the same event."""
    merged = embed_text.merge_parts(
        "UpsertCompany", {"gmr_id": "c1", "city": "Munchen"},
        {"gmr_id": "c1", "city": None})
    assert merged["city"] == "Munchen"


def test_merge_ignores_keys_no_composer_reads():
    """Only the fields a row is composed from are stored — parts is not a
    copy of the event."""
    merged = embed_text.merge_parts(
        "UpsertCompany", None, {"gmr_id": "c1", "name": "N", "postal_code": "1000"})
    assert merged == {"gmr_id": "c1", "name": "N"}


def test_an_unknown_event_type_merges_nothing():
    """An event with no composer declares no parts, so it adds none."""
    assert embed_text.merge_parts("UpsertWhatever", {"a": 1}, {"b": 2}) == {"a": 1}


# ── people (UpsertPerson, Zucman Z2 -- the owner's decision of 2026-11-25) ──

PERSON = {
    "gmr_id": "3f1c1f0e-8a8e-5c55-9b7f-0d6f1b2b7a10", "name": "Mārtiņš Balodis",
    "first_name": "Mārtiņš", "last_name": "Balodis", "aliases": ["Balodis Mārtiņš"],
    "nationality": "LVA", "country": "LVA", "birth_date": "1989-03",
    "id_number": "270389-*****", "source_dataset": "lv_business_register",
}


def test_a_person_is_found_by_name_and_other_names():
    """Name, other names and the country; nationality and register as meta."""
    row = embed_text.person(PERSON)
    assert row[0] == "person" and row[1] == PERSON["gmr_id"]
    assert row[2] == "Mārtiņš Balodis — Balodis Mārtiņš — LVA"
    assert row[3] == "LVA"
    assert row[7] == {"nationality": "LVA", "source_dataset": "lv_business_register"}


def test_a_person_s_identifiers_stay_out_of_search():
    """The search row is the name and a country: never the id number or
    the birth date the register publishes."""
    row = embed_text.person(PERSON)
    flat = " ".join(str(x) for x in row)
    assert "270389" not in flat and "1989" not in flat


def test_a_person_without_a_name_is_not_embedded():
    """Nothing to search by, nothing to embed."""
    assert embed_text.person({**PERSON, "name": " "}) is None


def test_upsert_person_is_composed():
    """UpsertPerson reaches the person composer."""
    assert embed_text.COMPOSERS["UpsertPerson"] is embed_text.person
