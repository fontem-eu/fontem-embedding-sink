"""Per-entity `embed_text` composers.

Each function returns
    (entity_type, entity_id, embed_text, country, event_date, nuts, sector, meta)
for the payload of one `Upsert*` event. Return `None` if the event
should not be embedded (e.g. TaxonomyCodes are labels, not entities;
Relationships are edges; Filings are numeric rows).

Kept small on purpose: the point of `embed_text` is the STRINGS the
model gets, not the whole payload. LaBSE is trained on sentence-scale
inputs — feeding it 100 fields of financial data would just add
noise. Aliases in, names in, one line of context in, done.

Structured filter columns (nuts, sector) and the `meta` jsonb bucket
serve the advanced-search panel — NUTS region prefix, sector top code,
per-type display fields (ticker, value_eur, etc.). None when a field
doesn't naturally exist for the entity kind.
"""
from __future__ import annotations
from typing import Any, Optional

# (type, id, embed_text, country, event_date, nuts, sector, meta)
Row = tuple[
    str, str, str,
    Optional[str], Optional[str],
    Optional[str], Optional[str],
    Optional[dict[str, Any]],
]


def _clean_join(*parts: object) -> str:
    """Join non-empty stringified parts with ' — ', collapsing whitespace."""
    strs: list[str] = []
    for p in parts:
        if p is None:
            continue
        s = str(p).strip()
        if not s or s.lower() in ("nan", "none", "null", "n/a", "-"):
            continue
        strs.append(" ".join(s.split()))
    return " — ".join(strs)


def _compact_meta(**kv: Any) -> Optional[dict[str, Any]]:
    """Drop None/empty values so we don't store noise in the jsonb column."""
    out = {k: v for k, v in kv.items() if v not in (None, "", [], {})}
    return out or None


def company(p: dict) -> Optional[Row]:
    """UpsertCompany -> embed name, aliases, context (city + country + legal_form)."""
    name = (p.get("name") or "").strip()
    if not name:
        return None
    aliases = " · ".join(p.get("aliases") or [])
    ctx = _clean_join(p.get("city"), p.get("country"), p.get("legal_form"))
    meta = _compact_meta(
        lei=p.get("lei"),
        vat=p.get("vat"),
        legal_form=p.get("legal_form"),
        hq_country=p.get("hq_country"),
        registration_status=p.get("registration_status"),
    )
    return (
        "company",
        p["gmr_id"],
        _clean_join(name, aliases, ctx),
        p.get("country"),
        None,
        # Companies don't ship NUTS today; postal_code + country would
        # need a lookup service. Leave None until that pipeline exists —
        # companies drop out of NUTS-filtered searches (correct: no info
        # = no match).
        None,
        p.get("legal_form"),
        meta,
    )


def authority(p: dict) -> Optional[Row]:
    """UpsertAuthority -> name + (city, country, authority_type) context."""
    name = (p.get("name") or "").strip()
    if not name:
        return None
    ctx = _clean_join(p.get("city"), p.get("country"), p.get("authority_type"))
    meta = _compact_meta(
        national_id=p.get("national_id"),
        url=p.get("url"),
        postal_code=p.get("postal_code"),
        city=p.get("city"),
    )
    return (
        "authority",
        p["authority_id"],
        _clean_join(name, ctx),
        p.get("country"),
        None,
        p.get("nuts"),
        p.get("authority_type"),
        meta,
    )


# value_tier boundaries mirror EU procurement thresholds (simplified,
# sub-Directive, above-Directive, mega).
_TIER_BOUNDS = ((100_000, "S"), (1_000_000, "M"), (10_000_000, "L"))


def _value_tier(value_eur: object) -> Optional[str]:
    """Map a contract's awarded value to an S/M/L/XL bucket. Returns None
    for missing or unparseable values so the facet stays coarse."""
    if value_eur is None:
        return None
    try:
        v = float(value_eur)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    for upper, label in _TIER_BOUNDS:
        if v < upper:
            return label
    return "XL"


def contract(p: dict) -> Optional[Row]:
    """UpsertContract - title is the primary lexical hit; procurement
    contracts are pure "what is this contract about".

    Keyed by the TED notice id, or, for a national register's contract
    (Portugal's BASE, ``source`` set), which has none, by its contract_key
    ("base-pt:11486932"): the id the contract page is reached by."""
    title = (p.get("title") or "").strip()
    key = p.get("ted_notice_id") or p.get("contract_key")
    if not title or not key:
        return None
    cpv = p.get("cpv")
    # CPV top-2 gives the divisional sector (e.g. "45" = construction,
    # "90" = sewage/refuse). Coarse enough for a facet, stable across
    # CPV taxonomy revisions.
    sector = str(cpv)[:2] if cpv else None
    value_eur = p.get("value_eur") or p.get("estimated_value_eur")
    meta = _compact_meta(
        cpv=cpv,
        value_eur=value_eur,
        value_tier=_value_tier(value_eur),
        authority_id=p.get("authority_id"),
        company_gmr_id=p.get("company_gmr_id"),
        language=p.get("language") or p.get("title_lang"),
    )
    return (
        "contract",
        key,
        _clean_join(title, p.get("country")),
        p.get("country"),
        p.get("publication_date"),
        p.get("nuts"),
        sector,
        meta,
    )


#: What of a disclosure's details a search row keeps: short facts. The
#: Transparency Register's free texts (goals, legislative proposals, ...)
#: and long lists (clients, contributors) belong on the entity's page; the
#: row's meta goes out with every search hit.
_META_TEXT_MAX = 200
_META_LIST_MAX = 20


def _search_details(details: dict) -> dict:
    def short(v) -> bool:
        return (isinstance(v, (int, float, bool))
                or (isinstance(v, str) and len(v) <= _META_TEXT_MAX))
    return {k: v for k, v in details.items()
            if short(v) or (isinstance(v, list) and len(v) <= _META_LIST_MAX
                            and all(short(x) for x in v))}


def disclosure(p: dict) -> Optional[Row]:
    """UpsertDisclosure - covers eu_cohesion projects and eu_lobbying
    filings. Title carries the semantic weight."""
    title = (p.get("title") or "").strip()
    if not title:
        return None
    system = p.get("system") or "disclosure"
    etype = system.replace("eu_", "").replace("-", "_")  # cohesion / lobbying
    # Kohesio + Transparency Register both project NUTS + theme +
    # programme into `details`. Kohesio keys it as `nuts_code`; keep
    # `nuts` as a legacy fallback for older loader fixtures. sector
    # is `theme_code` for cohesion, `interest_area` for lobbying.
    details = p.get("details") if isinstance(p.get("details"), dict) else {}
    nuts = details.get("nuts_code") or details.get("nuts")
    sector = details.get("theme_code") or details.get("interest_area")
    meta = _compact_meta(
        system=system,
        disclosure_type=p.get("disclosure_type"),
        year=p.get("year"),
        details=_search_details(details) or None,
    )
    return (
        etype,
        p["disclosure_id"],
        _clean_join(title, system),
        details.get("country"),
        p.get("filed_date"),
        nuts,
        sector,
        meta,
    )


def sanctioned_entity(p: dict) -> Optional[Row]:
    """UpsertSanctionedEntity -> name, aliases, subject_type, regime."""
    name = (p.get("name") or "").strip()
    if not name:
        return None
    aliases = " · ".join(p.get("aliases") or [])
    meta = _compact_meta(
        eu_reference=p.get("eu_reference"),
        sanction_regime=p.get("sanction_regime"),
        legal_basis=p.get("legal_basis"),
        listing_reason=p.get("listing_reason"),
        subject_type=p.get("subject_type"),
    )
    return (
        "sanction",
        p["entity_id"],
        _clean_join(name, aliases, p.get("subject_type"), p.get("sanction_regime")),
        p.get("nationality"),
        p.get("designation_date"),
        None,
        p.get("sanction_regime"),
        meta,
    )


def person(p: dict) -> Optional[Row]:
    """UpsertPerson -> name, other names and the country of residence.

    A natural person a national register names (Zucman Z2, the owner's
    decision of 2026-11-25). The search row carries the name and a country
    only: never the id number or the birth date the register publishes."""
    name = (p.get("name") or "").strip()
    if not name:
        return None
    aliases = " · ".join(p.get("aliases") or [])
    country = p.get("country") or p.get("nationality")
    return (
        "person",
        p["gmr_id"],
        _clean_join(name, aliases, country),
        country,
        None,
        None,
        None,
        _compact_meta(nationality=p.get("nationality"),
                      source_dataset=p.get("source_dataset")),
    )


def petition(p: dict) -> Optional[Row]:
    """UpsertPetition -> title + its objectives (one text, in full).

    Placed where the organisers' representative lives: most organisers
    carry no country upstream, and their entries are empty strings."""
    title = (p.get("title") or "").strip()
    if not title:
        return None
    orgs = p.get("organizer_countries") or []
    country = p.get("representative_country") or next((c for c in orgs if c), None)
    meta = _compact_meta(
        status=p.get("status"),
        total_supporters=p.get("total_supporters"),
        answered_date=p.get("answered_date"),
        organizer_countries=[c for c in orgs if c] or None,
        funding_total_eur=p.get("funding_total_eur"),
    )
    return (
        "petition",
        p["petition_id"],
        _clean_join(title, p.get("objectives")),
        country,
        p.get("registration_date"),
        None,
        None,
        meta,
    )


def investment_fund(p: dict) -> Optional[Row]:
    """UpsertInvestmentFund -> name + (country, fund_type) context."""
    name = (p.get("name") or "").strip()
    if not name:
        return None
    meta = _compact_meta(
        lei=p.get("lei"),
        legal_form=p.get("legal_form"),
        fund_type=p.get("fund_type"),
    )
    return (
        "fund",
        p["gmr_id"],
        _clean_join(name, p.get("country"), p.get("fund_type")),
        p.get("country"),
        None,
        None,
        p.get("fund_type"),
        meta,
    )


# Event-type -> composer. Everything not listed here is skipped.
# (Relationship / TaxonomyCode / Filing / Listing / ExchangeRate /
# AssertSameAs / Begin/EndGraphReplace - not user-facing search
# targets.)
#
# TranslateAuthorityName is NOT here: it is handled off the embed path
# entirely (see sink._apply_name_lex_i18n) — it writes only the
# translations-only name_lex_i18n lane and never re-embeds.
#: The payload keys each composer reads. The sink keeps the merged union
#: of these per row (the `parts` column) so a later event stating only some
#: of them enriches the row instead of rebuilding it from its own slice.
#: tests/test_embed_text.py fails if a composer reads a key not listed here.
PARTS: dict[str, tuple[str, ...]] = {
    "UpsertCompany": (
        "gmr_id", "name", "aliases", "city", "country", "legal_form",
        "lei", "vat", "hq_country", "registration_status",
    ),
    "UpsertAuthority": (
        "authority_id", "name", "city", "country", "authority_type",
        "national_id", "url", "postal_code", "nuts",
    ),
    "UpsertContract": (
        "ted_notice_id", "contract_key", "title", "cpv", "value_eur", "estimated_value_eur",
        "authority_id", "company_gmr_id", "language", "title_lang", "country",
        "publication_date", "nuts", "source",
    ),
    "UpsertDisclosure": (
        "disclosure_id", "title", "system", "details", "disclosure_type",
        "year", "filed_date",
    ),
    "UpsertSanctionedEntity": (
        "entity_id", "name", "aliases", "eu_reference", "sanction_regime",
        "legal_basis", "listing_reason", "subject_type", "nationality",
        "designation_date",
    ),
    "UpsertPetition": (
        "petition_id", "title", "objectives", "organizer_countries",
        "representative_country", "status",
        "total_supporters", "answered_date", "funding_total_eur",
        "registration_date",
    ),
    "UpsertInvestmentFund": (
        "gmr_id", "name", "lei", "legal_form", "fund_type", "country",
    ),
    "UpsertPerson": (
        "gmr_id", "name", "aliases", "country", "nationality", "source_dataset",
    ),
}


#: Loaders that publish a national register (Portugal's BASE, France's DECP).
#: A company row one of them creates is searched by its words alone (words_only).
REGISTER_PRODUCERS = frozenset({"load_base_pt", "load_decp_fr"})


def words_only(event_type: str, parts: dict, producer: "str | None" = None,
               has_vector: bool = False) -> bool:
    """Is this row searched by its words alone, with no vector?

    By the owner's decisions of 2026-12-05, a national register's records
    are: its contracts (``source`` set: BASE, DECP), and the companies
    only it knows -- a company row the register's loader creates. A vector
    is an insert into the HNSW indexes over every row: ~1,500 pages read,
    1.4-2.6 s a row on the search database's memory. The register holds
    ~2.5M contracts, and on shared alone 117k suppliers no other source
    names: weeks of the sink's time.

    A company keeps a vector once it has one, and gets one from the first
    event any other source publishes about it (GLEIF, TED, ...): a company
    the rest of the corpus knows is searched by meaning as well.

    Such rows are found by their words (name_lex, the lexical branch); the
    vector branch, which matches on meaning and across languages, does not
    see them."""
    if event_type == "UpsertContract":
        return bool(parts.get("source"))
    if event_type == "UpsertCompany":
        return producer in REGISTER_PRODUCERS and not has_vector
    return False


def merge_parts(event_type: str, stored: "dict | None", payload: dict) -> dict:
    """Fold one event's payload into the fields its row is composed from.

    A stated value wins; a key that is absent -- or explicitly null -- keeps
    what the row already had. That is the rule Neo4j applies when it builds
    a node's SET map and the one the Virtuoso sink applies to a partial
    UpsertCompany, so all three stores now take the same fields from the
    same event.

    Without it every producer rebuilt the row from its own slice of the
    entity. load_ted_contracts states a supplier's name and country as one
    notice spells them, so a company GLEIF had described with its city,
    aliases and legal form came back as "name - country": a thinner search
    text, and a vector to match, until a full record happened to arrive.
    """
    fresh = {k: payload[k] for k in PARTS.get(event_type) or ()
             if payload.get(k) is not None}
    return {**(stored or {}), **fresh}


COMPOSERS = {
    "UpsertCompany":         company,
    "UpsertAuthority":       authority,
    "UpsertContract":        contract,
    "UpsertDisclosure":      disclosure,
    "UpsertSanctionedEntity": sanctioned_entity,
    "UpsertPetition":        petition,
    "UpsertInvestmentFund":  investment_fund,
    "UpsertPerson":          person,
}
