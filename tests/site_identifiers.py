"""Identifiers of the installation this was developed on — held only as hashes.

The predictor was built and validated alongside one real home. Its
municipality, its equipment and a few of its exact entity ids leaked into
studies, examples and field descriptions over time; once a repository is
public, that is a description of someone's home. The guard that stops them
coming back cannot list them in plaintext without publishing the very thing
it protects, so it stores SHA-256 digests and compares digests. The list is
shared with energy-needs-planner, which guards the same home.

**What this does and does not buy.** It keeps the names out of the
source and out of search results, which is the realistic exposure. It
is *not* a secret: a short dictionary word can be recovered by hashing
guesses. Treat it as "not published", never as "unrecoverable".

Matching is on two shapes, both lower-cased:

- **tokens** — runs of letters and digits (``ä``/``ö``/``å`` included),
  so a model number ``AB-XY12`` yields ``xy12``, as does the entity id
  ``climate.xy12_upstairs``;
- **entity ids** — ``domain.object_id``, for ids whose individual words
  are generic but whose combination is one site's.

To add an identifier, append ``sha256(value.lower().encode()).hexdigest()``
computed somewhere that is not this repository — never the plaintext.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

_TOKEN = re.compile(r"[0-9a-zåäö]+")
_ENTITY_ID = re.compile(r"\b[a-z_]+\.[a-z0-9_]+\b")

#: sha256(lower-cased identifier). Tokens and whole entity ids alike.
SITE_IDENTIFIER_HASHES: frozenset[str] = frozenset({
    "05baaf37c214a3934a09ce0dfbe35036647f0499ec2f4ab7fe3e0a9447594a97",
    "070d33708ed7bf6c86ef8a6750f9403ddb32e05d29624ac078a31d6f721d1b22",
    "16408884aa24e7591ab0f58ba49ac15ac6cdc5f41aa0a3c354b636c2b44550e6",
    "1b0dc93c85a2f74b5ca592a4a907d1eec7ac75e70eb263a466b32a9133234b48",
    "1bc99c97574497155c8856cfde96e1a327e48284d19863abb4b2b1370213bbec",
    "2555c2722697a42d3dcdf5b7f29dc86b924bc14d45485247c44530f6c0b36f00",
    "2ada12382bdceb7cf47affe5c9fc2eff6cd40aa46c505595081975dd91a3180f",
    "362735f8496151122b4ed12bd23b368841e942f681898b3c8b3dc710eb285a82",
    "567781541aa1d043041ec08be14e1c519629784e3952d0d079ac87640242ba5e",
    "5a87af22153a62ab7e3ec9f0ad41dc3b8a59656d1382f58db58180bd43dd3830",
    "5fcf59ed103a93b4de2974259ab991d5dc94f07cac7d2df341f45d1d217875fd",
    "65f09914e198378947877ddbfe4ce27f7bf7a56659187d63198062fe5ca37dac",
    "7082b13e8f1742768b7495334d896d40edc54c10327d76caed925a9549bfbde4",
    "755c30fa4fe0c623f1de1b6e38abb7248fc38d4e8cf49010b690923e23f60f15",
    "7782195d80c55d83fb548b4b5babb62c8621d44a3c5b6115e673e9c40635a80a",
    "7c74b38279fdde734d4f40ab8f9d86d4e707baa7e0156247e19268294ee24de6",
    "7e3babaf776127bf15e378cb4382c84f77b288d5fefe2020e7946f8223d92ee6",
    "857ddc122d3a79c3b5791c38526c74381bd5990beb4cfb61f9bfca6a362f4d08",
    "89806e10f0aa2abae4b141d2bee4b9cd6755a6807140c988ba23618813797238",
    "990fdc57bf9c64cad306ee8be8b2effec757db7c55e8ad819ab52dd182eb8234",
    "99f8213365007cc88866c0bdba989cf8eb3a311fa1de04f58f0359d8e695ad96",
    "b5d484cab32adb83214454f9472aefd3c860c0f98e336291453d198c85afad27",
    "b680ffb27654d92006fdeb213edee4b6462b999f069f6206903b231480565a34",
    "bba4c4a6218b0529bb355297929cef8d2f87823f4295fb8f8499a6a4adcd2b33",
    "bd26a118096581880d9ae12c7c896a44783fd29740364b0bd9de85446a1a7912",
    "c2a61227e5d586f8afd5ad7400be9c0bb98808318b5460623ad481710ed10bbf",
    "c7f2639c4565323ba89060ec0589852da0464ec62c6bbac8b674bddc130b7118",
    "ce5cb9b3dad3be771ec682d4b96259fed12e94abd6d7e3dde12bba2f57ed9b16",
    "ce7d52deb37b1a8ddf09ede168a05361c40304366bb389831b78acb268c77d64",
    "dee366466e3df8d41a5fb3601b426b6788454681b42e17bee1fb164ba19cb419",
    "e6bca86f72962aa9d5d74a5b57626b9110ce1b037e9244b78473c7ea38e1aeab",
    "f6786bb5a042a3838ee1899d8e94ad7a159bb6880a885403ce730e7ca31f0f98",
    "f9e32ae47449e62a2be2309c18ce6c27ee809cc210baf97aefa6dd40cd2267ef",
})


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def site_identifiers_in(
    text: str, hashes: Iterable[str] = SITE_IDENTIFIER_HASHES
) -> list[str]:
    """Every site identifier in ``text``, sorted; empty when clean.

    Returns what was *found in the text*, so a failure message names the
    offending string without this module ever having held it.
    """
    wanted = frozenset(hashes)
    low = text.lower()
    found = {t for t in _TOKEN.findall(low) if _digest(t) in wanted}
    found |= {e for e in _ENTITY_ID.findall(low) if _digest(e) in wanted}
    return sorted(found)
