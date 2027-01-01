# v2.18.2 — the last HA-SPP release

**This is the last release of HA-spot-price-predictor (HA-SPP).** A compatible release of its successor, **Spot Price Predictor (SPP)**, will replace it. The forecast has not changed since v2.18.1. Home Assistant now shows a notice about the move under Settings → System → Repairs.

## What happens next

- SPP will be published at https://github.com/watti-matti/spot-price-predictor. The link opens once SPP is public.
- **About two weeks after this release, this repository will be made private.** Its code, releases and issues will then no longer be publicly available, and HACS can no longer download or reinstall HA-SPP.
- An installed HA-SPP stays on your system, but it gets no more fixes or model updates. HACS may show an error for it until you move to SPP.

## Moving to SPP

Wait until the SPP link opens, then:

1. Back up Home Assistant.
2. In HACS, remove `HA-spot-price-predictor`. **Do not delete the integration under Settings → Devices & services**, because that deletes your settings.
3. In HACS, add `https://github.com/watti-matti/spot-price-predictor` as a custom repository of type *Integration*, and download it.
4. Restart Home Assistant.

**What you keep:** SPP uses the same integration name, `spot_price_predictor`, so your settings and existing sensors carry over.

**What changes:** SPP has a newer price model, so forecasts will differ. The self-learning calibration starts again and needs about 1–3 weeks.

## Also coming: Energy Needs Planner (ENP)

SPP will be published together with **Energy Needs Planner**, which plans how much energy each heating load should use per day over the coming week and passes the plan to EMHASS. SPP also works without it. Both will come with dashboards in Finnish and English.

Thank you for using HA-SPP.

## Suomeksi

**Tämä on HA-spot-price-predictorin (HA-SPP) viimeinen julkaisu.** Sen korvaa yhteensopiva **Spot Price Predictor (SPP)**. Ennuste ei ole muuttunut versiosta v2.18.1. Home Assistant näyttää nyt siirtymisestä ilmoituksen kohdassa Asetukset → Järjestelmä → Korjaukset.

- SPP julkaistaan osoitteessa https://github.com/watti-matti/spot-price-predictor. Linkki avautuu, kun SPP on julkinen.
- **Tämä repositorio muutetaan yksityiseksi noin kahden viikon kuluttua tästä julkaisusta.** Sen koodi, julkaisut ja vikailmoitukset eivät ole sen jälkeen julkisesti saatavilla, eikä HA-SPP:tä voi enää ladata tai asentaa uudelleen HACSin kautta.
- Asennettu HA-SPP jää järjestelmääsi, mutta siihen ei tule enää korjauksia eikä mallipäivityksiä. HACS voi näyttää siitä virheilmoituksen, kunnes siirryt SPP:hen.

**Siirtyminen SPP:hen, kun linkki avautuu:**

1. Varmuuskopioi Home Assistant.
2. Poista `HA-spot-price-predictor` HACSista. **Älä poista integraatiota kohdasta Asetukset → Laitteet ja palvelut**, koska silloin asetuksesi poistuvat.
3. Lisää HACSiin mukautettu repositorio `https://github.com/watti-matti/spot-price-predictor` (tyyppi *Integration*) ja lataa se.
4. Käynnistä Home Assistant uudelleen.

Asetuksesi ja nykyiset sensorisi säilyvät. Hintamalli on uudempi, joten ennusteet muuttuvat, ja itseoppiva kalibrointi alkaa alusta (noin 1–3 viikkoa).

Samalla julkaistaan **Energy Needs Planner (ENP)**, joka suunnittelee lämmityskuormien päivittäisen energiantarpeen tulevalle viikolle ja välittää suunnitelman EMHASSille. SPP toimii myös ilman sitä. Molempiin tulee ohjausnäkymät suomeksi ja englanniksi.

Kiitos, että käytit HA-SPP:tä.
