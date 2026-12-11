# Kolkata Living Twin · জল জমেছে

**Which Kolkata streets fill with water when it rains hard, and from how much rain?** A waterlogging-risk map of every street in Kolkata, built from 48 simulated storms on a GPU, and tested against the streets actually reported waterlogged in the **2027 monsoon**, by rules fixed before the rains.

> জল জমেছে: কলকাতার প্রতিটি রাস্তায় জোর বৃষ্টিতে জল জমার ঝুঁকি, এবং কত বৃষ্টিতে জল জমে। ২০২৭-এর বর্ষায় আসল খবরের সঙ্গে মিলিয়ে পরীক্ষা, নিয়ম বৃষ্টির আগেই ঠিক করা। কলকাতা, পশ্চিমবঙ্গে তৈরি।

Built in Kolkata, Paschimbanga. It is the next stage of [Surakkha](https://github.com/Shakhtar-Sankur/surakkha), the open flood model of Kolkata, and uses its corrected ground, its water engine and its grid.

**This is not a forecast or an official warning.** It is a planning map, tested in the open.

## Why

Surakkha rebuilt the storm of 22–23 September 2025 and found central Kolkata's flooding, but not the south-east's, where water stood for three days. Its own notes give two reasons:
- **One drain rate everywhere:** the city's drains are one assumed rate (6 mm an hour), because KMC's drainage figures are not public.
- **A small test:** only ten reported places, too few to decide either way.

The Living Twin answers both:
- **A range of drains:** instead of one storm with one guessed drain rate, it runs 48 storms across a range of rain, drains and tide, and reports how often each street waterlogs.
- **A real test:** instead of ten places, it will be scored against every street reported waterlogged in the 2027 monsoon, by a test written down now ([MONSOON-2027-TEST.md](MONSOON-2027-TEST.md)).

## What "waterlogged" means here

Water above **10 cm** for at least **one hour**: what Kolkata means by *জল জমেছে*, not a puddle that drains in minutes.

For every street segment (Mohanagar's roads, cut into pieces of about 200 m):
- **often:** the share of the 48 storms in which it waterlogs;
- **from_mm:** the least day's rain (65, 116, 205 or 300 mm, IMD's categories) that waterlogs it with typical drains.

## The storms

| Axis | Values |
|---|---|
| Rain in the day | 65, 116, 205, 300 mm: IMD's heavy, very heavy and extremely heavy thresholds; 300 mm is about September 2025 at Garia |
| Pattern | steady over 3 hours, or the hour-by-hour shape IMD reported on 22–23 September 2025 (9 hours, sharp peak) |
| Drains | 3, 6, 12 mm an hour (Surakkha's 6, halved and doubled) |
| Tide | the heaviest hour at high tide, or at low tide |

Each storm is followed by 24 dry hours, to see where water lingers. The physics is Surakkha's version 2/3:
- canals hold and spill water;
- the Hooghly is a tidal outlet with one-way gates;
- water leaves at the model's edge down the ground slope.

## The GPU engine

`twin/engine_gpu.py` is Surakkha's water engine, the same scheme step for step, rewritten as whole-grid PyTorch operations in double precision. Before anything else it was checked against the original:

| Check | Result |
|---|---|
| Surakkha's self-tests (still water stays still, rain accounted for, river gate, edge outflow) | all passed, to 10⁻¹⁴ |
| Same storm on the real Kolkata grid (1.64 million land cells), 40 minutes | every cell's depth within **3 × 10⁻¹² m** of the original |
| 2 hours of rain at 25 mm/h, then 2 dry hours, on the same grid | every cell's depth within **3 × 10⁻¹² m**; water volume within 2 × 10⁻¹⁶ of the original (`results/engine_check_long.json`) |

## The Monsoon 2027 test

The full rules are in [MONSOON-2027-TEST.md](MONSOON-2027-TEST.md). In short:

1. **Freeze** the map before 1 June 2027.
2. **Collect reports:** every street reported waterlogged on days of 64.5 mm or more rain, from Kolkata Police traffic advisories, KMC and newspapers.
3. **Match blind:** turn each report into street segments without looking at the risk values (`twin/match.py`).
4. **Score** each reported street's rank against unreported streets of the same kind: 50 is chance (`twin/score.py`).
5. **Success** means two things:
   - the mean rank is above 50;
   - the map beats the plain "lowest ground floods first" baseline.

   Both are judged with bootstrap intervals, and the result is published whatever it shows.

## Run

```
pip install -r requirements.txt
python twin/check_engine.py SURAKKHA_DIR 20                    # GPU engine vs Surakkha's (needs a Surakkha checkout)
python twin/ensemble.py data/grid20.npz runs/                  # the 48 storms (GPU; resumes after a disconnect)
python twin/risk.py data/grid20.npz runs/ data/roads.json.gz risk/
python twin/match.py risk/streets.geojson REPORTS.csv matched.csv --aliases data/road_aliases.csv   # monsoon test, step 4
python twin/score.py risk/streets.geojson matched.csv score.json                                   # monsoon test, steps 5-6
```

## Tests so far

- **Engine:** the GPU engine against Surakkha's, above (`results/`).
- **Whole pipeline:** 3 shortened storms on a CPU, then the risk map (81,581 street segments; rain accounted for to 10⁻¹⁴), then matching and scoring practice reports (`tests/`):
  - matching found both spellings of a road together, a crossing (9 segments), a stretch (9 segments) and a misspelling, and flagged a road that does not exist;
  - scoring gave its "too few places" verdict below 30 places, as the rules say.
- **These practice numbers are not a result.** They come from 3 shortened storms and from places already known since September 2025; the file is named `practice_score_NOT_A_RESULT.json` so it cannot be mistaken for one.
- **Not done yet:** the full 48-storm run, which needs a GPU.

Or run it all on a free Colab GPU: [`notebooks/storm_ensemble.ipynb`](notebooks/storm_ensemble.ipynb).

## Data

- `data/grid20.npz`: Surakkha's 20 m grid of Kolkata.
  - Ground: Copernicus GLO-30 DEM © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA, corrected with NASA ICESat-2.
  - Open share: from Mohanagar's buildings.
  - Water and parks: © OpenStreetMap contributors (ODbL).
- `data/roads.json.gz`: Mohanagar's roads, © OpenStreetMap contributors (ODbL), snapshot of 2 December 2026.

## Licence

- **Code:** MIT.
- **Data:** under the licences above.
