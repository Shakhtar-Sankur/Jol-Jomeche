# Monsoon 2027 test, fixed before the rains

> বর্ষা ২০২৭-এর পরীক্ষা: বৃষ্টির আগেই নিয়ম ঠিক করা। ঝুঁকির মানচিত্র ও এই নিয়ম ১ জুন ২০২৭-এর আগে স্থির করা হবে, তারপর আর কিছু বদলানো হবে না। বর্ষায় যে রাস্তাগুলিতে জল জমার খবর আসবে, সেগুলি মানচিত্রে কতটা ঝুঁকিপূর্ণ ছিল তা মাপা হবে, এবং ফল যা-ই হোক প্রকাশ করা হবে।

The Living Twin says which Kolkata streets are most likely to be waterlogged (water above 10 cm for at least an hour). This file fixes, **before the 2027 monsoon**, exactly how that claim will be tested against the streets reported waterlogged during the monsoon. Nothing in it changes once the map is frozen. The result is published whatever it shows.

## 1. What is frozen, and when

- The risk map: `streets.geojson` and `risk_cells.npz`, made by `twin/risk.py` from the storm ensemble.
- This file.
- **Freeze:** at one commit, before **1 June 2027**. Kolkata's monsoon usually sets in around mid-June. The commit hash and the SHA-256 of both map files will be written into section 9, in a commit made the same day.
- Any later change to the model is a new version, tested on the next monsoon, not on this one.

## 2. Which days count

A day counts if **64.5 mm or more** of rain (IMD's "heavy rain") is recorded within 24 hours, from 8:30 am to 8:30 am, at IMD Alipore or at any KMC rain gauge, as published by IMD or KMC. Days are listed from those published figures before any report for that day is read.

## 3. Which reports count

A report counts if it is published within 36 hours of the start of a counted day, names a street, crossing or stretch of road inside KMC, and says water stood there (waterlogged, জল জমেছে, জলমগ্ন, traffic stopped by water). Sources, all public:

1. Kolkata Police traffic advisories (official accounts)
2. Kolkata Municipal Corporation statements
3. Newspapers and news channels: The Telegraph, Anandabazar Patrika, Ei Samay, The Times of India (Kolkata), Millennium Post, ABP Ananda, and others found by the same search

For every report, record the date, the source link, the exact words, and the place named. The search terms are fixed: `waterlogged Kolkata`, `waterlogging Kolkata`, `জল জমেছে কলকাতা` and `জলমগ্ন কলকাতা`, plus each counted date. Reports that only name a whole area, such as "Behala", are kept in a separate list and used only in section 7.

## 4. From report to street segments

This step is done **blind**: `twin/match.py` turns place names into segment IDs without reading any risk value.

- **A named road:** every segment of that road inside KMC. If the report names a stretch ("from A to B"), only that stretch.
- **A crossing "X and Y":** the segments of both roads within 150 m of where they meet.
- A place matched to no segment is listed as unmatched and not scored.

Each place is scored once, even if it is reported on several days.

## 5. What it is compared with

Reports favour big roads, so each reported segment is compared only with segments **of the same road kind** (primary, secondary, tertiary, residential and so on) inside KMC that were **not** reported.

## 6. The score, and what counts as success

For each reported place:
- **Percentile rank:** the rank of its `often` value (the share of storms in which it waterlogs) among the comparison segments of its kind. 50 is what chance gives; 100 means it was the riskiest of its kind.
- **Crossings and stretches:** for a place made of several segments, take the highest `often` among them.

The **primary score** is the mean percentile rank over all reported places. A place whose road kind has fewer than 20 comparison segments is not scored. The scoring is done by `twin/score.py`, with bootstrap seed 2027.

The same score is computed for the **baseline**, "lowest ground floods first": `low_ground`, how low the ground under the segment is.

**Success**, both judged with 10,000 bootstrap resamples of the reported places:
1. The Living Twin's mean rank is above 50, with the 95% interval above 50.
2. The Living Twin's mean rank is above the baseline's, with the 95% interval of the difference above 0 (paired resamples).

If fewer than 30 places are reported, the test is reported as too small to decide.

## 7. Secondary checks (reported, not used to judge success)

- **"From how much rain":** for each counted day and each reported segment, is its `from_mm` at or below that day's rain at the nearest gauge?
- **Areas:** the area-only reports from section 3, scored the same way using the wards that cover the named area.
- **Where it fails:** the reported places ranked below 25, listed by ward. For example, does the south-east, which Surakkha missed in September 2025, still fail?

## 8. Known limits

- Reports come from where reporters and traffic police are, not from every lane.
- A street can flood without being reported. So a high-risk street with no report is not counted as a miss; only reported streets are scored.
- The model does not know the underground drains. Its range of drain rates is an assumption, not a measurement.

## 9. Freeze record

*(Filled in on the freeze day.)*

| | |
|---|---|
| Freeze date | |
| Commit | |
| SHA-256 `streets.geojson` | |
| SHA-256 `risk_cells.npz` | |
