# Labelling Guidelines

Good labels matter more than a clever model. These rules keep the dataset **consistent, checkable and fair**.

## Labels

| Label | Meaning | Required evidence |
|---|---|---|
| **1: fake / misleading** | The post makes a **factual claim** that a credible fact-checker or an official correction has shown to be **false, misleading, altered or out of context** | `evidence_link` to the fact-check or correction |
| **0: real** | A normal news post from an established outlet, with no known false claim | `post_link` |

## Label 1 when the post…
- states a false fact (e.g. "this drink cures cancer 100%")
- uses an **old or unrelated photo/video** with a new caption (e.g. a flood photo from another country)
- is a **scam** dressed as news or an official announcement (fake giveaways, fake government aid, fake jobs)
- shows an **edited or AI-generated** image presented as real
- invents a quote, event or statistic

## Do NOT label 1
- **Opinions, criticism or commentary**, even if you disagree with them
- **Satire** that is clearly marked as satire
- Posts that are only **rude, biased or low quality** but contain no proven false claim
- Claims that are **not yet verified** either way. Leave them out of the dataset.
- **News about** a scam or a rumour (e.g. "Police warn about fake job ads"). That is real news (label 0) and a useful hard example.

> Rule of thumb: **no evidence link → no label 1.**

## Text handling
- Paste the post text **as written**: keep spelling mistakes, emojis and `!!!`. The model needs to see real style.
- If the post is mainly an image, type the visible Khmer text and write `text from image` in `notes`.
- Remove **phone numbers, account numbers and names of private people**. Replace them with `[PHONE]` or `[NAME]`.
- One row per distinct post. If the same claim is copied by many pages, keep up to 3 versions and note `same claim as row N`.

## Category values
`health` · `scam` · `job` · `disaster` · `politics` · `celebrity` · `other`

## Balance and sources
- Real posts: at least **5 different outlets**, mixed topics. Never take them all from one page.
- Fake posts: try to cover every category, not only one easy type such as scams.
- Record the dates collected in DEVLOG (the dataset has a time period, and topics change over time).

## Quality check (before training)
1. A second person labels **30 random rows** without seeing your labels.
2. Agreement = rows with the same label ÷ 30. Record it in DATA_CARD.md.
3. Discuss every disagreement, fix the guideline if it was unclear, and note the change in DEVLOG.
