# Financial Sentiment Analyzer

Does news sentiment about a company predict what its stock does the next day? This project collects real financial news and stock prices for 12 large-cap companies, scores each headline with multiple sentiment models, and tests whether that sentiment has any statistically detectable relationship with forward stock returns.

## What's here

Two notebooks, meant to be run in order:

1. **`data-collect.ipynb`** — pulls recent financial news (via NewsAPI) and daily stock prices (via `yfinance`) for 12 tickers: AAPL, MSFT, JPM, TSLA, NVDA, GOOGL, AMZN, META, AMD, BAC, WMT, XOM. Saves raw CSVs to `../data/news/` and `../data/prices/`.
2. **`sentiment-analysis.ipynb`** — cleans the article text, scores it with four sentiment models, aligns each article with the *next* trading session, and tests the correlation between sentiment and forward returns.

## Sentiment models used

- **FinBERT** (`ProsusAI/finbert`) — BERT fine-tuned on financial text
- **BERT_General** (`nlptown/bert-base-multilingual-uncased-sentiment`) — general-purpose multilingual sentiment BERT
- **TextBlob** — lexicon-based baseline
- **VADER** — lexicon tuned for social media

All four are run on every article so they can be compared against each other, not just used together.

## Method, briefly

The naive way to test "does sentiment move the stock" is to correlate sentiment with the *same-day* return — but by the time an article is published, that day's price move has often already happened, so that test would just measure hindsight. To avoid that, this analysis:

- Maps each article to the **next available trading session** (`merge_asof`), so weekend/holiday news isn't dropped or misaligned.
- Correlates sentiment against the **forward** return (1-day, 3-day, 5-day *after* publication), not the return that already happened.
- Pools observations across all 12 tickers (z-scored per ticker) for statistical power, since any single company only has a couple weeks of daily data — not enough to trust a per-ticker correlation on its own.
- Uses bootstrap confidence intervals rather than trusting a single point estimate.

## What we found

**The four sentiment models mostly disagree with each other.** FinBERT and the general-purpose BERT model agree on only ~37% of labels; FinBERT vs. TextBlob is lower still. This isn't "complementary signal" — it means generic and social-media-trained models routinely misread financial language (e.g. "shares fell," "beat estimates" don't carry ordinary-language sentiment). Because of this, **only FinBERT** — the one model actually trained on financial text — is used for the sentiment-price test; the others are kept for comparison.

**FinBERT sentiment does not predict next-day returns in this sample.** Pooled across 12 companies (n = 141 ticker-days), the correlation between sentiment and the next day's forward return is r ≈ 0.000, p = 1.000, with a 95% bootstrap CI of [-0.187, 0.177] — centered almost exactly on zero. That interval is tight enough to rule out a moderate or large effect; a small one (r ≈ 0.05–0.10) could still be hiding inside it, but nothing here supports "sentiment moves the stock the next day."

**This is treated as a real result, not a failed experiment.** It's consistent with market efficiency: public headline sentiment is usually already priced in by the time an article is published, so a same-source retail signal predicting the *next* day's move would be the surprising outcome, not the expected one. A clean, well-powered null is more informative than a spurious correlation would have been.

**Caveats that are explicit in the analysis, not hidden:** the collection window is short (18 trading days, capped by NewsAPI's free-tier 1-month lookback), several tickers (AMZN, META, MSFT) have too few articles to trust individually, and a mild U-shaped pattern in the sentiment-quintile chart is flagged as suggestive but untested — it didn't hold up in the pooled linear test and would need its own significance test before drawing anything from it.

## What would come next

The biggest lever left is calendar time, not company count. Re-running the same collection notebook periodically to accumulate more trading days (rather than adding more tickers) is the direct way to either firm up this null result or surface a small effect that 18 days and 12 mega-caps can't resolve.

## Setup

Requires a `.env` file (gitignored) with:

```
NEWS_API_KEY=...
NEWS_API_URL=...
```

Key dependencies: `pandas`, `numpy`, `yfinance`, `requests`, `torch`, `transformers`, `textblob`, `vaderSentiment`, `scipy`, `plotly`, `matplotlib`, `seaborn`.

Run `data-collect.ipynb` first — `sentiment-analysis.ipynb` reads its output from `../data/news/` and `../data/prices/` and will raise `FileNotFoundError` if that data doesn't exist yet.
