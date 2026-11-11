from __future__ import annotations

import numpy as np
import pandas as pd


def event_labels(
    documents: pd.DataFrame,
    returns: pd.DataFrame,
    market_returns: pd.Series,
    horizon_days: int = 5,
) -> pd.Series:
    """Calculate post-filing cumulative abnormal returns.

    A filing accepted after the close is tradable from the next business day. Labels
    therefore begin strictly after the accepted calendar date.
    """
    values: list[float] = []
    for row in documents.itertuples():
        event_date = pd.Timestamp(row.accepted_at).tz_convert(None).normalize()
        future = returns.index[returns.index > event_date][:horizon_days]
        if row.ticker not in returns or len(future) < horizon_days:
            values.append(np.nan)
            continue
        asset_growth = (1.0 + returns.loc[future, row.ticker]).prod()
        market_growth = (1.0 + market_returns.reindex(future)).prod()
        values.append(float(asset_growth - market_growth))
    return pd.Series(values, index=documents.index, name=f"abnormal_return_{horizon_days}d")
