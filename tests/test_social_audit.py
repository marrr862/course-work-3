import numpy as np
import pandas as pd
from fakenews.social import EPOCH_MS
from fakenews.social_audit import abs_times, add_times, temporal_split


def snowflake(ms):
    return (ms - EPOCH_MS) << 22


def test_absolute_times_ignore_untimed_ids_and_missing():
    t0 = 1_500_000_000_000
    first, last = abs_times(f'{snowflake(t0 + 5000)} {snowflake(t0)} 12345')
    assert (first, last) == (t0, t0 + 5000)
    assert all(np.isnan(x) for x in abs_times(np.nan))


def test_temporal_split_is_ordered_and_disjoint():
    t0 = 1_500_000_000_000
    df = pd.DataFrame({'id': range(100), 'label': ['fake', 'real'] * 50, 'source': 'gossipcop', 'text': 'x',
                       'tweet_ids': [str(snowflake(t0 + i * 86_400_000)) for i in range(99, -1, -1)]})
    tr, va, te = temporal_split(add_times(df))
    assert (len(tr), len(va), len(te)) == (70, 15, 15)
    assert tr.first_ms.max() < va.first_ms.min() and va.first_ms.max() < te.first_ms.min()
    assert not set(tr.id) & set(te.id)


def test_items_without_timestamps_are_left_out_of_temporal_split():
    df = pd.DataFrame({'id': [1, 2], 'label': ['fake', 'real'], 'source': 'politifact', 'text': 'x',
                       'tweet_ids': [np.nan, '12345']})
    tr, va, te = temporal_split(add_times(df))
    assert len(tr) + len(va) + len(te) == 0
