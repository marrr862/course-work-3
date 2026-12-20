"""PolitiFact 2007-2026 set: LIAR2 label mapping, de-duplication, time split, metadata text (offline)."""
import json
import pandas as pd
import fakenews.politifact2026 as pf


def test_liar2_label_mapping_and_slug():
    assert pf.LIAR2_LABELS == {0: 'pants-fire', 1: 'false', 2: 'barely-true', 3: 'half-true', 4: 'mostly-true', 5: 'true'}
    assert pf.slug('Donald Trump') == 'donald-trump' and pf.slug('Facebook posts!') == 'facebook-posts'


def test_build_dedupes_keeps_newest_and_splits_by_time(tmp_path, monkeypatch):
    old = pd.DataFrame({'id': ['liar2-1', 'liar2-2', 'liar2-3'], 'label': ['true', 'false', 'half-true'],
                        'text': ['Taxes went up by ten percent.', 'The moon is made of cheese.', 'short'],
                        'date': ['2015-03-01', '2024-12-31', '2016-01-01'], 'speaker': ['a', 'b', 'c'],
                        'context': ['a speech', '', 'x'], 'source': 'liar2'})
    crawl = pd.DataFrame({'text': ['Taxes went up by ten percent!', 'Prices doubled since January.', 'Wind turbines cause cancer.'],
                          'label': ['false', 'mostly-true', 'pants-fire'], 'date': ['2025-03-02', '2025-07-01', '2026-11-18'],
                          'speaker': ['a', 'd', 'e'], 'context': [None, 'an X post', 'a TikTok video']})
    crawl_path = tmp_path / 'crawl.csv'
    crawl.to_csv(crawl_path, index=False)
    monkeypatch.setattr(pf, 'liar2', lambda: old)
    monkeypatch.setattr(pf, 'CRAWL', crawl_path)
    monkeypatch.setattr(pf, 'OUT', tmp_path)
    pf.build()
    man = pd.read_csv(tmp_path / 'split_manifest.csv')
    assert 'short' not in set(man.text)                                     # too short to be a claim
    taxes = man[man.text.str.startswith('Taxes')]
    assert len(taxes) == 1 and taxes.label.item() == 'false' and taxes.split.item() == 'valid'   # newest kept
    split = dict(zip(man.text, man.split))
    assert split['The moon is made of cheese.'] == 'train'                  # 2024-12-31 is the last training day
    assert split['Prices doubled since January.'] == 'test' and split['Wind turbines cause cancer.'] == 'test'
    assert json.loads((tmp_path / 'summary.json').read_text())['rows'] == 4


def test_second_segment_handles_missing_metadata():
    f = pd.DataFrame({'speaker': ['joe-biden', None], 'context': [float('nan'), 'a rally']})
    assert list(pf.second_segment(f)) == ['speaker: joe biden; context: ', 'speaker: ; context: a rally']
