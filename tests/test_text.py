import pandas as pd

from marketnlp.text import extract_item, lexical_features, normalize_text


def test_normalization_removes_html_and_masks_numbers():
    assert normalize_text("<b>Revenue 123.4</b>") == "revenue <num>"


def test_item_extraction_stops_at_next_item():
    text = "Item 7. Management discussion here. Item 8. Financial statements."
    assert extract_item(text, "7") == "management discussion here."


def test_lexical_tone_has_expected_sign():
    documents = pd.DataFrame({"text": ["resilient improved", "adverse uncertain"]})
    features = lexical_features(documents)
    assert features.loc[0, "net_tone"] > 0
    assert features.loc[1, "net_tone"] < 0
