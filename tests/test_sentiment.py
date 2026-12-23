import pytest

from src.models.sentiment_analysis import analyze_sentiment
from src.utils.exceptions import InferenceError, ValidationError
from tests.conftest import FakePipeline


def test_output_format(sentiment_pipeline):
    result = analyze_sentiment("The house was empty.", model=sentiment_pipeline)

    assert set(result) == {"label", "confidence", "explanation", "scores"}
    assert result["label"] == "Negative"
    assert result["confidence"] == pytest.approx(0.7)
    assert result["explanation"]
    assert result["scores"] == pytest.approx({"Negative": 0.7, "Neutral": 0.2, "Positive": 0.1})


def test_long_text_is_truncated_by_the_tokenizer(sentiment_pipeline):
    analyze_sentiment("word " * 5_000, model=sentiment_pipeline)
    assert sentiment_pipeline.calls[0][1]["truncation"] is True


def test_generic_labels_are_translated():
    pipeline = FakePipeline(
        [[{"label": "LABEL_2", "score": 0.9}, {"label": "LABEL_0", "score": 0.1}]]
    )
    assert analyze_sentiment("What a day!", model=pipeline)["label"] == "Positive"


def test_low_confidence_is_mentioned():
    pipeline = FakePipeline(
        [[{"label": "positive", "score": 0.4}, {"label": "neutral", "score": 0.35}]]
    )
    assert "not very sure" in analyze_sentiment("Well, fine.", model=pipeline)["explanation"]


@pytest.mark.parametrize("text", ["", "   \n", None])
def test_empty_text_is_rejected(text, sentiment_pipeline):
    with pytest.raises(ValidationError):
        analyze_sentiment(text, model=sentiment_pipeline)
    assert not sentiment_pipeline.calls


def test_unknown_labels_raise_a_friendly_error():
    pipeline = FakePipeline([[{"label": "sarcastic", "score": 1.0}]])
    with pytest.raises(InferenceError):
        analyze_sentiment("Great. Just great.", model=pipeline)
