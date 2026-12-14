from src.config import ID2LABEL, LABEL2ID, TRANSFORMERS
from src.inference import entities_from_predictions, render_highlighted_text


def test_label_map_is_bijective():
    assert len(LABEL2ID) == 5
    assert all(ID2LABEL[v] == k for k, v in LABEL2ID.items())


def test_entity_reconstruction():
    preds = [
        {"word_index": 0, "word": "Aspirin", "label": "B-Chemical", "confidence": .9},
        {"word_index": 1, "word": "reduced", "label": "O", "confidence": .9},
        {"word_index": 2, "word": "fever", "label": "B-Disease", "confidence": .8},
    ]
    entities = entities_from_predictions(preds)
    assert [e["text"] for e in entities] == ["Aspirin", "fever"]
    assert [e["type"] for e in entities] == ["Chemical", "Disease"]


def test_html_escaping_and_highlight():
    text = "Aspirin treats fever <script>"
    entities = [{"start": 0, "end": 1, "type": "Chemical"}]
    rendered = render_highlighted_text(text, entities)
    assert "<script>" not in rendered
    assert "Aspirin" in rendered
    assert "Chemical" in rendered


def test_transformer_checkpoint_registry():
    assert set(TRANSFORMERS) == {"BERT", "BioBERT", "PubMedBERT"}
