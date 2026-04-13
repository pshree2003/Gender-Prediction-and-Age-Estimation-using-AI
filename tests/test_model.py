import torch

from src.gender_age_ai.model import GenderAgeNet


def test_model_forward_shapes():
    model = GenderAgeNet(pretrained=False)
    inputs = torch.randn(2, 3, 224, 224)
    gender_logits, age_predictions = model(inputs)

    assert gender_logits.shape == (2,)
    assert age_predictions.shape == (2,)
