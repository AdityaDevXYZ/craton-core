import torch
from validator import ConstitutionalValidator
from train import CratonTorchModel
from craton_server import app


def test_constitutional_validator():
    v = ConstitutionalValidator()
    safe, _ = v.validate("int add(int a, int b) { return a + b; }")
    assert safe
    unsafe, reason = v.validate("strcpy(buf, input);")
    assert not unsafe
    assert "Violation" in reason


def test_legacy_torch_model_forward():
    m = CratonTorchModel(vocab_size=128, d_model=32, n_heads=4, n_layers=2)
    x = torch.randint(0, 128, (2, 16))
    logits = m(x)
    assert logits.shape == (2, 16, 128)


def test_craton_server_api_routes():
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    data = r_status.get_json()
    assert data["parameters"] > 0
    assert len(data["pillars"]) == 8
    assert "laws_proven" in data

    r_verify = client.post("/api/chat", json={"message": "/verify (x + 2)^2 == x^2 + 4*x + 4"})
    assert r_verify.status_code == 200
    assert "Equivalent: True" in r_verify.get_json()["response"]

    r_steps = client.post(
        "/api/chat",
        json={"message": "/steps EVAL (3 + 4) * 2 || STEP 1: 7 * 2 -> ANS: 14 == 14"},
    )
    assert r_steps.status_code == 200
    assert "Step Reward: 1.0" in r_steps.get_json()["response"]

    r_conj = client.post("/api/chat", json={"message": "/conjecture 0 1 1 2"})
    assert r_conj.status_code == 200
    conj_text = r_conj.get_json()["response"]
    assert "COMMUTATIVE" in conj_text and "PROVEN" in conj_text

    r_challenge = client.post("/api/chat", json={"message": "/challenge custom_game 2"})
    assert r_challenge.status_code == 200
    assert "MATH WORLD CHALLENGE: custom_game" in r_challenge.get_json()["response"]

    r_evolve = client.post("/api/chat", json={"message": "/evolve 5"})
    assert r_evolve.status_code == 200
    assert "SELF-PLAY PULSE COMPLETE" in r_evolve.get_json()["response"]

    r_help = client.post("/api/chat", json={"message": "/help"})
    assert r_help.status_code == 200
    assert "/conjecture" in r_help.get_json()["response"] and "/steps" in r_help.get_json()["response"]
