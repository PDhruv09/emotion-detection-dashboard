"""Talk to the platform's private model API (Phase 10).

MODEL_API_URL is only set on the server (http://model-api:8000). Anywhere else
(laptop, Streamlit Cloud) it is unset or unreachable, api_options() returns {}
and the dashboard falls back to its local .pth models.
"""
import os

import requests
import streamlit as st
import torch

API = os.environ.get("MODEL_API_URL", "").rstrip("/")


@st.cache_data(ttl=60, show_spinner=False)
def fetch_models() -> dict:
    if not API:
        return {}
    try:
        r = requests.get(f"{API}/models", timeout=3)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return {}


def _entry(alias: str, m: dict) -> dict:
    val, clean = m.get("val_acc"), m.get("test_acc_clean")
    return {
        "alias": alias, "version": m["version"],
        "caption": (f"Served by the model API · v{m['version']} · {m.get('run')}"
                    + (f" · val {float(val):.3f}" if val else "")
                    + (f" · clean test {float(clean):.3f}" if clean else "")),
        "clean_pct": float(clean) * 100 if clean else 0.0,
    }


def api_options(project: str, families: dict) -> dict:
    """Dropdown label -> alias info. Champion first, then the best of each family
    (families = {"cnn": "CNN", "mlp": "MLP"}); a family whose best IS the champion
    is folded into the champion's label instead of being listed twice."""
    info = fetch_models().get(project, {})
    champ = info.get("champion")
    if not champ:
        return {}
    champ_family = next((label for fam, label in families.items()
                         if info.get(f"best_{fam}", {}).get("version") == champ["version"]), None)
    name = f"Champion ({champ_family}, v{champ['version']})" if champ_family \
        else f"Champion (v{champ['version']})"
    options = {name: _entry("champion", champ)}
    for fam, label in families.items():
        m = info.get(f"best_{fam}")
        if m and m["version"] != champ["version"]:
            options[f"{label} (v{m['version']})"] = _entry(f"best_{fam}", m)
    return options


class ApiModel(torch.nn.Module):
    """Drop-in for a local model: takes the dashboard's normalized image batch and
    returns log-probabilities, so softmax/argmax code and the confusion-matrix and
    misclassified helpers work unchanged."""

    def __init__(self, project: str, alias: str, mean: float = 0.5, std: float = 0.5):
        super().__init__()
        self.project, self.alias, self.mean, self.std = project, alias, mean, std

    def forward(self, images):
        x = (images.detach().cpu().float() * self.std + self.mean).clamp(0, 1)
        if x.ndim == 4:
            x = x[:, 0]  # (N, 1, H, W) -> (N, H, W)
        probs = []
        for i in range(0, len(x), 256):
            r = requests.post(f"{API}/predict/{self.project}", timeout=60, json={
                "pixels": x[i:i + 256].numpy().round(4).tolist(), "alias": self.alias})
            r.raise_for_status()
            probs += [list(p["probs"].values()) for p in r.json()["predictions"]]
        return torch.log(torch.tensor(probs).clamp_min(1e-9))