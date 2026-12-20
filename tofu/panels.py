"""Only accept the frozen token sequences reconstructed from local TOFU files."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = json.loads((HERE / "digests.json").read_bytes())


def checked(key, blob):
    if hashlib.sha256(blob).hexdigest() != EXPECTED[key]:
        raise ValueError(f"Incorrect panel for tokenizer {key}")
    return blob


def read_panel(key):
    from runtime import TOFU
    return json.loads(checked(key, (TOFU / (key + ".json")).read_bytes()))
