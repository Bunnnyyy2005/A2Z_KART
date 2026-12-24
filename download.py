"""Fetch the exact local model files used by training and speech recognition."""
from hashlib import file_digest
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj
from zipfile import ZipFile

BASE = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/"
FILES = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
}


def fetch(url, path, digest):
    if not path.exists():
        with urlopen(url, timeout=180) as source, path.open("wb") as target:
            copyfileobj(source, target)
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected file content: {path}")


if __name__ == "__main__":
    search = Path("models/search")
    search.mkdir(parents=True, exist_ok=True)
    for name, digest in {
        "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
        "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
        "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
        "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    }.items():
        fetch("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/" + name,
              search / name, digest)
    folder = Path("models/base")
    folder.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        fetch(BASE + name, folder / name, checksum)
    archive = Path("models/voice.zip")
    fetch("https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip", archive,
          "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498")
    with ZipFile(archive) as voice:
        voice.extractall("models")
