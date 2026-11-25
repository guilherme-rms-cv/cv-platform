import json
from pathlib import Path

from app.main import app


def main() -> None:
    destino = Path(__file__).with_name("openapi.json")
    conteudo = json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n"
    destino.write_text(conteudo, encoding="utf-8")


if __name__ == "__main__":
    main()
