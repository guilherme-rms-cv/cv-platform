import argparse
import json
from pathlib import Path

from app.main import app


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera ou verifica o OpenAPI do backend PDI.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="falha quando backend/openapi.json não corresponde ao app atual",
    )
    args = parser.parse_args()

    destino = Path(__file__).with_name("openapi.json")
    conteudo = json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n"

    if args.check:
        if not destino.exists():
            parser.error(f"arquivo OpenAPI ausente: {destino}")
        atual = destino.read_text(encoding="utf-8")
        if atual != conteudo:
            parser.error("backend/openapi.json está desatualizado; execute gerar_openapi.py")
        return

    destino.write_text(conteudo, encoding="utf-8")


if __name__ == "__main__":
    main()
