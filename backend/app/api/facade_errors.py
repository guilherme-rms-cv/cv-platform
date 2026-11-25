from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.schemas.pdi_facade import CodigoErro


@dataclass(slots=True)
class FacadeAPIError(Exception):
    status_code: int
    codigo: CodigoErro
    detalhes: dict[str, Any]
