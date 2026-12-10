from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class CodigoErro(str, Enum):
    ARQUIVO_GRANDE_DEMAIS = "ARQUIVO_GRANDE_DEMAIS"
    TIPO_NAO_SUPORTADO = "TIPO_NAO_SUPORTADO"
    IMAGEM_PEQUENA_DEMAIS = "IMAGEM_PEQUENA_DEMAIS"
    PROPORCAO_INVALIDA = "PROPORCAO_INVALIDA"
    PIXELS_DEMAIS = "PIXELS_DEMAIS"
    VIDEO_LONGO_DEMAIS = "VIDEO_LONGO_DEMAIS"
    ENTRADA_FALTANDO = "ENTRADA_FALTANDO"
    PARAMETRO_INVALIDO = "PARAMETRO_INVALIDO"
    TECNICA_SO_TEORICA = "TECNICA_SO_TEORICA"
    PIPELINE_TAMANHO_INVALIDO = "PIPELINE_TAMANHO_INVALIDO"
    PIPELINE_TIPO_INCOMPATIVEL = "PIPELINE_TIPO_INCOMPATIVEL"
    PIPELINE_TECNICA_NAO_PERMITIDA = "PIPELINE_TECNICA_NAO_PERMITIDA"
    TECNICA_NAO_ENCONTRADA = "TECNICA_NAO_ENCONTRADA"
    TECNICA_INDISPONIVEL = "TECNICA_INDISPONIVEL"
    SERVIDOR_OCUPADO = "SERVIDOR_OCUPADO"
    TEMPO_ESGOTADO = "TEMPO_ESGOTADO"
    ERRO_INTERNO = "ERRO_INTERNO"


class Tipo(str, Enum):
    Imagem = "Imagem"
    Mascara = "Mascara"
    Caixas = "Caixas"
    Classes = "Classes"
    Keypoints = "Keypoints"
    Contornos = "Contornos"
    MapaDeProfundidade = "MapaDeProfundidade"
    NuvemDePontos = "NuvemDePontos"
    Mesh = "Mesh"
    Texto = "Texto"
    Video = "Video"
    Medidas = "Medidas"
    Visualizacao = "Visualizacao"


class Textos(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nome: str
    descricao: str


class TextosParametro(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nome: str
    ajuda: str
    opcoes: dict[str, str] | None = None


class TextosExemplo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    licenca: str
    credito: str


class Parametro(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tipo: Literal["int", "float", "enum", "bool", "regiao", "ponto"]
    padrao: Any
    textos: dict[str, TextosParametro]
    min: float | None = None
    max: float | None = None
    passo: float | None = None
    opcoes: list[int | float | str] | None = None


class Aba(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    ordem: int
    icone: str
    textos: dict[str, Textos]


class Limites(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_px: int = 200
    timeout_s: float = 30.0


class TextosNotacao(BaseModel):
    model_config = ConfigDict(extra="forbid")

    legenda: list[str]
    nota: str | None = None


class TextosFormula(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rotulo: str


class TextosSimbolo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    significado: str


class Formula(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latex: str
    textos: dict[str, TextosFormula]


class Simbolo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latex: str
    textos: dict[str, TextosSimbolo]


class Notacao(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latex: str
    textos: dict[str, TextosNotacao]
    formulas: list[Formula] | None = None
    simbolos: list[Simbolo] | None = None


class Referencia(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tipo: Literal["artigo", "livro"]
    titulo: str
    onde: str
    ano: int
    secao: str | None = None
    url: str | None = None
    autores: list[str] | None = None


class ManifestoPublico(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    aba: str
    familia: str
    textos: dict[str, Textos]
    no_pipeline: bool
    disponivel: bool = True
    executavel: bool = True
    ordem: int = 100
    entradas: dict[str, Tipo] = Field(default_factory=dict)
    saidas: list[Tipo] = Field(default_factory=list)
    parametros: dict[str, Parametro] = Field(default_factory=dict)
    exemplos: list[str] = Field(default_factory=list)
    notacao: Notacao | None = None
    referencias: list[Referencia] = Field(default_factory=list)
    etapas_internas: list[str] = Field(default_factory=list)
    textos_etapas: dict[str, dict[str, Textos]] = Field(default_factory=dict)
    limites: Limites = Field(default_factory=Limites)


class Exemplo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    abas: list[str]
    arquivos: dict[str, str]
    licenca: str
    credito: str
    textos: dict[str, TextosExemplo] | None = None


class InfoEntrada(BaseModel):
    original: tuple[int, int]
    usada: tuple[int, int]
    redimensionada: bool


class EtapaInterna(BaseModel):
    id: str
    textos: dict[str, Textos]
    imagem: str
    imagens: list[str] = Field(default_factory=list)
    medidas: dict[str, bool | int | float | None] = Field(default_factory=dict)


class Saidas(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Imagem: str | None = None
    Visualizacao: str | None = None
    Mascara: str | None = None
    Medidas: dict[str, bool | int | float | None] | None = None
    Contornos: list[list[tuple[float, float]]] | None = None


class Aviso(BaseModel):
    codigo: str


class RespostaExecucao(BaseModel):
    tecnica: str
    entradas: dict[str, InfoEntrada]
    saidas: Saidas
    codigo: str
    tempo_ms: int
    avisos: list[Aviso]
    etapas_internas: list[EtapaInterna] = Field(default_factory=list)


class Erro(BaseModel):
    codigo: CodigoErro | str = Field(description="Codigo de erro da fachada")
    detalhes: dict[str, Any]
