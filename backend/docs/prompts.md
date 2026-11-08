# Prompts por Etapa (commits atômicos)

Estimativa recomendada: **16 prompts** para separar bem o backlog atual com commits pequenos e auditáveis.

> Convenção sugerida de commit: `type(scope): descrição`
>  
> Tipos mais usados aqui: `feat`, `refactor`, `test`, `docs`, `chore`.
>
> Não mencionar uso do copilot ou qualquer outra IA/LLM/Agente de código como co-autor nos commits.

---

## Prompt 01 — baseline de testes (sem mudar código)
**Commit alvo:** `chore(test): establish baseline for image-processing endpoints`

```text
Contexto: projeto FastAPI em backend/. 
Tarefa: rode os testes atuais de backend e registre o baseline sem alterar código funcional.
Passos:
1) Rodar `cd backend && python -m pytest -q`.
2) Reportar resultado.
3) Se passar, criar commit apenas com eventuais ajustes mínimos não funcionais de infra de teste (se necessário). Se não houver mudanças, não commitar.
Restrições:
- Não implementar features.
- Não refatorar código.
```

## Prompt 02 — constantes globais de validação
**Commit alvo:** `feat(image-processing): add global constraints constants`

```text
Implemente apenas a Tarefa 1 do backlog B1.
Criar `backend/app/services/image_processing/constraints.py` com:
- MIN_IMAGE_SIZE = 50
- MAX_IMAGE_SIZE = 200
- ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg"}
Não alterar endpoints ainda.
Adicionar teste unitário simples se necessário para garantir import/uso.
Rodar testes relevantes.
Commit atômico no final.
```

## Prompt 03 — exceções de domínio
**Commit alvo:** `feat(image-processing): add domain errors for upload and image validation`

```text
Implemente apenas a Tarefa 3 (estrutura inicial) do backlog B1:
- Criar `backend/app/services/image_processing/errors.py`
- Definir exceções:
  - InvalidImageError
  - UnsupportedContentTypeError
  - EmptyFileError
  - InvalidImageSizeError
Padronize mensagens:
- "Unsupported file type. Use PNG or JPEG/JPG."
- "Empty file uploaded"
- "Invalid or unsupported image file"
- "Image dimensions must be between 50x50 and 200x200 pixels"
Não mexer no router e nem nos filtros ainda.
Rodar testes.
Commit atômico.
```

## Prompt 04 — io_utils (decode/encode/size)
**Commit alvo:** `feat(image-processing): add shared image io and size validators`

```text
Implemente apenas a Tarefa 2 do backlog B1:
- Criar `backend/app/services/image_processing/io_utils.py` com:
  - decode_image(image_bytes: bytes) -> np.ndarray
  - encode_png(image: np.ndarray) -> bytes
  - validate_dimensions(image: np.ndarray, min_size: int = 50, max_size: int = 200) -> None
  - count_pixels(image: np.ndarray) -> int
Regras:
- decode_image deve lançar InvalidImageError para bytes inválidos.
- validate_dimensions deve lançar InvalidImageSizeError quando fora de 50..200.
Não refatorar filtros ainda.
Adicionar testes unitários diretos para io_utils.
Commit atômico.
```

## Prompt 05 — refactor filtros para utilitários compartilhados
**Commit alvo:** `refactor(image-processing): reuse shared io and dimension validation in filters`

```text
Implemente apenas a Tarefa 4 do backlog B1.
Refatore `backend/app/services/image_processing/filters.py` para usar:
- decode_image
- validate_dimensions
- encode_png
Manter comportamento atual dos algoritmos:
- grayscale
- gaussian blur
- sobel
- canny
Não alterar assinatura pública das funções.
Rodar testes existentes.
Commit atômico.
```

## Prompt 06 — padronização do upload no router
**Commit alvo:** `refactor(api): centralize upload validation flow for image-processing routes`

```text
Implemente apenas a Tarefa 5 do backlog B1.
Arquivo alvo: `backend/app/api/image_processing.py`.
Objetivo:
- Criar helper único para upload:
  - validar content-type com ALLOWED_CONTENT_TYPES
  - ler bytes
  - rejeitar vazio
- Mapear exceções de domínio para HTTP 400 com mensagens padronizadas.
Preservar validações específicas já existentes:
- gaussian: kernel ímpar > 1
- sobel: kernel ímpar e {1,3,5,7}
- canny: threshold1 < threshold2
Não mudar URLs/queries dos endpoints.
Commit atômico.
```

## Prompt 07 — testes globais parametrizados (tipo/arquivo/dimensão)
**Commit alvo:** `test(api): add global validation coverage for all image-processing endpoints`

```text
Implemente apenas a parte A e B da Tarefa 6 do backlog B1 em `backend/tests/test_image_processing.py` (ou novo arquivo de testes):
A) Parametrizados para 4 endpoints:
- rejeita content-type inválido
- rejeita arquivo vazio
- rejeita bytes inválidos com content-type de imagem
B) Dimensão global:
- rejeita < 50x50 (ex. 49x50)
- rejeita > 200x200 (ex. 201x200)
- aceita 50x50
- aceita 200x200
Atualize helper `_build_test_png(width, height)`.
Commit atômico.
```

## Prompt 08 — testes de regras específicas de parâmetros
**Commit alvo:** `test(api): keep specific parameter validation coverage for gaussian sobel and canny`

```text
Implemente apenas a parte C da Tarefa 6 do backlog B1:
- gaussian rejeita kernel par
- sobel rejeita kernel fora do conjunto permitido
- canny rejeita threshold1 >= threshold2
Garanta que mensagens de erro esperadas sejam assertadas.
Rodar `cd backend && python -m pytest -q`.
Commit atômico.
```

## Prompt 09 — documentação B1
**Commit alvo:** `docs(readme): document global image size constraints for processing endpoints`

```text
Implemente apenas a Tarefa 7 do backlog B1.
Atualize `README.md` para informar que TODOS endpoints de image-processing aceitam imagens entre 50x50 e 200x200.
Não alterar conteúdo não relacionado.
Commit atômico.
```

## Prompt 10 — fechamento de B1 (checagem final)
**Commit alvo:** `chore(image-processing): finalize B1 acceptance checklist`

```text
Faça uma revisão final do B1:
1) Rode `cd backend && python -m pytest -q`.
2) Verifique se contratos dos 4 endpoints não mudaram.
3) Atualize `backend/docs/backlog.md` marcando checkboxes concluídos do B1.
Commit apenas de checklist/documentação (sem código funcional).
```

---

## Próximos prompts (uma aba por commit macro)

## Prompt 11 — Aba 1 Fundamentos
**Commit alvo:** `feat(fundamentals): add metadata and kernel-window endpoints`

```text
Implemente Aba 1 (backend):
- endpoint metadata (width, height, channels, total_pixels)
- endpoint kernel-window (kernel_size 3|4|5, x, y, mode)
- testes de borda
Manter padrão de validação global do B1.
Commit atômico.
```

## Prompt 12 — Aba 2 Canais
**Commit alvo:** `feat(channels): add color space conversions and channel extraction`

```text
Implemente Aba 2 (backend):
- conversões RGB->Gray/HSV/HSL/HSI/YCbCr/CMYK
- extração de canais
- testes de shape/faixa e erros de channel_id
Commit atômico.
```

## Prompt 13 — Aba 3 Filtros
**Commit alvo:** `feat(filters): add linear nonlinear and specialized filters phase 1`

```text
Implemente Aba 3 (backend):
- filtros lineares + não lineares + especializados fase 1
- validações consistentes de kernel/params
- testes parametrizados por filtro
Commit atômico no padrão conventional commits.
```

## Prompt 14 — Aba 4 Binarização
**Commit alvo:** `feat(thresholding): add global automatic and adaptive binarization methods`

```text
Implemente Aba 4 (backend):
- threshold global variants
- Otsu/Triangle
- adaptativos iniciais
- testes para garantir saída binária quando aplicável
Commit atômico no padrão conventional commits.
```

### PAREI AQUI (PROMPT 14) ###

## Prompt 15a.1 — Aba 5 Histograma (análise)
**Commit alvo:** `feat(histogram): add histogram analysis endpoints`

```text
Implemente Aba 5 (backend) — parte de análise — em um commit atômico:
- Endpoints de histograma: intensidade, RGB, por canal, normalizado, acumulado, HSV e 2D.
- Retorno em JSON (bins + contagens), com shape consistente por tipo.
- Testes:
  - soma/coerência das contagens,
  - normalização (faixa esperada),
  - acumulado monotônico.
- Atualizar docs mínimo necessário para endpoints de análise.
Commit atômico no padrão conventional commits.
```

## Prompt 15a.2 — Aba 5 Histograma (transformações)
**Commit alvo:** `feat(histogram): add histogram transformation endpoints`

```text
Implemente Aba 5 (backend) — parte de transformação — em um commit atômico:
- Endpoints de transformação: equalização, CLAHE, histogram stretching, contrast stretching, gamma, log e power-law.
- Retorno em image/png.
- Testes:
  - smoke tests das transformações,
  - validação de parâmetros,
  - shape/faixa da imagem de saída.
- Atualizar docs mínimo necessário para endpoints de transformação.
Commit atômico no padrão conventional commits.
```

## Prompt 15b.1 — Aba 6 Morfologia (fundamentais)
**Commit alvo:** `feat(morphology): add fundamental morphology operations`

```text
Implemente Aba 6 (backend) — parte fundamental — em um commit atômico:
- Operações: erosão, dilatação, abertura, fechamento.
- Validações consistentes de kernel/shape.
- Testes:
  - parametrizados por operação,
  - validação de saída image/png,
  - cenários de parâmetro inválido.
- Atualizar docs mínimo necessário para endpoints fundamentais.
Commit atômico no padrão conventional commits.
```

## Prompt 15b.2 — Aba 6 Morfologia (avançadas fase 1)
**Commit alvo:** `feat(morphology): add advanced morphology phase-1 operations`

```text
Implemente Aba 6 (backend) — parte avançada fase 1 — em um commit atômico:
- Operações: morphological gradient, top-hat, black-hat.
- Reaproveitar validações de kernel/shape já existentes para evitar duplicação.
- Testes:
  - parametrizados por operação,
  - validação de saída image/png,
  - cenários de parâmetro inválido.
- Atualizar docs mínimo necessário para endpoints avançados.
Commit atômico no padrão conventional commits.
```

## Prompt 15c.1 — Aba 8 Bordas (operadores clássicos)
**Commit alvo:** `feat(edges): add classical edge detection methods`

```text
Implemente Aba 8 (backend) — parte clássica — em um commit atômico:
- Operadores: roberts, prewitt, sobel, scharr, laplacian.
- Reaproveitar implementações existentes quando possível para evitar duplicação.
- Testes:
  - parametrizados por método,
  - validações de parâmetros,
  - saída image/png e shape consistente.
- Atualizar docs mínimo necessário para endpoints clássicos.
Commit atômico no padrão conventional commits.
```

## Prompt 15c.2 — Aba 8 Bordas (algoritmos avançados)
**Commit alvo:** `feat(edges): add advanced edge detection algorithms`

```text
Implemente Aba 8 (backend) — parte avançada — em um commit atômico:
- Algoritmos: canny, log, dog, zero_crossing.
- Reaproveitar implementações existentes quando possível para evitar duplicação.
- Testes:
  - parametrizados por método,
  - validações de parâmetros,
  - saída image/png e shape consistente.
- Atualizar docs mínimo necessário para endpoints avançados.
Commit atômico no padrão conventional commits.
```

## Prompt 15d.1 — Aba 9 Contornos (detecção)
**Commit alvo:** `feat(contours): add contour detection endpoints`

```text
Implemente Aba 9 (backend) — parte de detecção — em um commit atômico:
- Detecção: contours, external, internal, hierarchical.
- Retorno principal em JSON estruturado (incluindo hierarchy quando aplicável).
- Testes:
  - cenários sintéticos para validar detecção básica,
  - cobertura de formatos de retorno,
  - erros de parâmetros inválidos.
- Atualizar docs mínimo necessário para endpoints de detecção.
Commit atômico no padrão conventional commits.
```

## Prompt 15d.2 — Aba 9 Contornos (aproximação)
**Commit alvo:** `feat(contours): add contour approximation methods`

```text
Implemente Aba 9 (backend) — parte de aproximação — em um commit atômico:
- Aproximação: Douglas-Peucker / polygon approximation.
- Parâmetros de aproximação (ex.: epsilon) com validações consistentes.
- Retorno em JSON estruturado preservando relação com o contorno de origem.
- Testes:
  - casos de aproximação com diferentes tolerâncias,
  - validação de parâmetros inválidos,
  - consistência do formato de saída.
- Atualizar docs mínimo necessário para endpoints de aproximação.
Commit atômico no padrão conventional commits.
```

## Prompt 15d.3 — Aba 9 Contornos (métricas)
**Commit alvo:** `feat(contours): add shape metrics for detected contours`

```text
Implemente Aba 9 (backend) — parte de métricas — em um commit atômico:
- Métricas: área, perímetro, centróide, bounding box, rotated bounding box, convex hull, solidity, extent, aspect ratio, circularity (e demais previstas).
- Retorno principal em JSON estruturado.
- Testes:
  - cenários sintéticos para validar métricas básicas,
  - cobertura de formatos de retorno,
  - erros de parâmetros inválidos.
- Atualizar docs mínimo necessário para endpoints de métricas.
Commit atômico no padrão conventional commits.
```

## Prompt 16.1 — Aba 10 Segmentação (threshold family)
**Commit alvo:** `feat(segmentation): add threshold-family segmentation methods`

```text
Implemente Aba 10 (backend) — bloco threshold family — em um commit atômico:
- Métodos baseados em threshold para segmentação (global e variações da família já prevista no escopo).
- Reaproveitar implementações existentes quando possível para evitar duplicação.
- Testes:
  - sanidade de saída,
  - validação de parâmetros,
  - shape/faixa consistente.
- Atualizar docs mínimo necessário para endpoints deste bloco.
Commit atômico no padrão conventional commits.
```

******************

### PAREI AQUI ###

******************

## Prompt 16.2 — Aba 10 Segmentação (watershed)
**Commit alvo:** `feat(segmentation): add watershed segmentation method`

```text
Implemente Aba 10 (backend) — método watershed — em um commit atômico:
- Endpoint de segmentação watershed com parâmetros mínimos e validações consistentes.
- Testes:
  - sanidade da saída,
  - parâmetros inválidos,
  - consistência do formato de retorno.
- Atualizar docs mínimo necessário para endpoint watershed.
Commit atômico no padrão conventional commits.
```

## Prompt 16.3 — Aba 10 Segmentação (kmeans)
**Commit alvo:** `feat(segmentation): add kmeans segmentation method`

```text
Implemente Aba 10 (backend) — método kmeans — em um commit atômico:
- Endpoint de segmentação por kmeans.
- Validações de parâmetros (ex.: número de clusters, iterações, critérios relevantes).
- Testes:
  - sanidade da saída segmentada,
  - parâmetros inválidos,
  - consistência de shape/faixa.
- Atualizar docs mínimo necessário para endpoint kmeans.
Commit atômico no padrão conventional commits.
```

## Prompt 16.4 — Aba 10 Segmentação (grabcut)
**Commit alvo:** `feat(segmentation): add grabcut segmentation method`

```text
Implemente Aba 10 (backend) — método grabcut — em um commit atômico:
- Endpoint de segmentação por grabcut (com parâmetros mínimos necessários).
- Validações consistentes de entrada/parâmetros.
- Testes:
  - sanidade da saída,
  - parâmetros inválidos,
  - consistência de formato.
- Se precisar nova dependência, atualizar requirements e justificar no commit/descrição.
- Atualizar docs mínimo necessário para endpoint grabcut.
Commit atômico no padrão conventional commits.
```

## Prompt 17 — Aba 7 Transformações geométricas
**Commit alvo:** `feat(geometric-transformations): add geometric transform methods`

```text
Implemente Aba 7 (backend) — transformações geométricas — em um commit atômico:
- Endpoint(s) de transformações geométricas com parâmetros mínimos e validações consistentes.
- Incluir operações principais: translação, rotação, escala, reflexão, shear e transformações affine/perspective.
- Suportar interpolação configurável quando pertinente: nearest, bilinear, bicubic e lanczos.
- Reaproveitar utilitários de validação e I/O já existentes para evitar duplicação.
- Testes:
  - sanidade da saída transformada,
  - parâmetros inválidos,
  - consistência de shape/faixa,
  - casos de borda relevantes (coordenadas fora da imagem, transformações degeneradas, interpolação inválida).
- Atualizar docs mínimo necessário para endpoints de transformações geométricas.
Commit atômico no padrão conventional commits.
```

## Prompt 18.1 — Aba 10 Segmentação (snakes / active contour)
**Commit alvo:** `feat(segmentation): add snakes active-contour segmentation method`

```text
Implemente Aba 10 (backend) — segmentação avançada com snakes (active contour) — em um commit atômico:
- Endpoint de segmentação por snakes com parâmetros mínimos necessários e validações consistentes.
- Definir contrato claro para inicialização da curva (automática e/ou guiada por parâmetros de contorno inicial).
- Validar parâmetros relevantes (iterações, suavização, pesos/termos, passo de evolução).
- Testes:
  - sanidade da saída segmentada,
  - parâmetros inválidos,
  - consistência de formato (shape/faixa/tipo de retorno).
- Se exigir nova dependência, atualizar requirements e justificar no commit/descrição.
- Atualizar docs mínimo necessário para endpoint snakes.
Commit atômico no padrão conventional commits.
```

## Prompt 18.2 — Aba 10 Segmentação (level set)
**Commit alvo:** `feat(segmentation): add level-set segmentation method`

```text
Implemente Aba 10 (backend) — segmentação avançada com level set — em um commit atômico:
- Endpoint de segmentação por level set com parâmetros mínimos necessários e validações consistentes.
- Definir estratégia de inicialização da função level set e critério de parada (iterações/convergência).
- Validar parâmetros relevantes (iterações, step/curvature/smoothing, parâmetros de energia quando aplicável).
- Testes:
  - sanidade da saída segmentada,
  - parâmetros inválidos,
  - consistência de formato (shape/faixa/tipo de retorno),
  - caso simples sintético para verificar estabilidade do contorno.
- Se exigir nova dependência, atualizar requirements e justificar no commit/descrição.
- Atualizar docs mínimo necessário para endpoint level set.
Commit atômico no padrão conventional commits.
```

## Prompt 18.3 — Aba 10 Segmentação avançada (integração e fechamento da fase 2)
**Commit alvo:** `chore(segmentation): finalize advanced segmentation phase 2 docs and backlog`

```text
Finalize Aba 10 (backend) — fase 2 avançada — em um commit atômico:
- Garantir consistência de contrato entre endpoints avançados (snakes/level set): formato de saída, status codes e mensagens de erro.
- Consolidar testes de regressão/sanidade dos métodos avançados.
- Atualizar README e documentação mínima dos endpoints avançados.
- Marcar no backlog os itens concluídos da Aba 10 fase 2 e DoD correspondente.
Commit atômico no padrão conventional commits.
```

## Prompt 19 — Refatoração de rotas de borda (remover endpoint canny dedicado)
**Commit alvo:** `refactor(edges): remove dedicated canny endpoint and keep advanced route only`

```text
Refatore o backend de bordas em um commit atômico:
- Remover o endpoint dedicado `POST /api/v1/image-processing/edges/canny`.
- Manter Canny apenas via `POST /api/v1/image-processing/edges/advanced?method=canny`.
- Garantir consistência de validações e mensagens de erro no fluxo avançado para o método canny.
- Atualizar testes:
  - remover/ajustar cenários que dependem do endpoint dedicado,
  - garantir cobertura de canny no endpoint avançado (sanidade + parâmetros inválidos).
- Atualizar README/documentação mínima refletindo a remoção do endpoint dedicado.
Commit atômico no padrão conventional commits.
```

## Prompt 20 — Refatoração de rotas de borda (remover endpoint sobel dedicado)
**Commit alvo:** `refactor(edges): remove dedicated sobel endpoint and keep classical route only`

```text
Refatore o backend de bordas em um commit atômico:
- Remover o endpoint dedicado `POST /api/v1/image-processing/edges/sobel`.
- Manter Sobel apenas via `POST /api/v1/image-processing/edges/classical?method=sobel`.
- Garantir consistência de validações e mensagens de erro no fluxo clássico para o método sobel.
- Atualizar testes:
  - remover/ajustar cenários que dependem do endpoint dedicado,
  - garantir cobertura de sobel no endpoint clássico (sanidade + parâmetros inválidos).
- Atualizar README/documentação mínima refletindo a remoção do endpoint dedicado.
Commit atômico no padrão conventional commits.
```

## Prompt 21 — Refatoração de rota de blur (remover endpoint gaussian dedicado)
**Commit alvo:** `refactor(filters): remove dedicated gaussian blur endpoint and keep filters route only`

```text
Refatore o backend de filtros em um commit atômico:
- Remover o endpoint dedicado `POST /api/v1/image-processing/blur/gaussian`.
- Manter Gaussian apenas via `POST /api/v1/image-processing/filters/apply?filter_id=gaussian`.
- Garantir consistência de validações e mensagens de erro no fluxo de filtros para `filter_id=gaussian`.
- Atualizar testes:
  - remover/ajustar cenários que dependem do endpoint dedicado,
  - garantir cobertura de gaussian no endpoint de filtros (sanidade + parâmetros inválidos).
- Atualizar README/documentação mínima refletindo a remoção do endpoint dedicado.
Commit atômico no padrão conventional commits.
```

## Prompt 22 — Refatoração de rota de grayscale (remover endpoint dedicado)
**Commit alvo:** `refactor(channels): remove dedicated grayscale endpoint and keep channels convert route only`

```text
Refatore o backend de canais em um commit atômico:
- Remover o endpoint dedicado `POST /api/v1/image-processing/grayscale`.
- Manter grayscale apenas via `POST /api/v1/image-processing/channels/convert?target=gray` (ou `grayscale`).
- Garantir consistência de validações e mensagens de erro no fluxo de conversão de canais.
- Atualizar testes:
  - remover/ajustar cenários que dependem do endpoint dedicado,
  - garantir cobertura de grayscale no endpoint de conversão (sanidade + parâmetros inválidos).
- Atualizar README/documentação mínima refletindo a remoção do endpoint dedicado.
Commit atômico no padrão conventional commits.
```

---

## Ordem prática recomendada
1. Prompts 01–10 (fechar B1 completo).
2. Prompt 11 (Fundamentos).
3. Prompt 12 (Canais).
4. Prompt 13 (Filtros).
5. Prompt 14 (Binarização).
6. Prompt 15a.1 (Histograma — análise).
7. Prompt 15a.2 (Histograma — transformações).
8. Prompt 15b.1 (Morfologia — fundamentais).
9. Prompt 15b.2 (Morfologia — avançadas fase 1).
10. Prompt 15c.1 (Bordas — clássicos).
11. Prompt 15c.2 (Bordas — avançados).
12. Prompt 15d.1 (Contornos — detecção).
13. Prompt 15d.2 (Contornos — aproximação).
14. Prompt 15d.3 (Contornos — métricas).
15. Prompt 16.1 (Segmentação — threshold family).
16. Prompt 16.2 (Segmentação — watershed).
17. Prompt 16.3 (Segmentação — kmeans).
18. Prompt 16.4 (Segmentação — grabcut).
19. Prompt 17 (Transformações geométricas).
20. Prompt 18.1 (Segmentação avançada — snakes).
21. Prompt 18.2 (Segmentação avançada — level set).
22. Prompt 18.3 (Segmentação avançada — fechamento fase 2).
23. Prompt 19 (Refatoração de bordas — remoção do endpoint canny dedicado).
24. Prompt 20 (Refatoração de bordas — remoção do endpoint sobel dedicado).
25. Prompt 21 (Refatoração de filtros — remoção do endpoint gaussian dedicado).
26. Prompt 22 (Refatoração de canais — remoção do endpoint grayscale dedicado).
