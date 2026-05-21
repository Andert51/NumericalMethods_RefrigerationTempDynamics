# Refrigeration Analysis

Analisis numerico de un sistema de refrigeracion con identificacion de un modelo discreto, calculo de autovalores y comparacion de metodos (QR y Leverrier-Faddeev).

## Requisitos

- Python 3.10+ (recomendado)
- Dependencias en requirements.txt

## Instalacion

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Uso

Ejecuta el pipeline principal y genera las salidas en output/:

```bash
python refrigeration_analysis.py
```

Alternativas equivalentes:

```bash
python src\main.py
```

## Salidas

- output/eigenvalues_complex_plane.png
- output/time_series_comparison.png
- output/articulo_divulgacion.md

## Estructura

- src/: codigo fuente modular
- output/: resultados y figuras generadas
- requirements.txt: dependencias
