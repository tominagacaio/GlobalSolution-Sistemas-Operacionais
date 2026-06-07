# FIAP — Sistemas Operacionais · Global Solution 2026

**Disciplina:** Sistemas Operacionais  
**Professor:** Prof. José Gomes Salim Neto  
**Semestre:** 2/2026

---

## Tema

Influência de padrões numéricos distintos (**int8** vs **float64**), oriundos de sistemas operacionais preemptivos com kernel de 64 bits, na qualidade de processamentos iterativos embarcados — aplicado ao domínio aeronáutico de pouso de aeronaves.

---

## Estrutura do Repositório

```
├── fiap_kickoff_global.py   # Script principal (dataset + MLP + gráficos)
├── fiap_resultados_mlp.png  # Gráficos gerados
└── README.md
```

---

## Dataset

Dataset sintético gerado com base em parâmetros cinemáticos reais de pouso de jatos comerciais (6 milhões de amostras, 5 atributos):

| Atributo | Descrição | Unidade |
|---|---|---|
| `velocidade_ms` | Velocidade de aproximação | m/s |
| `altitude_m` | Altitude AGL na aproximação | m |
| `taxa_descida` | Taxa de descida vertical | m/s |
| `distancia_pista` | Distância ao threshold da pista | m |
| `acel_frenagem` | Aceleração de frenagem após toque | m/s² |

**Fontes:**
- OpenSky Network (opensky-network.org) — dados ADS-B
- Zenodo: *Large aircraft landing dataset at 20 large European airports* (2023) — DOI: 10.5281/zenodo.10210178
- ICAO Doc 8168 PANS-OPS

---

## Modelo

MLP (Multi-Layer Perceptron):
- 1 camada oculta (64 neurônios)
- 1 camada de saída
- Função de ativação: sigmoidal (logística) em ambas
- Solver: SGD | LR: 0.01 | Max épocas: 50

---

## Como Executar

```bash
pip install numpy pandas scikit-learn matplotlib
python fiap_kickoff_global.py
```

---

## Resultados

| Métrica | float64 | int8 |
|---|---|---|
| Épocas | 50 | 50 |
| Acurácia | 0.9274 | 0.9273 |
| F1-Score | 0.9623 | 0.9623 |
| Loss Final | 0.2479 | 0.2479 |
| Tempo (min) | ~0.91 | ~0.78 |
