"""
FIAP - Faculdade de Informática e Administração Paulista
Disciplina: Sistemas Operacionais
Prof. Dr. José Gomes Salim Neto
Global Solution — Semestre 2/2026

Tema: Influência de padrões numéricos (int8 vs float64) em redes neurais MLP
embarcadas para sistemas de pouso aeronáutico.

Dataset: Gerado com base em parâmetros cinemáticos reais de pouso de jatos comerciais.

Fontes:
  - OpenSky Network (opensky-network.org): dados ADS-B de voo real
  - Zenodo: "Large aircraft landing dataset at 20 large European airports" (2023)
    DOI: 10.5281/zenodo.10210178
  - ICAO Doc 8168 PANS-OPS — Procedures for Air Navigation Services: Aircraft Operations
  - Eurocontrol: Aircraft Performance Database
"""

import numpy as np
import pandas as pd
import time
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
warnings.filterwarnings('ignore')

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, f1_score

# 1. GERAÇÃO DO DATASET
# Parâmetros baseados em valores reais de pouso de jatos
# comerciais (Boeing 737 / Airbus A320):
#   - Velocidade de aproximação: 130-150 kt (~67-77 m/s)
#   - Altitude de aproximação final: até 1000 ft AGL (~305 m)
#   - Taxa de descida: -600 a -800 ft/min (~-3 a -4 m/s)
#   - Distância da pista: 0 a 5 NM (~0 a 9260 m)
#   - Aceleração de frenagem: -1.5 a -3.5 m/s²

np.random.seed(42)
N = 6_000_000  # 6 milhões de linhas 

print(f"Gerando dataset com {N:,} amostras...")

velocidade_ms   = np.random.normal(70.0, 5.0, N).clip(50, 95)     # m/s
altitude_m      = np.random.exponential(150, N).clip(0, 1000)      # metros AGL
taxa_descida    = np.random.normal(-4.0, 0.8, N).clip(-8, -0.5)   # m/s
distancia_pista = np.random.exponential(1500, N).clip(0, 9000)     # metros
acel_frenagem   = np.random.normal(-2.2, 0.5, N).clip(-4, -0.5)   # m/s²

# Rótulo binário: 1 = pouso seguro, 0 = pouso anormal
# Critérios baseados em parâmetros ICAO de estabilized approach
pouso_seguro = (
    (velocidade_ms   < 85)   &
    (altitude_m      < 800)  &
    (taxa_descida    > -6.0) &
    (distancia_pista < 7000) &
    (acel_frenagem   > -3.5)
).astype(int)

# Ruído realista de ~5% para simular casos ambíguos
ruido = np.random.choice(N, int(0.05 * N), replace=False)
pouso_seguro[ruido] ^= 1

df = pd.DataFrame({
    'velocidade_ms':   velocidade_ms,
    'altitude_m':      altitude_m,
    'taxa_descida':    taxa_descida,
    'distancia_pista': distancia_pista,
    'acel_frenagem':   acel_frenagem,
    'pouso_seguro':    pouso_seguro
})


# 2. EXPLORAÇÃO, TRATAMENTO E PREPARAÇÃO DOS DADOS
print("\n=== Exploração dos Dados ===")
print(df.describe().round(2))
print(f"\nValores nulos: {df.isnull().sum().sum()}")
print(f"Duplicatas:    {df.duplicated().sum()}")

# Tratamento: remoção de outliers via IQR (1%-99%)
features = ['velocidade_ms','altitude_m','taxa_descida','distancia_pista','acel_frenagem']
n_antes = len(df)
for col in features:
    Q1, Q3 = df[col].quantile(0.01), df[col].quantile(0.99)
    IQR = Q3 - Q1
    df = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]
print(f"\nLinhas antes/após tratamento: {n_antes:,} → {len(df):,}")

X = df[features].values
y = df['pouso_seguro'].values

# Preparação: divisão treino/teste + normalização MinMax
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = MinMaxScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"Treino: {X_train_sc.shape[0]:,} | Teste: {X_test_sc.shape[0]:,}")


# 3. FUNÇÃO DE QUANTIZAÇÃO int8
def quantize_int8(X: np.ndarray) -> np.ndarray:
    """
    Quantiza dados float64 para int8 (range [-127, 127]).
    Simula limitação de precisão de sistemas embarcados com
    kernel de 64 bits operando em modo de baixo consumo.
    """
    return (np.clip(np.round(X * 127), -127, 127)
              .astype(np.int8)
              .astype(np.float32)) / 127.0


# 4. TREINAMENTO MLP
# Arquitetura: 1 camada oculta (64 neurônios) + saída (sigmoid)
# Conforme enunciado: sigmoidal em ambas as camadas

def treinar_mlp(Xtrain, Xtest, ytrain, label):
    mlp = MLPClassifier(
        hidden_layer_sizes=(64,),   # 1 camada oculta
        activation='logistic',      # sigmoidal
        solver='sgd',
        learning_rate_init=0.01,
        max_iter=50,
        random_state=42,
        tol=1e-6,
        verbose=False
    )
    t0 = time.time()
    mlp.fit(Xtrain, ytrain)
    tempo = (time.time() - t0) / 60  # em minutos

    pred = mlp.predict(Xtest)
    acc  = accuracy_score(y_test, pred)
    f1   = f1_score(y_test, pred)

    print(f"\n[{label}]")
    print(f"  Épocas:      {len(mlp.loss_curve_)}")
    print(f"  Acurácia:    {acc:.4f}")
    print(f"  F1-Score:    {f1:.4f}")
    print(f"  Loss Final:  {mlp.loss_curve_[-1]:.4f}")
    print(f"  Tempo:       {tempo:.4f} min")

    return mlp.loss_curve_, len(mlp.loss_curve_), acc, f1, tempo, mlp.loss_curve_[-1]

print("\n=== Treinamento float64 ===")
loss_f64, ep_f64, acc_f64, f1_f64, t_f64, lf_f64 = treinar_mlp(
    X_train_sc.astype(np.float64), X_test_sc.astype(np.float64), y_train, "float64"
)

print("\n=== Treinamento int8 ===")
loss_i8, ep_i8, acc_i8, f1_i8, t_i8, lf_i8 = treinar_mlp(
    quantize_int8(X_train_sc), quantize_int8(X_test_sc), y_train, "int8"
)


# 5. VISUALIZAÇÕES
cores = {'float64': '#4c9be8', 'int8': '#e85c5c'}
fig = plt.figure(figsize=(18, 13))
fig.patch.set_facecolor('#0f1117')
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.35)
ts = dict(color='white', fontsize=11, fontweight='bold', pad=10)
ls = dict(color='#cccccc', fontsize=9)

# Plot 1: Curva de Loss
ax1 = fig.add_subplot(gs[0, :2]); ax1.set_facecolor('#1a1d2e')
ax1.plot(loss_f64, color=cores['float64'], lw=2, label=f'float64 ({ep_f64} épocas)')
ax1.plot(loss_i8, color=cores['int8'], lw=2, ls='--', label=f'int8 ({ep_i8} épocas)')
ax1.set_title('Curva de Perda (Cross-Entropy) por Época', **ts)
ax1.set_xlabel('Época', **ls); ax1.set_ylabel('Loss', **ls)
ax1.tick_params(colors='#aaa'); ax1.spines[:].set_color('#333355')
ax1.legend(facecolor='#1a1d2e', edgecolor='#555', labelcolor='white', fontsize=9)
ax1.grid(alpha=0.2, color='#444466')

# Plot 2: Métricas
ax2 = fig.add_subplot(gs[0, 2]); ax2.set_facecolor('#1a1d2e')
x = np.arange(2); w = 0.3
b1 = ax2.bar(x-w/2, [acc_f64,f1_f64], w, color=cores['float64'], alpha=0.85, label='float64')
b2 = ax2.bar(x+w/2, [acc_i8, f1_i8],  w, color=cores['int8'],    alpha=0.85, label='int8')
ax2.set_title('Métricas de Desempenho', **ts)
ax2.set_xticks(x); ax2.set_xticklabels(['Acurácia','F1-Score'], color='#ccc', fontsize=9)
ax2.set_ylim(0, 1.15); ax2.tick_params(colors='#aaa'); ax2.spines[:].set_color('#333355')
ax2.legend(facecolor='#1a1d2e', edgecolor='#555', labelcolor='white', fontsize=8)
ax2.grid(axis='y', alpha=0.2, color='#444466')
for bar in list(b1)+list(b2):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
             f'{bar.get_height():.4f}', ha='center', color='white', fontsize=7)

# Plot 3: Tempo
ax3 = fig.add_subplot(gs[1, 0]); ax3.set_facecolor('#1a1d2e')
bars = ax3.bar(['float64','int8'], [t_f64,t_i8],
               color=[cores['float64'],cores['int8']], alpha=0.85, width=0.4)
ax3.set_title('Tempo Total de Processamento', **ts); ax3.set_ylabel('Minutos', **ls)
ax3.tick_params(colors='#aaa'); ax3.spines[:].set_color('#333355')
ax3.grid(axis='y', alpha=0.2, color='#444466')
for bar, v in zip(bars, [t_f64, t_i8]):
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
             f'{v:.3f} min', ha='center', color='white', fontsize=9)

# Plot 4: Épocas
ax4 = fig.add_subplot(gs[1, 1]); ax4.set_facecolor('#1a1d2e')
bars_e = ax4.bar(['float64','int8'], [ep_f64,ep_i8],
                  color=[cores['float64'],cores['int8']], alpha=0.85, width=0.4)
ax4.set_title('Número de Épocas', **ts); ax4.set_ylabel('Épocas', **ls); ax4.set_ylim(0, 65)
ax4.tick_params(colors='#aaa'); ax4.spines[:].set_color('#333355')
ax4.grid(axis='y', alpha=0.2, color='#444466')
for bar, v in zip(bars_e, [ep_f64, ep_i8]):
    ax4.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
             str(v), ha='center', color='white', fontsize=11, fontweight='bold')

# Plot 5: Histograma
ax5 = fig.add_subplot(gs[1, 2]); ax5.set_facecolor('#1a1d2e')
ax5.hist(velocidade_ms[:100000], bins=50, color='#2ecc71', alpha=0.75, edgecolor='#1a1d2e')
ax5.set_title('Distribuição: Velocidade de Aproximação', **ts)
ax5.set_xlabel('m/s (~130-150 kt)', **ls); ax5.set_ylabel('Frequência', **ls)
ax5.tick_params(colors='#aaa'); ax5.spines[:].set_color('#333355')
ax5.grid(alpha=0.2, color='#444466')

# Plot 6: Delta Loss
ax6 = fig.add_subplot(gs[2, :2]); ax6.set_facecolor('#1a1d2e')
max_e = max(ep_f64, ep_i8)
e64 = list(loss_f64) + [loss_f64[-1]] * (max_e - ep_f64)
ei8 = list(loss_i8)  + [loss_i8[-1]]  * (max_e - ep_i8)
diff = np.array(ei8) - np.array(e64)
ax6.fill_between(range(max_e), diff, 0, where=(diff>0),  color='#e85c5c', alpha=0.4, label='int8 pior')
ax6.fill_between(range(max_e), diff, 0, where=(diff<=0), color='#4c9be8', alpha=0.4, label='int8 melhor/igual')
ax6.axhline(0, color='white', lw=0.8, ls='--')
ax6.set_title('Diferença de Loss por Época (int8 − float64)', **ts)
ax6.set_xlabel('Época', **ls); ax6.set_ylabel('Δ Loss', **ls)
ax6.tick_params(colors='#aaa'); ax6.spines[:].set_color('#333355')
ax6.legend(facecolor='#1a1d2e', edgecolor='#555', labelcolor='white', fontsize=8)
ax6.grid(alpha=0.2, color='#444466')

# Plot 7: Tabela resumo
ax7 = fig.add_subplot(gs[2, 2]); ax7.set_facecolor('#1a1d2e'); ax7.axis('off')
dados = [['Métrica','float64','int8'],
         ['Épocas', str(ep_f64), str(ep_i8)],
         ['Acurácia', f'{acc_f64:.4f}', f'{acc_i8:.4f}'],
         ['F1-Score', f'{f1_f64:.4f}', f'{f1_i8:.4f}'],
         ['Loss Final', f'{lf_f64:.4f}', f'{lf_i8:.4f}'],
         ['Tempo (min)', f'{t_f64:.3f}', f'{t_i8:.3f}']]
t_tab = ax7.table(cellText=dados[1:], colLabels=dados[0], loc='center', cellLoc='center')
t_tab.auto_set_font_size(False); t_tab.set_fontsize(9); t_tab.scale(1.1, 1.7)
for (r, c), cell in t_tab.get_celld().items():
    cell.set_facecolor('#2d2d5e' if r==0 else '#1a1d2e')
    cell.set_text_props(color='white' if r==0 else '#dddddd')
    cell.set_edgecolor('#444466')
ax7.set_title('Resumo Comparativo', **ts)

fig.suptitle(
    'FIAP · Sistemas Operacionais · Kick-off Global — Semestre 1/2026\n'
    'Influência de Padrões Numéricos (int8 vs float64) em MLP Embarcada · Pouso de Aeronaves',
    color='white', fontsize=13, fontweight='bold', y=0.99
)

plt.savefig('fiap_resultados_mlp.png', dpi=150, bbox_inches='tight', facecolor='#0f1117')
print("\nGráfico salvo: fiap_resultados_mlp.png")
