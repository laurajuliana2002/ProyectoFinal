"""
gr4j_pinn_lstm.py
=================
PINN-LSTM para calibración de GR4J por diferenciación automática.

Arquitectura
------------
La LSTM recibe la serie [P, ETP] y predice en cada paso t:
    - Q_pred(t)  : caudal simulado (mm/d)
    - S_pred(t)  : almacenamiento de producción (mm)
    - R_pred(t)  : almacenamiento de enrutamiento (mm)

Los parámetros GR4J (X1–X4) son pesos entrenables del modelo.

Función de pérdida
------------------
    L = λ_data · MSE(Q_obs, Q_pred)          ← ajuste al caudal observado
      + λ_S    · MSE_física(balance S)        ← ecuación de producción
      + λ_R    · MSE_física(balance R)        ← ecuación de enrutamiento
      + λ_Q    · MSE_física(Q_gr4j, Q_pred)  ← consistencia con caudal GR4J

GR4J NO se evalúa explícitamente en el forward pass.
Las ecuaciones físicas solo aparecen en la función de pérdida,
lo que permite diferenciación automática pura (PyTorch autograd).

Uso
---
    python gr4j_pinn_lstm.py --data-dir Datos_v2.csv --n-epoch 500
"""

from __future__ import absolute_import

import argparse
import datetime as dt
import json
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from evaluation import evaluate

import random

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ─────────────────────────────────────────────────────────────────────────────
# Argumentos de línea de comandos
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="GR4J PINN-LSTM — calibración por AD")
parser.add_argument('--data-dir',   type=str,   default='Datos.csv')
parser.add_argument('--run-dir',    type=str,   default='results/pinn_lstm')
parser.add_argument('--n-epoch',    type=int,   default=500)
parser.add_argument('--lr',         type=float, default=1e-3)
parser.add_argument('--lstm-dim',   type=int,   default=64)
parser.add_argument('--n-layers',   type=int,   default=2)
parser.add_argument('--dropout',    type=float, default=0.1)
parser.add_argument('--batch-size', type=int,   default=32)
parser.add_argument('--seq-len',    type=int,   default=365)
parser.add_argument('--train-frac', type=float, default=0.7)
parser.add_argument('--warmup',     type=int,   default=30,
                    help='Épocas de warm-up antes de activar términos físicos')
parser.add_argument('--lambda-data',  type=float, default=1.0)
parser.add_argument('--lambda-s',     type=float, default=0.1)
parser.add_argument('--lambda-r',     type=float, default=0.1)
parser.add_argument('--lambda-q',     type=float, default=0.1)
parser.add_argument('--patience',     type=int,   default=80)
parser.add_argument('--min-delta',    type=float, default=1e-4,
                    dest='min_delta',
                    help='Mejora mínima en val_loss_data para resetear patience')
parser.add_argument('--sep',          type=str,   default=';')
parser.add_argument('--date-col',     type=str,   default='Date')
parser.add_argument('--seed',         type=int,   default=42)


# ─────────────────────────────────────────────────────────────────────────────
# Parámetros GR4J — contenedor entrenable
# ─────────────────────────────────────────────────────────────────────────────
class GR4JParams(nn.Module):
    """
    X1–X4 como nn.Parameter, parametrizados con sigmoid para respetar
    los rangos físicos sin proyección explícita.

    Rangos usados:
        X1 ∈ (100,  3000)  mm   almacenamiento de producción
        X2 ∈ (-20,    20)  mm/d intercambio subterráneo
        X3 ∈ (20,    600)  mm   almacenamiento de enrutamiento
        X4 ∈ (1,      10)  d    tiempo base del hidrograma unitario
    """

    BOUNDS = {
        'X1': (100.0,  1200.0),
        'X2': (-5.0,    20.0),
        'X3': (20.0,    300.0),
        'X4': (0.5,      4.0),
    }

    def __init__(self, x_init=None):
        super().__init__()
        if x_init is None:
            x_init = [500.0, 0.0, 100.0, 2.0]  # valores iniciales conservadores

        raw = [self._to_raw(x_init[i], k)
               for i, k in enumerate(['X1', 'X2', 'X3', 'X4'])]
        self.raw = nn.Parameter(torch.tensor(raw, dtype=torch.float32))

    @staticmethod
    def _sigmoid_scale(raw, lo, hi):
        return lo + (hi - lo) * torch.sigmoid(raw)

    def _to_raw(self, value, key):
        lo, hi = self.BOUNDS[key]
        value = float(np.clip(value, lo + 1e-4, hi - 1e-4))
        z = (value - lo) / (hi - lo)
        return float(math.log(z / (1.0 - z)))  # logit

    def forward(self):
        """Devuelve (X1, X2, X3, X4) en escala física."""
        X1 = self._sigmoid_scale(self.raw[0], *self.BOUNDS['X1'])
        X2 = self._sigmoid_scale(self.raw[1], *self.BOUNDS['X2'])
        X3 = self._sigmoid_scale(self.raw[2], *self.BOUNDS['X3'])
        X4 = self._sigmoid_scale(self.raw[3], *self.BOUNDS['X4'])
        return X1, X2, X3, X4


# ─────────────────────────────────────────────────────────────────────────────
# Hidrogramas unitarios diferenciables (GR4J)
# ─────────────────────────────────────────────────────────────────────────────
def _sh1(t, X4):
    """S-hidrograma 1. t: tensor escalar o 1-D."""
    return torch.where(
        t <= 0,
        torch.zeros_like(t),
        torch.where(
            t < X4,
            torch.pow(torch.clamp(t / X4, min=0.0), 2.5),
            torch.ones_like(t)
        )
    )


def _sh2(t, X4):
    """S-hidrograma 2 — base clampeada para evitar pow(negativo)."""
    safe_mid  = torch.clamp(t / X4, min=0.0)
    safe_tail = torch.clamp(2.0 - t / X4, min=0.0)
    return torch.where(
        t <= 0,
        torch.zeros_like(t),
        torch.where(
            t < X4,
            0.5 * torch.pow(safe_mid, 2.5),
            torch.where(
                t < 2.0 * X4,
                1.0 - 0.5 * torch.pow(safe_tail, 2.5),
                torch.ones_like(t)
            )
        )
    )


def unit_hydrographs(X4, max_lag=21):
    """
    Devuelve (uh1, uh2) normalizados.
    max_lag=21 para cubrir 2*X4 cuando X4→10.
    """
    k  = torch.arange(1, max_lag + 1, dtype=torch.float32)
    k0 = k - 1.0
    uh1 = (_sh1(k, X4) - _sh1(k0, X4)).clamp(min=0.0)
    uh2 = (_sh2(k, X4) - _sh2(k0, X4)).clamp(min=0.0)
    uh1 = uh1 / (uh1.sum() + 1e-6)
    uh2 = uh2 / (uh2.sum() + 1e-6)
    return uh1, uh2


def causal_conv(x, weights):
    """
    Convolución causal 1-D.
    x       : (batch, seq)
    weights : (max_lag,)
    """
    out = torch.zeros_like(x)
    for lag, w in enumerate(weights):
        if lag == 0:
            out = out + w * x
        else:
            out[:, lag:] = out[:, lag:] + w * x[:, :-lag]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Red LSTM
# ─────────────────────────────────────────────────────────────────────────────
class HydroLSTM(nn.Module):
    """
    LSTM que predice [Q, S, R] a partir de [P, ETP].

    El bias de la capa de salida se inicializa para que softplus(bias)
    arranque cerca de los valores medios observados, evitando pérdidas
    explosivas al inicio del entrenamiento.
    """

    def __init__(self, input_dim=2, lstm_dim=64, n_layers=2,
                 dropout=0.1, output_bias=None):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, lstm_dim, n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0
        )
        self.fc = nn.Linear(lstm_dim, 3)   # → [Q, S, R]
        self.act = nn.Softplus()

        # Inicialización del bias: softplus(b) ≈ media_observada
        if output_bias is not None:
            def _sp_inv(y):
                y = max(float(y), 1e-3)
                if y > 10.0:
                    return y           # softplus(b) ≈ b para b >> 0
                return float(math.log(math.exp(y) - 1.0 + 1e-6))

            with torch.no_grad():
                self.fc.bias.copy_(
                    torch.tensor([_sp_inv(v) for v in output_bias],
                                 dtype=torch.float32)
                )

        self._init_lstm_weights()

    def _init_lstm_weights(self):
        for name, p in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(p)
            elif 'bias' in name:
                nn.init.zeros_(p)

    def forward(self, x):
        """
        x : (batch, seq_len, 2)  → [P, ETP] normalizado
        returns : (batch, seq_len, 3)  → [Q, S, R] en unidades físicas
                  (la desnormalización la hace GR4JPINNModel)
        """
        h0 = torch.zeros(self.lstm.num_layers, x.size(0),
                         self.lstm.hidden_size, device=x.device)
        c0 = torch.zeros_like(h0)
        out, _ = self.lstm(x, (h0, c0))
        return self.act(self.fc(out))   # siempre positivo


# ─────────────────────────────────────────────────────────────────────────────
# Modelo completo: LSTM + parámetros GR4J
# ─────────────────────────────────────────────────────────────────────────────
class GR4JPINNModel(nn.Module):
    """
    Modelo PINN-LSTM para GR4J.

    forward(P_norm, ETP_norm) → (Q_pred, S_pred, R_pred)
        - P_norm, ETP_norm : tensores (batch, seq_len) normalizados
        - salidas en unidades físicas (mm/d, mm, mm)
    """

    def __init__(self, lstm_dim=64, n_layers=2, dropout=0.1,
                 x_init=None, output_bias=None,
                 p_mean=0.0, p_std=1.0, e_mean=0.0, e_std=1.0,
                 q_mean=1.0, q_std=1.0, s_mean=500.0, r_mean=50.0):
        super().__init__()

        self.params = GR4JParams(x_init=x_init)
        self.lstm   = HydroLSTM(
            input_dim=2,
            lstm_dim=lstm_dim,
            n_layers=n_layers,
            dropout=dropout,
            output_bias=output_bias
        )

        # Estadísticas de normalización (guardadas como buffers, no parámetros)
        self.register_buffer('p_mean', torch.tensor(p_mean, dtype=torch.float32))
        self.register_buffer('p_std',  torch.tensor(max(p_std, 1e-6), dtype=torch.float32))
        self.register_buffer('e_mean', torch.tensor(e_mean, dtype=torch.float32))
        self.register_buffer('e_std',  torch.tensor(max(e_std, 1e-6), dtype=torch.float32))
        self.register_buffer('q_scale', torch.tensor(max(q_std, 1e-6), dtype=torch.float32))
        self.register_buffer('s_scale', torch.tensor(max(s_mean * 0.3, 1e-6), dtype=torch.float32))
        self.register_buffer('r_scale', torch.tensor(max(r_mean * 0.3, 1e-6), dtype=torch.float32))

    def forward(self, P_raw, ETP_raw):
        """
        P_raw, ETP_raw : (batch, seq_len)  en unidades físicas (mm/d)
        """
        P_n   = (P_raw   - self.p_mean) / self.p_std
        ETP_n = (ETP_raw - self.e_mean) / self.e_std

        x = torch.stack([P_n, ETP_n], dim=-1)   # (batch, seq, 2)
        out = self.lstm(x)                        # (batch, seq, 3)

        Q_pred = out[:, :, 0]
        S_pred = out[:, :, 1]
        R_pred = out[:, :, 2]

        return Q_pred, S_pred, R_pred

    def get_params(self):
        return self.params()


# ─────────────────────────────────────────────────────────────────────────────
# Función de pérdida física
# ─────────────────────────────────────────────────────────────────────────────
def gr4j_physics_loss(
    model,
    P_raw, ETP_raw, Q_obs,
    lambda_data=1.0,
    lambda_s=0.01,
    lambda_r=0.01,
    lambda_q=0.01,
    warmup_alpha=1.0,
    max_lag=21
):
    """
    Pérdida total = pérdida de datos + términos físicos de GR4J.

    Los términos físicos se escalan por warmup_alpha (0→1) durante las
    primeras épocas para evitar que dominen antes de que la red aprenda
    a reproducir Q_obs.

    Parámetros
    ----------
    P_raw, ETP_raw : (batch, seq)  precipitación y ETP en mm/d
    Q_obs          : (batch, seq)  caudal observado en mm/d
    warmup_alpha   : float en [0, 1]
    """
    eps = 1e-6

    Q_pred, S_pred, R_pred = model(P_raw, ETP_raw)
    X1, X2, X3, X4 = model.get_params()

    q_scale = model.q_scale
    s_scale = model.s_scale
    r_scale = model.r_scale

    # ── 1. Pérdida de datos ────────────────────────────────────────────────
    # 1-NSE diferenciable: penaliza más los errores en picos que MSE/scale²
    Q_var = torch.var(Q_obs, unbiased=False) + 1e-6
    loss_data = torch.mean((Q_obs - Q_pred) ** 2) / Q_var

    # ── 2. Ecuaciones de producción (balance S) ────────────────────────────
    # Transición t → t+1 usando S_pred[t] como estado.
    # S_prev clampeado a [0, X1] — la LSTM puede predecir valores fuera del
    # dominio físico al inicio; el clamp estabiliza las ecuaciones sin alterar
    # S_pred en loss_data (se usa la versión sin clamp allí).
    P_use   = P_raw[:, :-1]
    E_use   = ETP_raw[:, :-1]
    # torch.clamp no acepta tensores como límites — usar min/max con operaciones
    S_prev  = torch.minimum(torch.clamp(S_pred[:, :-1], min=0.0), X1.expand_as(S_pred[:, :-1]))
    S_next  = S_pred[:, 1:]
    R_prev  = torch.minimum(torch.clamp(R_pred[:, :-1], min=0.0), X3.expand_as(R_pred[:, :-1]))
    R_next  = R_pred[:, 1:]

    Pn = torch.clamp(P_use - E_use, min=0.0)
    En = torch.clamp(E_use - P_use, min=0.0)

    # Ps (precipitación neta que entra al almacenamiento S)
    tanh_P  = torch.tanh(Pn / (X1 + eps))
    Ps_num  = X1 * (1.0 - (S_prev / (X1 + eps)) ** 2) * tanh_P
    Ps_den  = 1.0 + (S_prev / (X1 + eps)) * tanh_P + eps
    Ps      = Ps_num / Ps_den

    # Es (evapotranspiración real desde S)
    tanh_E  = torch.tanh(En / (X1 + eps))
    Es_num  = S_prev * (2.0 - S_prev / (X1 + eps)) * tanh_E
    Es_den  = 1.0 + (1.0 - S_prev / (X1 + eps)) * tanh_E + eps
    Es      = Es_num / Es_den

    S_after = S_prev + Ps - Es

    # Percolación desde S
    S_safe  = torch.clamp(S_after, min=0.0)
    Perc    = S_after * (
        1.0 - (1.0 + (4.0 / 9.0) * (S_safe / (X1 + eps)) ** 4) ** (-0.25)
    )

    # Residuo del balance S: S_pred[t+1] debe ≈ S_after - Perc
    S_rhs  = S_after - Perc
    loss_S = torch.mean(((S_next - S_rhs) / s_scale) ** 2)

    # ── 3. Hidrogramas unitarios y escorrentía efectiva ────────────────────
    Pr     = torch.clamp(Perc + Pn - Ps, min=0.0)
    uh1, uh2 = unit_hydrographs(X4, max_lag=max_lag)
    Q9     = 0.9 * causal_conv(Pr, uh1)
    Q1     = 0.1 * causal_conv(Pr, uh2)

    # ── 4. Ecuaciones de enrutamiento (balance R) ──────────────────────────
    R_safe = torch.minimum(torch.clamp(R_prev, min=0.0), (5.0 * X3).expand_as(R_prev))
    F      = X2 * (R_safe / (X3 + eps)) ** 3.5

    R_pre  = torch.clamp(R_prev + Q9 + F, min=0.0)
    Qr     = R_pre * (1.0 - (1.0 + (R_pre / (X3 + eps)) ** 4) ** (-0.25))

    R_rhs  = R_pre - Qr
    loss_R = torch.mean(((R_next - R_rhs) / r_scale) ** 2)

    # Caudal producido por GR4J en la transición t → t+1
    Qd     = torch.clamp(Q1 + F, min=0.0)
    Q_gr4j = Qr + Qd

    # Consistencia entre Q_pred[t] y Q_gr4j del balance t → t+1
    loss_Q = torch.mean(((Q_pred[:, :-1] - Q_gr4j) / q_scale) ** 2)

    # ── 5. Pérdida total con warm-up ───────────────────────────────────────
    total = (
        lambda_data * loss_data
        + warmup_alpha * (
            lambda_s * loss_S
            + lambda_r * loss_R
            + lambda_q * loss_Q
        )
    )

    # Protección contra NaN/Inf
    if not torch.isfinite(total):
        total = torch.tensor(1e4, dtype=torch.float32, requires_grad=True)

    return total, {
        'loss_data': loss_data.item(),
        'loss_S':    loss_S.item(),
        'loss_R':    loss_R.item(),
        'loss_Q':    loss_Q.item(),
        'total':     total.item(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Preparación de datos
# ─────────────────────────────────────────────────────────────────────────────
def load_and_prepare(data_dir, seq_len=365, train_frac=0.7,
                     sep=';', date_col='Date'):
    """
    Lee el CSV, construye ventanas temporales y devuelve DataLoaders.

    Retorna
    -------
    train_loader, val_loader, stats : dict con medias/std para desnormalizar
    """
    df = pd.read_csv(data_dir, sep=sep)
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors='coerce')
    df = df.dropna(subset=[date_col, 'P', 'ETP', 'Qmm'])
    df = df.sort_values(date_col).reset_index(drop=True)

    P   = df['P'].values.astype(np.float32)
    ETP = df['ETP'].values.astype(np.float32)
    Q   = df['Qmm'].values.astype(np.float32)

    n_train = int(len(P) * train_frac)

    # Estadísticas solo del período de entrenamiento (sin fuga de información)
    stats = {
        'p_mean':  float(P[:n_train].mean()),
        'p_std':   float(P[:n_train].std() + 1e-6),
        'e_mean':  float(ETP[:n_train].mean()),
        'e_std':   float(ETP[:n_train].std() + 1e-6),
        'q_mean':  float(Q[:n_train].mean()),
        'q_std':   float(Q[:n_train].std() + 1e-6),
        's_mean':  500.0,   # valor inicial conservador; se ajusta con X1
        'r_mean':  50.0,
    }

    # stride=seq_len//12 (~1 mes): reduce solapamiento del 99.7% al ~92%
    # evitando que la red memorice ventanas casi idénticas (overfitting).
    stride = max(1, seq_len // 12)
    print(f"  Stride de ventanas: {stride} días (solapamiento={(1-stride/seq_len)*100:.0f}%)")

    def make_windows(P_s, ETP_s, Q_s):
        Pw, ETw, Qw = [], [], []
        for i in range(0, len(P_s) - seq_len + 1, stride):
            Pw.append(P_s[i:i + seq_len])
            ETw.append(ETP_s[i:i + seq_len])
            Qw.append(Q_s[i:i + seq_len])
        return (
            torch.tensor(np.array(Pw), dtype=torch.float32),
            torch.tensor(np.array(ETw), dtype=torch.float32),
            torch.tensor(np.array(Qw), dtype=torch.float32),
        )

    P_tr, ETP_tr, Q_tr = make_windows(P[:n_train], ETP[:n_train], Q[:n_train])
    P_va, ETP_va, Q_va = make_windows(P[n_train:], ETP[n_train:], Q[n_train:])

    train_ds = TensorDataset(P_tr, ETP_tr, Q_tr)
    val_ds   = TensorDataset(P_va, ETP_va, Q_va)

    return train_ds, val_ds, stats, stride


# ─────────────────────────────────────────────────────────────────────────────
# Bucle de entrenamiento
# ─────────────────────────────────────────────────────────────────────────────
def train(args):
    set_seed(args.seed)
    print(f"\n>>> DENTRO DE train(): seed usada = {args.seed}")
    print(f">>> Carpeta de salida = {args.run_dir}")
    os.makedirs(args.run_dir, exist_ok=True)
    plot_dir = os.path.join(args.run_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    # ── Datos ──────────────────────────────────────────────────────────────
    print("Cargando y preparando datos...")
    train_ds, val_ds, stats, stride = load_and_prepare(
        args.data_dir,
        seq_len=args.seq_len,
        train_frac=args.train_frac,
        sep=args.sep,
        date_col=args.date_col
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False)

    print(f"  Train: {len(train_ds)} ventanas  |  Val: {len(val_ds)} ventanas")
    print(f"  Estadísticas: Q_mean={stats['q_mean']:.2f} Q_std={stats['q_std']:.2f}")

    # ── Modelo ─────────────────────────────────────────────────────────────
    output_bias = [stats['q_mean'], stats['s_mean'], stats['r_mean']]

    model = GR4JPINNModel(
        lstm_dim=args.lstm_dim,
        n_layers=args.n_layers,
        dropout=args.dropout,
        output_bias=output_bias,
        p_mean=stats['p_mean'],
        p_std=stats['p_std'],
        e_mean=stats['e_mean'],
        e_std=stats['e_std'],
        q_mean=stats['q_mean'],
        q_std=stats['q_std'],
        s_mean=stats['s_mean'],
        r_mean=stats['r_mean'],
    )

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=20, factor=0.5, min_lr=1e-5
    )

    # ── Entrenamiento ──────────────────────────────────────────────────────
    best_val_loss = np.inf
    patience_counter = 0
    history = []

    print("\nIniciando entrenamiento...\n")
    pbar = tqdm(range(1, args.n_epoch + 1))

    for epoch in pbar:
        # Warm-up: alpha sube linealmente de 0 a 1 durante `warmup` épocas
        warmup_alpha = min(1.0, epoch / max(args.warmup, 1))

        # ── Paso de entrenamiento ──────────────────────────────────────────
        model.train()
        train_losses = []

        for P_batch, ETP_batch, Q_batch in train_loader:
            optimizer.zero_grad()

            loss, terms = gr4j_physics_loss(
                model, P_batch, ETP_batch, Q_batch,
                lambda_data=args.lambda_data,
                lambda_s=args.lambda_s,
                lambda_r=args.lambda_r,
                lambda_q=args.lambda_q,
                warmup_alpha=warmup_alpha,
            )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(terms)

        # ── Paso de validación ─────────────────────────────────────────────
        model.eval()
        val_losses = []

        with torch.no_grad():
            for P_batch, ETP_batch, Q_batch in val_loader:
                _, terms = gr4j_physics_loss(
                    model, P_batch, ETP_batch, Q_batch,
                    lambda_data=args.lambda_data,
                    lambda_s=args.lambda_s,
                    lambda_r=args.lambda_r,
                    lambda_q=args.lambda_q,
                    warmup_alpha=warmup_alpha,
                )
                val_losses.append(terms)

        avg_train = {k: np.mean([d[k] for d in train_losses]) for k in train_losses[0]}
        avg_val   = {k: np.mean([d[k] for d in val_losses])   for k in val_losses[0]}

        scheduler.step(avg_val['total'])

        X1, X2, X3, X4 = [p.item() for p in model.get_params()]

        pbar.set_description(
            f"Ep {epoch:4d} | "
            f"train={avg_train['total']:.4f} val={avg_val['total']:.4f} | "
            f"X1={X1:.1f} X2={X2:.3f} X3={X3:.1f} X4={X4:.3f}"
        )

        history.append({
            'epoch': epoch,
            'alpha': warmup_alpha,
            **{f'train_{k}': v for k, v in avg_train.items()},
            **{f'val_{k}':   v for k, v in avg_val.items()},
            'X1': X1, 'X2': X2, 'X3': X3, 'X4': X4,
        })

        # ── Early stopping ─────────────────────────────────────────────────
        # Se monitorea solo val loss_data (ajuste al caudal), no la pérdida
        # total. La pérdida total sube durante el warm-up porque los lambdas
        # físicos aumentan progresivamente — esto haría disparar el early
        # stopping antes de que la red se ajuste a la física.
        # Además, las épocas de warm-up no cuentan hacia la paciencia.
        monitor = avg_val['loss_data']
 
        if warmup_alpha < 1.0:
            patience_counter = 0  # no penalizar durante warm-up
 
        if monitor < best_val_loss - args.min_delta:
            best_val_loss = monitor
            patience_counter = 0
            torch.save(model.state_dict(),
                       os.path.join(args.run_dir, 'best_model.pt'))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping en época {epoch}")
                break

    # ── Evaluación final ───────────────────────────────────────────────────
    print("\nCargando mejor modelo para evaluación final...")
    model.load_state_dict(
        torch.load(os.path.join(args.run_dir, 'best_model.pt'),
                   map_location='cpu')
    )
    model.eval()

    def predict_full(loader):
        """Reconstruye serie continua promediando ventanas solapadas."""
        all_P, all_E, all_Q_obs, all_Q_hat = [], [], [], []
        with torch.no_grad():
            for P_b, ETP_b, Q_b in loader:
                Q_hat, _, _ = model(P_b, ETP_b)
                all_P.append(P_b.numpy())
                all_E.append(ETP_b.numpy())
                all_Q_obs.append(Q_b.numpy())
                all_Q_hat.append(Q_hat.numpy())

        P_all     = np.concatenate(all_P,     axis=0)
        E_all     = np.concatenate(all_E,     axis=0)
        Q_obs_all = np.concatenate(all_Q_obs, axis=0)
        Q_hat_all = np.concatenate(all_Q_hat, axis=0)

        n_win, seq = Q_hat_all.shape
        n_total = (n_win - 1) * stride + seq

        Q_obs_rec = np.zeros(n_total); Q_hat_rec = np.zeros(n_total)
        P_rec     = np.zeros(n_total); E_rec     = np.zeros(n_total)
        count     = np.zeros(n_total)

        for i in range(n_win):
            s, e = i * stride, i * stride + seq
            Q_obs_rec[s:e] += Q_obs_all[i]; Q_hat_rec[s:e] += Q_hat_all[i]
            P_rec[s:e]     += P_all[i];     E_rec[s:e]     += E_all[i]
            count[s:e]     += 1

        count = np.maximum(count, 1)
        return P_rec/count, E_rec/count, Q_obs_rec/count, Q_hat_rec/count

    P_tr_np, E_tr_np, Q_tr_np, Qhat_tr = predict_full(
        DataLoader(train_ds, batch_size=256))
    P_va_np, E_va_np, Q_va_np, Qhat_va = predict_full(
        DataLoader(val_ds,   batch_size=256))

    nse_tr, nnse_tr, fig_tr = evaluate(P_tr_np, E_tr_np, Q_tr_np, Qhat_tr)
    nse_va, nnse_va, fig_va = evaluate(P_va_np, E_va_np, Q_va_np, Qhat_va)

    fig_tr.savefig(os.path.join(plot_dir, 'train.png'), dpi=150, bbox_inches='tight')
    fig_va.savefig(os.path.join(plot_dir, 'val.png'),   dpi=150, bbox_inches='tight')

    X1, X2, X3, X4 = [p.item() for p in model.get_params()]

    results = {
        'nse_train':  nse_tr,  'nnse_train': nnse_tr,
        'nse_val':    nse_va,  'nnse_val':   nnse_va,
        'X1': X1, 'X2': X2, 'X3': X3, 'X4': X4,
        'run_ts': str(dt.datetime.now()),
    }

    pd.DataFrame([results]).to_csv(
        os.path.join(args.run_dir, 'result.csv'), index=False)
    pd.DataFrame(history).to_csv(
        os.path.join(args.run_dir, 'history.csv'), index=False)

    print(f"\nTrain NSE : {nse_tr:.4f}")
    print(f"Val   NSE : {nse_va:.4f}")
    print(f"X1={X1:.2f}  X2={X2:.4f}  X3={X3:.2f}  X4={X4:.4f}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    base_run_dir = r'C:\Users\estef\Documents\Universidad\2026-1\Hidrosistemas\Proyecto\results\pinn_lstm_multiseed'

    args = parser.parse_args([
        '--data-dir',   r'C:\Users\estef\Documents\Universidad\2026-1\Hidrosistemas\Proyecto\Datos.csv',
        '--run-dir',    base_run_dir,
        '--n-epoch',    '500',
        '--lr',         '0.001',
        '--lstm-dim',   '128',
        '--n-layers',   '2',
        '--dropout',    '0.1',
        '--batch-size', '32',
        '--seq-len',    '365',
        '--train-frac', '0.7',
        '--warmup',     '40',
        '--patience',   '80',
    ])

    seeds = [1, 5, 10, 20, 42, 100, 123, 2024, 2025, 777]

all_results = []

for seed in seeds:
    print("\n" + "="*60)
    print(f"INICIANDO ENTRENAMIENTO CON SEED = {seed}")
    print("="*60)

    try:
        args.seed = seed
        args.run_dir = os.path.join(base_run_dir, f"seed_{seed}")

        results = train(args)

        print(f"\n>>> TERMINÓ train(args) PARA SEED = {seed}")
        print(">>> Guardando resultados...")

        results["seed"] = seed
        all_results.append(results)

        print(f">>> all_results tiene {len(all_results)} ejecuciones guardadas")

        print(f"\nFINALIZÓ SEED = {seed}")
        print(f"NSE train = {results['nse_train']:.4f}")
        print(f"NSE val   = {results['nse_val']:.4f}")

    except Exception as e:
        print(f"\nERROR EN SEED = {seed}")
        print(e)

summary = pd.DataFrame(all_results)

summary.to_csv(
    os.path.join(base_run_dir, "multi_seed_summary.csv"),
    index=False
)

print("\nRESUMEN MULTI-SEED:")
print(summary)

