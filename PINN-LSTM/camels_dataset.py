from __future__ import absolute_import

import time
from pathlib import Path

import pandas as pd
import torch
import torch.utils.data as data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

WINDOW_SIZE = 365


class CamelsAusDataset(object):
    """Dataset hidrológico diario adaptado a un CSV propio.

    Esta clase conserva el mismo nombre y la misma estructura general de la clase
    original para que siga funcionando con `create_datasets.py`, pero ya no depende
    de CAMELS Australia ni de `camels_aus.repository`.

    Formato esperado del CSV por defecto:
        Date;P;ETP;Qmm
        1/01/1972;10;2.34;1.98

    Variables por defecto:
        X = ['P', 'ETP']
        y = ['Qmm']
    """

    x_col = ['P', 'ETP']
    y_col = ['Qmm']
    coord_col = ['station_id', 'time']

    def __init__(self, data_dir, x_col=None, y_col=None,
                 scale: bool = True, create_seq: bool = True,
                 keep_z: bool = True, window_size: int = WINDOW_SIZE,
                 sep: str = ';', date_col: str = 'Date',
                 dayfirst: bool = True, station_id: str = 'basin_1',
                 train_size: float = 0.7):
        """Inicializa el dataset.

        Parameters
        ----------
        data_dir : str
            Ruta al archivo CSV. Ejemplo: 'C:/Users/.../Datos_v2.csv'.
        x_col : list[str], optional
            Columnas de entrada. Por defecto ['P', 'ETP'].
        y_col : list[str], optional
            Columnas objetivo. Por defecto ['Qmm'].
        scale : bool
            Si True, aplica StandardScaler a X e y.
        create_seq : bool
            Si True, crea ventanas temporales para modelos recurrentes.
        window_size : int
            Tamaño de ventana temporal. Para hidrología diaria suele usarse 365.
        sep : str
            Separador del CSV. Para Datos_v2.csv es ';'.
        date_col : str
            Nombre de la columna de fecha.
        dayfirst : bool
            True porque las fechas están como día/mes/año.
        station_id : str
            Nombre interno de la cuenca. Se conserva para compatibilidad.
        train_size : float
            Proporción temporal para entrenamiento. Por defecto 0.7.
        """

        self.data_dir = data_dir
        self.sep = sep
        self.date_col = date_col
        self.dayfirst = dayfirst
        self.station_id = station_id
        self.train_size = train_size
        self.keep_z = keep_z

        if x_col is not None:
            self.x_col = x_col
        if y_col is not None:
            self.y_col = y_col

        self.df = self._read_csv()
        self.stations = [self.station_id]
        self.ds_store = self.create_datasets(scale, create_seq, window_size=window_size)

    def _read_csv(self):
        """Lee, valida y ordena el archivo CSV."""
        path = Path(self.data_dir)
        if not path.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo: {self.data_dir}\n"
                "Verifica que --data-dir apunte directamente al archivo CSV."
            )

        df = pd.read_csv(path, sep=self.sep)

        required_cols = [self.date_col] + self.x_col + self.y_col
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(
                "Faltan columnas en el CSV: " + str(missing_cols) + "\n"
                "Columnas encontradas: " + str(list(df.columns))
            )

        df[self.date_col] = pd.to_datetime(
            df[self.date_col],
            dayfirst=self.dayfirst,
            errors='coerce'
        )

        # Convertir variables hidrológicas a numéricas.
        for col in self.x_col + self.y_col:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Eliminar filas incompletas y ordenar cronológicamente.
        df = df.dropna(subset=required_cols).sort_values(self.date_col).reset_index(drop=True)

        # Para conservar compatibilidad con create_datasets.py.
        df['station_id'] = self.station_id
        df['time'] = df[self.date_col].apply(lambda x: time.mktime(x.timetuple()))

        return df

    def create_sequence(self, t, X, y, window_size):
        """Crea secuencias temporales de tamaño window_size.

        Salida:
            t_seq: tiempo asociado al último día de cada ventana
            X_seq: tensor [n_muestras, window_size, n_features]
            y_seq: tensor [n_muestras, n_outputs]
        """
        if window_size is None:
            raise ValueError("window_size no puede ser None si create_seq=True.")
        if len(X) <= window_size:
            raise ValueError(
                f"La serie tiene {len(X)} datos, pero window_size={window_size}. "
                "Usa una ventana menor."
            )

        ts, Xs, ys = [], [], []

        for i in range(len(X) - window_size + 1):
            Xs.append(X[i:(i + window_size)])
            ys.append(y[i + window_size - 1])
            ts.append(t[i + window_size - 1])

        return torch.stack(ts), torch.stack(Xs), torch.stack(ys)

    def create_datasets(self, scale, create_seq, window_size=None):
        """Crea datasets de entrenamiento y validación para PyTorch."""
        self.scale = scale

        X = self.df[self.x_col].values
        y = self.df[self.y_col].values
        t = self.df['time'].values.astype('float64')

        # División temporal, sin mezclar datos.
        indices = self.df.index.to_numpy()
        indices_train, indices_val = train_test_split(
            indices,
            train_size=self.train_size,
            shuffle=False
        )

        X_train_raw, X_val_raw = X[indices_train], X[indices_val]
        y_train_raw, y_val_raw = y[indices_train], y[indices_val]

        if scale:
            self.x_scaler = StandardScaler()
            self.y_scaler = StandardScaler()

            # Ajustar escaladores sólo con entrenamiento para evitar fuga de información.
            X_train = self.x_scaler.fit_transform(X_train_raw)
            X_val = self.x_scaler.transform(X_val_raw)

            y_train = self.y_scaler.fit_transform(y_train_raw)
            y_val = self.y_scaler.transform(y_val_raw)
        else:
            X_train, X_val = X_train_raw, X_val_raw
            y_train, y_val = y_train_raw, y_val_raw

        X_train = torch.tensor(X_train, dtype=torch.float32)
        X_val = torch.tensor(X_val, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.float32)
        y_val = torch.tensor(y_val, dtype=torch.float32)

        time_train = torch.tensor(t[indices_train], dtype=torch.float32)
        time_val = torch.tensor(t[indices_val], dtype=torch.float32)

        if create_seq:
            time_train, X_train, y_train = self.create_sequence(
                time_train, X_train, y_train, window_size=window_size
            )
            time_val, X_val, y_val = self.create_sequence(
                time_val, X_val, y_val, window_size=window_size
            )

        ds_store = {
            self.station_id: {
                'train': data.TensorDataset(time_train, X_train, y_train),
                'val': data.TensorDataset(time_val, X_val, y_val)
            }
        }

        return ds_store

    def get_dataloader(self, station_id=None, train=True, batch_size=64, shuffle=False):
        """Devuelve un DataLoader de PyTorch."""
        if station_id is None:
            station_id = self.station_id

        split = 'train' if train else 'val'
        return data.DataLoader(
            self.ds_store[station_id][split],
            shuffle=shuffle,
            batch_size=batch_size
        )
