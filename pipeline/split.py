"""Etapa 3 — divisão cronológica treino / holdout / teste em janela móvel hora a hora.

A cada hora `o` (origem = última hora de geração observada) emite-se uma previsão das 168 horas
seguintes (o+1 .. o+168). Cada conjunto reúne as origens cuja janela-alvo INTEIRA está dentro do
seu período (datas fixas em config.py):

  treino : alvos de TRAIN_START   (30/06/2023) a HOLDOUT_START - 1 h (30/06/2024 23:00)
  holdout: alvos de HOLDOUT_START (01/07/2024) a TEST_START - 1 h    (30/06/2025 23:00)
  teste  : alvos de TEST_START    (01/07/2025) a TEST_END           (30/06/2026 23:00)

  origens do conjunto [início, fim]:  início - 1 h  ..  fim - 168 h

Nenhuma hora-alvo aparece em dois conjuntos, e nada é embaralhado. As origens do holdout podem
usar lags do treino (passado), nunca o contrário.
"""
from dataclasses import dataclass

import pandas as pd

from . import config
from .utils import logger

HOUR = pd.Timedelta(hours=1)


@dataclass(frozen=True)
class Split:
    train_start: pd.Timestamp
    holdout_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp  # última hora-alvo do teste (inclusiva)

    def periods(self):
        """Intervalo de horas-alvo [início, fim] de cada conjunto."""
        return {
            "train": (self.train_start, self.holdout_start - HOUR),
            "holdout": (self.holdout_start, self.test_start - HOUR),
            "test": (self.test_start, self.test_end),
        }

    def target_masks(self, index):
        """Máscaras por hora-alvo (série horária): treino, holdout, teste."""
        return tuple((index >= a) & (index <= b) for a, b in self.periods().values())

    def origins(self, set_name, stride=1):
        """Origens horárias do conjunto, com passo `stride` horas."""
        a, b = self.periods()[set_name]
        first, last = a - HOUR, b - pd.Timedelta(hours=config.HORIZON_HOURS)
        return pd.date_range(first, last, freq=f"{stride}h")

    def as_dict(self):
        return {k: [a, b] for k, (a, b) in self.periods().items()}

    @property
    def n_test_origins(self):
        return len(self.origins("test"))


def last_full_day(index):
    """Último dia com as 24 horas presentes em `index`."""
    last = index.max()
    return last.normalize() if last.hour == 23 else last.normalize() - pd.Timedelta(days=1)


def make_split(index):
    """`index`: horas com geração e dados meteorológicos disponíveis (o teste termina no último dia completo)."""
    index = pd.DatetimeIndex(index)
    train_start, holdout_start, test_start = config.TRAIN_START, config.HOLDOUT_START, config.TEST_START
    if not train_start < holdout_start < test_start:
        raise ValueError("Datas da divisão fora de ordem — verifique config.py")

    end_day = last_full_day(index)
    if config.TEST_END is not None:
        end_day = min(end_day, pd.Timestamp(config.TEST_END).normalize())
    if (end_day - test_start).days + 1 < config.HORIZON_DAYS:
        raise ValueError(f"Dados insuficientes para o teste: o último dia completo é {end_day:%d/%m/%Y}, "
                         f"e o teste começa em {test_start:%d/%m/%Y}. Rode a coleta (sem --skip-download).")
    split = Split(train_start, holdout_start, test_start, end_day + pd.Timedelta(hours=23))

    for name, (a, b) in split.periods().items():
        o = split.origins(name)
        logger.info(f"  {name:8s}: alvos {a} -> {b} ({(b - a) / pd.Timedelta(days=1):.0f} dias); "
                    f"{len(o):,} origens horárias ({o[0]} -> {o[-1]})")
    logger.info(f"  cada origem prevê {config.HORIZON_HOURS} h (antecedência 1..{config.HORIZON_HOURS} h)")
    return split
