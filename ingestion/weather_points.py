"""Escolha dos pontos meteorológicos: N pontos espalhados onde está a capacidade fotovoltaica.

1. Distribuição por estado: cada estado com geração no ONS recebe ao menos 1 ponto; os demais
   são distribuídos pelo método de D'Hondt segundo a capacidade média do estado (soma dos
   máximos diários por usina) no período de treino.
2. Posição dentro do estado: k-means ponderado pela potência sobre as coordenadas das usinas
   fotovoltaicas em operação do SIGA/ANEEL (entrada em operação antes do corte); o peso do
   ponto dentro do estado é a potência do seu grupo.

Só dados anteriores a `cutoff` (início do holdout) entram na escolha. O peso de cada estado
ao longo do tempo vem da capacidade estimada defasada (pipeline/features.py), não daqui.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans

SIGA_URL = ("https://dadosabertos.aneel.gov.br/dataset/6d90b77c-c5f5-4d81-bdec-7bc619494bb9/resource/"
            "11ec447d-698d-4ab8-977f-b424d5deee6a/download/siga-empreendimentos-geracao.csv")


def load_siga(path):
    path = Path(path)
    if not path.exists():
        print("[DOWNLOAD] SIGA/ANEEL (coordenadas das usinas)")
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(SIGA_URL, timeout=300)
        response.raise_for_status()
        path.write_bytes(response.content)
    df = pd.read_csv(path, sep=";", dtype=str)
    df = df[(df["SigTipoGeracao"] == "UFV") & (df["DscFaseUsina"] == "Operação")].copy()
    num = lambda s: pd.to_numeric(s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
                                  errors="coerce")
    df["kw"] = num(df["MdaPotenciaOutorgadaKw"])
    df["lat"] = pd.to_numeric(df["NumCoordNEmpreendimento"].str.replace(",", "."), errors="coerce")
    df["lon"] = pd.to_numeric(df["NumCoordEEmpreendimento"].str.replace(",", "."), errors="coerce")
    df["start"] = pd.to_datetime(df["DatEntradaOperacao"], errors="coerce")
    # descarta coordenadas fora do Brasil (erros de cadastro)
    ok = df["lat"].between(-34, 6) & df["lon"].between(-74, -34) & (df["kw"] > 0)
    return df[ok].rename(columns={"SigUFPrincipal": "uf"})[["uf", "lat", "lon", "kw", "start"]]


def state_shares(solar_path, start, cutoff):
    df = pd.read_parquet(solar_path, columns=["din_instante", "id_estado", "nom_usina", "val_geracao"])
    df = df[(df["din_instante"] >= start) & (df["din_instante"] < cutoff)]
    daily = df.groupby([df["din_instante"].dt.floor("D"), "id_estado", "nom_usina"])["val_geracao"].max()
    return daily.groupby(level=[0, 1]).sum().groupby(level=1).mean().sort_values(ascending=False)


def allocate(shares, n_points):
    """Ao menos 1 ponto por estado; o restante por D'Hondt."""
    n = pd.Series(1, index=shares.index)
    if n_points < len(n):
        raise ValueError(f"{n_points} pontos para {len(n)} estados")
    for _ in range(n_points - len(n)):
        n[(shares / (n + 1)).idxmax()] += 1
    return n


def select_points(solar_path, siga_path, start, cutoff, n_points, seed=42):
    shares = state_shares(solar_path, start, cutoff)
    siga = load_siga(siga_path)
    siga = siga[siga["start"].isna() | (siga["start"] < cutoff)]
    rows = []
    for uf, k in allocate(shares, n_points).items():
        plants = siga[siga["uf"] == uf]
        if plants.empty:
            raise ValueError(f"Sem usinas do SIGA com coordenadas em {uf}")
        k = min(k, len(plants.drop_duplicates(["lat", "lon"])))
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(plants[["lat", "lon"]].values, sample_weight=plants["kw"].values)
        kw = pd.Series(plants["kw"].values).groupby(labels).sum()
        for c, (lat, lon) in enumerate(km.cluster_centers_):
            rows.append({"uf": uf, "lat": round(float(lat), 2), "lon": round(float(lon), 2),
                         "weight_in_state": float(kw[c] / kw.sum()), "state_share_train": float(shares[uf] / shares.sum())})
    return pd.DataFrame(rows)


def save_points(points, path):
    Path(path).write_text(json.dumps(points.to_dict("records"), indent=1, ensure_ascii=False), encoding="utf-8")


def load_points(path):
    return pd.DataFrame(json.loads(Path(path).read_text(encoding="utf-8")))
