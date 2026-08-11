from pathlib import Path
import requests
import pandas as pd


class ONSDataPipeline:
    API_URL = "https://dados.ons.org.br/api/3/action/package_show"
    DEFAULT_DATASET_ID = "geracao-usina-2"

    def __init__(self, base_dir=Path("data"), dataset_id=DEFAULT_DATASET_ID):
        self.dataset_id = dataset_id
        self.base_dir = Path(base_dir)
        self.raw_dir = self.base_dir / "raw"
        self.solar_dir = self.base_dir / "solar"

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.solar_dir.mkdir(parents=True, exist_ok=True)

    def get_resources(self):
        response = requests.get(
            self.API_URL,
            params={"id": self.dataset_id},
            timeout=60
        )
        response.raise_for_status()

        result = response.json()
        if not result["success"]:
            raise RuntimeError("Erro ao consultar API do ONS")

        return result["result"]["resources"]

    def get_parquet_resources(self, resources):
        return [
            resource for resource in resources
            if resource.get("url")
            and (
                resource.get("format", "").upper() == "PARQUET"
                or ".PARQUET" in resource.get("name", "").upper()
            )
        ]

    def download_file(self, resource):
        filename = resource["name"]
        if not filename.lower().endswith(".parquet"):
            filename += ".parquet"

        path = self.raw_dir / filename
        if path.exists():
            print(f"[SKIP] Ano já baixado: {filename}")
            return path

        print(f"[DOWNLOAD] {filename}")
        response = requests.get(
            resource["url"],
            stream=True,
            timeout=600
        )
        response.raise_for_status()

        with path.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

        print(f"[OK] {path}")
        return path

    def find_source_column(self, df):
        possible = [
            "nom_tipousina",
            "nom_tipo_usina",
            "tipo_usina",
            "tipousina",
            "fonte",
            "nom_fonte",
            "classe"
        ]
        normalized = {column.lower().replace(" ", "_"): column for column in df.columns}
        return next((normalized[name] for name in possible if name in normalized), None)

    def filter_solar(self, path):
        print(f"[READ] {path.name}")
        df = pd.read_parquet(path)

        print(f"    registros: {len(df):,}")
        print(f"    colunas: {list(df.columns)}")

        source_column = self.find_source_column(df)
        if source_column is None:
            print("    [WARNING] Coluna de fonte não encontrada")
            return None

        print(f"    coluna fonte: {source_column}")
        mask = (
            df[source_column]
            .astype(str)
            .str.upper()
            .str.contains("SOLAR|FOTOVOLTA", regex=True, na=False)
        )
        solar = df.loc[mask].copy()

        print(f"    registros solares: {len(solar):,}")
        return solar

    def run(self):
        print("=" * 60)
        print("ONS - DOWNLOAD DE GERAÇÃO POR USINA")
        print("=" * 60)

        print("\nConsultando ONS...")
        resources = self.get_resources()
        print(f"Recursos encontrados: {len(resources)}")

        parquet_resources = self.get_parquet_resources(resources)
        print(f"Arquivos Parquet encontrados: {len(parquet_resources)}")

        solar_data = []
        for resource in parquet_resources:
            path = self.download_file(resource)
            try:
                df_solar = self.filter_solar(path)
                if df_solar is not None and not df_solar.empty:
                    solar_data.append(df_solar)
            except Exception as error:
                print(f"[ERROR] {path.name}: {error}")

        if not solar_data:
            print("\nNenhum dado solar encontrado.")
            return

        print("\nConcatenando dados...")
        df = pd.concat(solar_data, ignore_index=True)
        if "val_geracao" in df.columns:
            df["val_geracao"] = pd.to_numeric(df["val_geracao"], errors="coerce")

        output = self.solar_dir / "ons_solar.parquet"
        df.to_parquet(output, index=False)

        print("\n" + "=" * 60)
        print("CONCLUÍDO")
        print("=" * 60)
        print(f"Arquivo: {output}")
        print(f"Registros: {len(df):,}")
        print(f"Colunas: {len(df.columns)}")
        print("\nColunas:")

        for column in df.columns:
            print(f"  - {column}")


if __name__ == "__main__":
    ONSDataPipeline().run()