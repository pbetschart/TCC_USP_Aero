# Integra a extração de características pela rede neural
# ao processamento do que é anomalia/não conformidade

# Importação de bibliotecas
from src.anomaly_runtime_v1433 import (
    AnomalyRuntimeV1433,
)

# Análise de anomalias
class JetsonAnomalyV1433:

    # Carregamento da memória
    def __init__(
        self,
        verifier,
        memory_path,
    ):

        self.verifier = verifier

        self.runtime = AnomalyRuntimeV1433(
            str(
                memory_path
            )
        )

        self.threshold_low = (
            self.runtime
            .threshold_low
        )

        self.threshold_high = (
            self.runtime
            .threshold_high
        )

    # Classificação de anomalias
    def classify_score(
        self,
        score,
    ):

        return (
            self.runtime
            .classify_score(
                score
            )
        )

    # Extração de características
    def analyze(
        self,
        crop,
    ):

        features = (
            self.verifier
            .grayscale_features(
                crop
            )
        )

        if features is None:

            return {
                "target":
                    "INVALID",

                "score":
                    0.0,

                "threshold_low":
                    self.threshold_low,

                "threshold_high":
                    self.threshold_high,

                "heatmap":
                    None,
            }

        return (
            self.runtime
            .analyze_features(
                features
            )
        )
