# Identifica desvios em relação às características visuais armazenadas do dataset

# Importação de bibliotecas
import numpy as np

# Análise de anomalias
class AnomalyRuntimeV1433:

    # Memória de referência
    def __init__(
        self,
        memory_path,
    ):

        data = np.load(
            memory_path,
            allow_pickle=False,
        )

        bank = data[
            "bank"
        ].astype(
            np.float32
        )

        norms = np.linalg.norm(
            bank,
            axis=1,
            keepdims=True,
        )

        norms = np.maximum(
            norms,
            1e-12,
        )

        self.bank = (
            bank
            /
            norms
        ).astype(
            np.float32
        )

        self.threshold_low = float(
            data[
                "threshold_low"
            ]
        )

        self.threshold_high = float(
            data[
                "threshold_high"
            ]
        )

    # Classificação de anomalias
    def classify_score(
        self,
        score,
    ):

        if score <= self.threshold_low:
            return "CONFORME_VISUAL"

        if score <= self.threshold_high:
            return "INDETERMINADO"

        return "SUSPEITA_NAO_CONFORMIDADE"

    # Comparação de características
    def analyze_features(
        self,
        features,
    ):

        features = np.asarray(
            features,
            dtype=np.float32,
        )

        if features.shape != (
            1,
            1280,
            7,
            7,
        ):
            raise ValueError(
                "FEATURE_SHAPE_INVALID"
            )

        patches = (
            features[0]
            .transpose(
                1,
                2,
                0,
            )
            .reshape(
                49,
                1280,
            )
        )

        norms = np.linalg.norm(
            patches,
            axis=1,
            keepdims=True,
        )

        norms = np.maximum(
            norms,
            1e-12,
        )

        patches = (
            patches
            /
            norms
        ).astype(
            np.float32
        )

        # Cálculo de similaridade
        similarity = (
            patches
            @
            self.bank.T
        )

        nearest = np.max(
            similarity,
            axis=1,
        )

        distances = (
            1.0
            -
            nearest
        ).astype(
            np.float32
        )

        # Escore de anomalia/não conformidade (utiliza-se numpy percentil 95 das distâncias entre as características visuais do módulo inspecionado e as características de refeência )
        score = float(
            np.percentile(
                distances,
                95,
                interpolation="linear",
            )
        )

        heatmap = distances.reshape(
            7,
            7,
        )

        return {
            "target":
                self.classify_score(
                    score
                ),

            "score":
                score,

            "threshold_low":
                self.threshold_low,

            "threshold_high":
                self.threshold_high,

            "heatmap":
                heatmap,
        }
