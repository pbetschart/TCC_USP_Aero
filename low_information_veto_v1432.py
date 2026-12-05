# Avalia o contraste, a textura e a densidade de bordas
# das regiões identificadas pelo detector de objetos.

# Importação de bibliotecas
import cv2
import numpy as np

# Filtragem de regiões
class LowInformationVetoV1432:

    # Parâmetros do filtro
    def __init__(
        self,
        analysis_size=96,
        std_threshold=9.0,
        laplacian_threshold=16.0,
        edge_density_threshold=0.007,
        minimum_roi_side=24,
    ):

        self.analysis_size = int(
            analysis_size
        )

        self.std_threshold = float(
            std_threshold
        )

        self.laplacian_threshold = float(
            laplacian_threshold
        )

        self.edge_density_threshold = float(
            edge_density_threshold
        )

        self.minimum_roi_side = int(
            minimum_roi_side
        )

    # Recorte de imagem
    @staticmethod
    def crop_bbox(
        frame,
        bbox,
    ):

        x1, y1, x2, y2 = map(
            int,
            bbox,
        )

        height, width = (
            frame.shape[:2]
        )

        x1 = max(
            0,
            min(
                width - 1,
                x1,
            ),
        )

        y1 = max(
            0,
            min(
                height - 1,
                y1,
            ),
        )

        x2 = max(
            0,
            min(
                width,
                x2,
            ),
        )

        y2 = max(
            0,
            min(
                height,
                y2,
            ),
        )

        if (
            x2 <= x1
            or
            y2 <= y1
        ):

            return None

        crop = frame[
            y1:y2,
            x1:x2
        ]

        if crop.size == 0:

            return None

        return crop

    # Análise da região
    def analyze_crop(
        self,
        crop,
    ):

        if crop is None:

            return {
                "low_information":
                    False,

                "reason":
                    "INVALID_CROP",

                "gray_std":
                    0.0,

                "laplacian_var":
                    0.0,

                "edge_density":
                    0.0,
            }

        height, width = (
            crop.shape[:2]
        )

        if (
            width
            <
            self.minimum_roi_side

            or

            height
            <
            self.minimum_roi_side
        ):

            return {
                "low_information":
                    False,

                "reason":
                    "SMALL_ROI_KEEP",

                "gray_std":
                    0.0,

                "laplacian_var":
                    0.0,

                "edge_density":
                    0.0,
            }

        # Preparação da imagem
        resized = cv2.resize(
            crop,
            (
                self.analysis_size,
                self.analysis_size,
            ),
            interpolation=
                cv2.INTER_AREA
                if (
                    width
                    >
                    self.analysis_size

                    or

                    height
                    >
                    self.analysis_size
                )
                else
                cv2.INTER_LINEAR,
        )

        gray = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2GRAY,
        )

        margin = max(
            2,
            int(
                round(
                    self.analysis_size
                    *
                    0.05
                )
            ),
        )

        interior = gray[
            margin:
            self.analysis_size - margin,

            margin:
            self.analysis_size - margin
        ]

        if interior.size == 0:

            interior = gray

        # Cálculo de contraste
        gray_std = float(
            np.std(
                interior
            )
        )

        # Análise de textura
        laplacian = cv2.Laplacian(
            interior,
            cv2.CV_32F,
            ksize=3,
        )

        laplacian_var = float(
            np.var(
                laplacian
            )
        )

        # Densidade de bordas
        edges = cv2.Canny(
            interior,
            40,
            100,
        )

        edge_density = float(

            np.count_nonzero(
                edges
            )

            /

            max(
                1,
                edges.size,
            )
        )

        # Critérios de rejeição
        low_information = (

            gray_std
            <
            self.std_threshold

            and

            laplacian_var
            <
            self.laplacian_threshold

            and

            edge_density
            <
            self.edge_density_threshold
        )

        reason = (

            "LOW_INFORMATION"

            if low_information

            else

            "KEEP"
        )

        return {
            "low_information":
                bool(
                    low_information
                ),

            "reason":
                reason,

            "gray_std":
                gray_std,

            "laplacian_var":
                laplacian_var,

            "edge_density":
                edge_density,
        }

    # Filtragem dos candidatos
    def filter(
        self,
        frame,
        detections,
    ):

        kept = []

        rejected = []

        for detection in detections:

            crop = self.crop_bbox(
                frame,
                detection[
                    "bbox"
                ],
            )

            metrics = self.analyze_crop(
                crop
            )

            record = dict(
                detection
            )

            record[
                "low_info_std"
            ] = float(
                metrics[
                    "gray_std"
                ]
            )

            record[
                "low_info_laplacian"
            ] = float(
                metrics[
                    "laplacian_var"
                ]
            )

            record[
                "low_info_edge_density"
            ] = float(
                metrics[
                    "edge_density"
                ]
            )

            record[
                "low_info_reason"
            ] = metrics[
                "reason"
            ]

            if metrics[
                "low_information"
            ]:

                rejected.append(
                    record
                )

            else:

                kept.append(
                    record
                )

        return {
            "kept":
                kept,

            "rejected":
                rejected,

            "input_count":
                len(
                    detections
                ),

            "kept_count":
                len(
                    kept
                ),

            "rejected_count":
                len(
                    rejected
                ),
        }
