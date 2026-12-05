# Objetivo: Atuar como complementação a detecção de módulos fotovoltaicos por meio
# da análise da imagem em diferentes escalas, já que, durante a inspeção, podem existir
# diferentes alturas, perspectivas entre o módulo fotovoltaico e a câmera

# Importação de bibliotecas
import cv2
import numpy as np

# Detecção multiescala
class MultiScaleProposalV1431:

    # Parâmetros do detector
    def __init__(
        self,
        detector,
        context_scale=0.68,
        sparse_proposal_threshold=2,
        fallback_stride=2,
        fusion_iou=0.50,
        fusion_containment=0.80,
    ):

        self.detector = detector

        self.context_scale = float(
            context_scale
        )

        self.sparse_proposal_threshold = int(
            sparse_proposal_threshold
        )

        self.fallback_stride = max(
            1,
            int(
                fallback_stride
            ),
        )

        self.fusion_iou = float(
            fusion_iou
        )

        self.fusion_containment = float(
            fusion_containment
        )

    # Redução de imagem
    @staticmethod
    def build_context_view(
        frame,
        scale,
    ):

        height, width = (
            frame.shape[:2]
        )

        new_width = max(
            1,
            int(
                round(
                    width * scale
                )
            ),
        )

        new_height = max(
            1,
            int(
                round(
                    height * scale
                )
            ),
        )

        resized = cv2.resize(
            frame,
            (
                new_width,
                new_height,
            ),
            interpolation=
                cv2.INTER_AREA,
        )

        canvas = np.full(
            (
                height,
                width,
                3,
            ),
            114,
            dtype=np.uint8,
        )

        offset_x = (
            width - new_width
        ) // 2

        offset_y = (
            height - new_height
        ) // 2

        canvas[
            offset_y:
            offset_y + new_height,

            offset_x:
            offset_x + new_width
        ] = resized

        return (
            canvas,
            offset_x,
            offset_y,
            scale,
        )

    # Ajuste de coordenadas
    @staticmethod
    def remap_bbox(
        bbox,
        offset_x,
        offset_y,
        scale,
        original_width,
        original_height,
    ):

        x1, y1, x2, y2 = map(
            float,
            bbox,
        )

        left = float(
            offset_x
        )

        top = float(
            offset_y
        )

        right = (
            offset_x
            +
            original_width
            *
            scale
        )

        bottom = (
            offset_y
            +
            original_height
            *
            scale
        )

        if (
            x2 <= left
            or
            x1 >= right
            or
            y2 <= top
            or
            y1 >= bottom
        ):

            return None

        x1 = max(
            x1,
            left,
        )

        y1 = max(
            y1,
            top,
        )

        x2 = min(
            x2,
            right,
        )

        y2 = min(
            y2,
            bottom,
        )

        x1 = (
            x1 - offset_x
        ) / scale

        y1 = (
            y1 - offset_y
        ) / scale

        x2 = (
            x2 - offset_x
        ) / scale

        y2 = (
            y2 - offset_y
        ) / scale

        x1 = max(
            0.0,
            min(
                original_width - 1.0,
                x1,
            ),
        )

        y1 = max(
            0.0,
            min(
                original_height - 1.0,
                y1,
            ),
        )

        x2 = max(
            0.0,
            min(
                float(
                    original_width
                ),
                x2,
            ),
        )

        y2 = max(
            0.0,
            min(
                float(
                    original_height
                ),
                y2,
            ),
        )

        if (
            x2 - x1 < 8
            or
            y2 - y1 < 8
        ):

            return None

        return (
            x1,
            y1,
            x2,
            y2,
        )

    # Cálculo de sobreposição
    @staticmethod
    def overlap_metrics(
        a,
        b,
    ):

        ax1, ay1, ax2, ay2 = map(
            float,
            a,
        )

        bx1, by1, bx2, by2 = map(
            float,
            b,
        )

        ix1 = max(
            ax1,
            bx1,
        )

        iy1 = max(
            ay1,
            by1,
        )

        ix2 = min(
            ax2,
            bx2,
        )

        iy2 = min(
            ay2,
            by2,
        )

        iw = max(
            0.0,
            ix2 - ix1,
        )

        ih = max(
            0.0,
            iy2 - iy1,
        )

        intersection = (
            iw * ih
        )

        area_a = max(
            1.0,
            (
                ax2 - ax1
            )
            *
            (
                ay2 - ay1
            ),
        )

        area_b = max(
            1.0,
            (
                bx2 - bx1
            )
            *
            (
                by2 - by1
            ),
        )

        union = (
            area_a
            +
            area_b
            -
            intersection
        )

        iou = (
            intersection
            /
            max(
                union,
                1e-6,
            )
        )

        containment = (
            intersection
            /
            max(
                min(
                    area_a,
                    area_b,
                ),
                1e-6,
            )
        )

        return (
            float(
                iou
            ),
            float(
                containment
            ),
        )

    # Fusão de detecções
    def fuse(
        self,
        detections,
    ):

        ordered = sorted(
            detections,
            key=lambda d:
                float(
                    d[
                        "confidence"
                    ]
                ),
            reverse=True,
        )

        kept = []

        for detection in ordered:

            duplicate = False

            for existing in kept:

                iou, containment = (
                    self.overlap_metrics(
                        detection[
                            "bbox"
                        ],
                        existing[
                            "bbox"
                        ],
                    )
                )

                if (
                    iou >= self.fusion_iou
                    or
                    containment
                    >=
                    self.fusion_containment
                ):

                    duplicate = True
                    break

            if not duplicate:

                kept.append(
                    detection
                )

        return kept

    # Detecção de módulos
    def detect(
        self,
        frame,
        frame_number,
    ):

        base_detections = (
            self.detector.detect(
                frame
            )
        )

        base_records = []

        for detection in base_detections:

            record = dict(
                detection
            )

            record[
                "proposal_source"
            ] = "BASE"

            base_records.append(
                record
            )

        sparse_scene = (
            len(
                base_records
            )
            <
            self.sparse_proposal_threshold
        )

        stride_allows = (
            frame_number
            %
            self.fallback_stride
            ==
            0
        )

        fallback_used = (
            sparse_scene
            and
            stride_allows
        )

        context_records = []

        # Detecção complementar
        if fallback_used:

            (
                context_frame,
                offset_x,
                offset_y,
                scale,
            ) = self.build_context_view(
                frame,
                self.context_scale,
            )

            context_detections = (
                self.detector.detect(
                    context_frame
                )
            )

            height, width = (
                frame.shape[:2]
            )

            for detection in context_detections:

                bbox = self.remap_bbox(
                    detection[
                        "bbox"
                    ],
                    offset_x,
                    offset_y,
                    scale,
                    width,
                    height,
                )

                if bbox is None:

                    continue

                record = dict(
                    detection
                )

                record[
                    "bbox"
                ] = bbox

                record[
                    "proposal_source"
                ] = "CONTEXT"

                context_records.append(
                    record
                )

        fused = self.fuse(
            base_records
            +
            context_records
        )

        return {

            "detections":
                fused,

            "base_count":
                len(
                    base_records
                ),

            "context_count":
                len(
                    context_records
                ),

            "fused_count":
                len(
                    fused
                ),

            "fallback_used":
                bool(
                    fallback_used
                ),

            "fallback_stride":
                int(
                    self.fallback_stride
                ),
        }
