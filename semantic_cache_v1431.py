# Armazena e atualiza as classificações semânticas dos objetos
# para reduzir inferências repetidas e oscilações temporais.

# Importação de bibliotecas
from collections import deque
import math

# Cálculo de sobreposição
def bbox_iou(a, b):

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

    return float(
        intersection
        /
        max(
            union,
            1e-6,
        )
    )

# Distância entre centros
def center_distance(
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

    acx = (
        ax1 + ax2
    ) / 2.0

    acy = (
        ay1 + ay2
    ) / 2.0

    bcx = (
        bx1 + bx2
    ) / 2.0

    bcy = (
        by1 + by2
    ) / 2.0

    distance = math.hypot(
        acx - bcx,
        acy - bcy,
    )

    scale = max(
        20.0,
        (
            abs(
                ax2 - ax1
            )
            +
            abs(
                ay2 - ay1
            )
            +
            abs(
                bx2 - bx1
            )
            +
            abs(
                by2 - by1
            )
        )
        /
        4.0,
    )

    return float(
        distance / scale
    )

# Verificação semântica
class SemanticCandidateCacheV1431:

    # Parâmetros da verificação
    def __init__(
        self,
        verifier,
        accepted_interval=6,
        rejected_interval=3,
        maximum_missing=18,
        ema_alpha=0.40,
    ):

        self.verifier = verifier

        self.accepted_interval = int(
            accepted_interval
        )

        self.rejected_interval = int(
            rejected_interval
        )

        self.maximum_missing = int(
            maximum_missing
        )

        self.ema_alpha = float(
            ema_alpha
        )

        self.hard_threshold = float(
            verifier.threshold
        )

        self.soft_threshold = max(
            0.30,
            self.hard_threshold - 0.12,
        )

        self.release_threshold = max(
            0.22,
            self.hard_threshold - 0.16,
        )

        self.deep_release_threshold = max(
            0.18,
            self.hard_threshold - 0.22,
        )

        self.next_id = 1

        self.entries = {}

    # Reinício do módulo
    def reset(self):

        self.next_id = 1

        self.entries.clear()

    # Atualização da probabilidade
    def apply_verification(
        self,
        entry,
        result,
        frame_index,
    ):

        probability = float(
            result[
                "probability"
            ]
        )

        old_ema = entry.get(
            "probability_ema"
        )

        if old_ema is None:

            ema = probability

        else:

            ema = (
                (
                    1.0
                    -
                    self.ema_alpha
                )
                *
                old_ema

                +

                self.ema_alpha
                *
                probability
            )

        entry[
            "probability_raw"
        ] = probability

        entry[
            "probability_ema"
        ] = float(
            ema
        )

        entry[
            "embedding"
        ] = result[
            "embedding"
        ]

        entry[
            "last_verified"
        ] = int(
            frame_index
        )

        entry[
            "verification_count"
        ] += 1

        entry[
            "probability_history"
        ].append(
            probability
        )

        if (
            probability
            >=
            self.hard_threshold
        ):

            entry[
                "positive_streak"
            ] += 1

            entry[
                "low_streak"
            ] = 0

            entry[
                "deep_low_streak"
            ] = 0

            entry[
                "is_panel"
            ] = True

            return

        if (
            probability
            >=
            self.soft_threshold
        ):

            entry[
                "positive_streak"
            ] += 1

        else:

            entry[
                "positive_streak"
            ] = 0

        # Aceite por ocorrência sucessiva 
        soft_accept = (

            entry[
                "positive_streak"
            ]
            >= 3

            and

            ema
            >=
            (
                self.hard_threshold
                -
                0.07
            )
        )

        if soft_accept:

            entry[
                "is_panel"
            ] = True

        low_now = (

            probability
            <
            self.release_threshold

            and

            ema
            <
            (
                self.hard_threshold
                -
                0.09
            )
        )

        if low_now:

            entry[
                "low_streak"
            ] += 1

        else:

            entry[
                "low_streak"
            ] = 0

        deep_low_now = (

            probability
            <
            self.deep_release_threshold

            or

            (
                probability
                <
                self.release_threshold

                and

                ema
                <
                self.deep_release_threshold
                +
                0.05
            )
        )

        if deep_low_now:

            entry[
                "deep_low_streak"
            ] += 1

        else:

            entry[
                "deep_low_streak"
            ] = 0

        # Revisão da classificação
        release = (

            entry[
                "low_streak"
            ]
            >= 3

            or

            entry[
                "deep_low_streak"
            ]
            >= 2
        )

        if (
            entry[
                "is_panel"
            ]
            and
            release
        ):

            entry[
                "is_panel"
            ] = False

            entry[
                "positive_streak"
            ] = 0

    # Registro de candidato
    def create_entry(
        self,
        detection,
        result,
        frame_index,
    ):

        entry_id = (
            self.next_id
        )

        self.next_id += 1

        entry = {

            "bbox":
                tuple(
                    detection[
                        "bbox"
                    ]
                ),

            "last_seen":
                int(
                    frame_index
                ),

            "last_verified":
                int(
                    frame_index
                ),

            "probability_raw":
                float(
                    result[
                        "probability"
                    ]
                ),

            "probability_ema":
                float(
                    result[
                        "probability"
                    ]
                ),

            "embedding":
                result[
                    "embedding"
                ],

            "is_panel":
                False,

            "verification_count":
                0,

            "positive_streak":
                0,

            "low_streak":
                0,

            "deep_low_streak":
                0,

            "probability_history":
                deque(
                    maxlen=10
                ),
        }

        self.entries[
            entry_id
        ] = entry

        self.apply_verification(
            entry,
            result,
            frame_index,
        )

        return entry_id

    # Atualização dos registros
    def update(
        self,
        detections,
        frame,
        frame_index,
        crop_function,
    ):

        records = []

        matched_entries = set()

        matched_detections = set()

        # Associação de candidatos
        associations = []

        for (
            entry_id,
            entry,
        ) in self.entries.items():

            for (
                det_index,
                detection,
            ) in enumerate(
                detections
            ):

                overlap = bbox_iou(
                    entry[
                        "bbox"
                    ],
                    detection[
                        "bbox"
                    ],
                )

                distance = center_distance(
                    entry[
                        "bbox"
                    ],
                    detection[
                        "bbox"
                    ],
                )

                if (
                    overlap < 0.03
                    and
                    distance > 1.05
                ):

                    continue

                cost = (

                    0.60
                    *
                    (
                        1.0 - overlap
                    )

                    +

                    0.40
                    *
                    min(
                        1.0,
                        distance / 1.60,
                    )
                )

                associations.append(
                    (
                        cost,
                        entry_id,
                        det_index,
                    )
                )

        associations.sort(
            key=lambda item:
                item[0]
        )

        for (
            cost,
            entry_id,
            det_index,
        ) in associations:

            if (
                entry_id
                in matched_entries
            ):

                continue

            if (
                det_index
                in matched_detections
            ):

                continue

            if cost > 0.86:

                continue

            entry = self.entries[
                entry_id
            ]

            detection = detections[
                det_index
            ]

            entry[
                "bbox"
            ] = tuple(
                detection[
                    "bbox"
                ]
            )

            entry[
                "last_seen"
            ] = int(
                frame_index
            )

            # Intervalo de verificação
            interval = (

                self.accepted_interval

                if entry[
                    "is_panel"
                ]

                else

                self.rejected_interval
            )

            should_verify = (

                frame_index
                -
                entry[
                    "last_verified"
                ]
                >= interval
            )

            if should_verify:

                crop = crop_function(
                    frame,
                    detection[
                        "bbox"
                    ],
                )

                if crop is not None:

                    result = (
                        self.verifier.predict(
                            crop
                        )
                    )

                    self.apply_verification(
                        entry,
                        result,
                        frame_index,
                    )

            record = dict(
                detection
            )

            record[
                "panel_probability"
            ] = float(
                entry[
                    "probability_ema"
                ]
            )

            record[
                "panel_probability_raw"
            ] = float(
                entry[
                    "probability_raw"
                ]
            )

            record[
                "is_panel"
            ] = bool(
                entry[
                    "is_panel"
                ]
            )

            record[
                "embedding"
            ] = (
                entry[
                    "embedding"
                ]
            )

            record[
                "semantic_cache_id"
            ] = int(
                entry_id
            )

            record[
                "semantic_cached"
            ] = bool(
                not should_verify
            )

            record[
                "low_streak"
            ] = int(
                entry[
                    "low_streak"
                ]
            )

            record[
                "deep_low_streak"
            ] = int(
                entry[
                    "deep_low_streak"
                ]
            )

            records.append(
                record
            )

            matched_entries.add(
                entry_id
            )

            matched_detections.add(
                det_index
            )

        for (
            det_index,
            detection,
        ) in enumerate(
            detections
        ):

            if (
                det_index
                in matched_detections
            ):

                continue

            crop = crop_function(
                frame,
                detection[
                    "bbox"
                ],
            )

            if crop is None:

                continue

            result = (
                self.verifier.predict(
                    crop
                )
            )

            entry_id = self.create_entry(
                detection,
                result,
                frame_index,
            )

            entry = self.entries[
                entry_id
            ]

            record = dict(
                detection
            )

            record[
                "panel_probability"
            ] = float(
                entry[
                    "probability_ema"
                ]
            )

            record[
                "panel_probability_raw"
            ] = float(
                entry[
                    "probability_raw"
                ]
            )

            record[
                "is_panel"
            ] = bool(
                entry[
                    "is_panel"
                ]
            )

            record[
                "embedding"
            ] = (
                entry[
                    "embedding"
                ]
            )

            record[
                "semantic_cache_id"
            ] = int(
                entry_id
            )

            record[
                "semantic_cached"
            ] = False

            record[
                "low_streak"
            ] = int(
                entry[
                    "low_streak"
                ]
            )

            record[
                "deep_low_streak"
            ] = int(
                entry[
                    "deep_low_streak"
                ]
            )

            records.append(
                record
            )

        # Remoção de registros
        stale = [

            entry_id

            for (
                entry_id,
                entry,
            ) in self.entries.items()

            if (
                frame_index
                -
                entry[
                    "last_seen"
                ]
                >
                self.maximum_missing
            )
        ]

        for entry_id in stale:

            self.entries.pop(
                entry_id,
                None,
            )

        return records
