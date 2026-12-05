# Associa os objetos detectados entre quadros consecutivos
# considerando sua aparência, posição e movimento

# Importação de bibliotecas
import math
import numpy as np

# Similaridade de cosseno
def cosine_similarity(
    a,
    b,
):

    if (
        a is None
        or
        b is None
    ):

        return 0.0

    denominator = (
        np.linalg.norm(
            a
        )
        *
        np.linalg.norm(
            b
        )
    )

    if denominator <= 1e-8:

        return 0.0

    return float(
        np.dot(
            a,
            b,
        )
        /
        denominator
    )

# Cálculo de sobreposição
def bbox_iou(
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

    return float(
        intersection
        /
        max(
            union,
            1e-6,
        )
    )

# Centro da caixa
def bbox_center(
    box,
):

    x1, y1, x2, y2 = map(
        float,
        box,
    )

    return (

        (
            x1 + x2
        ) / 2.0,

        (
            y1 + y2
        ) / 2.0,
    )

# Distância entre centros
def normalized_center_distance(
    a,
    b,
):

    acx, acy = (
        bbox_center(
            a
        )
    )

    bcx, bcy = (
        bbox_center(
            b
        )
    )

    distance = math.hypot(

        acx - bcx,

        acy - bcy,
    )

    aw = abs(
        a[2] - a[0]
    )

    ah = abs(
        a[3] - a[1]
    )

    bw = abs(
        b[2] - b[0]
    )

    bh = abs(
        b[3] - b[1]
    )

    scale = max(

        20.0,

        (
            aw
            +
            ah
            +
            bw
            +
            bh
        )
        / 4.0,
    )

    return float(
        distance / scale
    )

# Rastreamento de objetos
class AppearanceMotionTrackerV13:

    # Parâmetros do rastreador
    def __init__(
        self,
        min_hits=3,
        max_missed=10,
        visible_ttl=2,
    ):

        self.min_hits = int(
            min_hits
        )

        self.max_missed = int(
            max_missed
        )

        self.visible_ttl = int(
            visible_ttl
        )

        self.next_id = 1

        self.tracks = {}

    # Reinício do rastreador
    def reset(
        self,
    ):

        self.next_id = 1

        self.tracks.clear()

    # Previsão de posição
    @staticmethod
    def _predict_bbox(
        track,
    ):

        x1, y1, x2, y2 = map(
            float,
            track[
                "bbox"
            ],
        )

        vx, vy = (
            track[
                "velocity"
            ]
        )

        return (

            x1 + vx,
            y1 + vy,

            x2 + vx,
            y2 + vy,
        )

    # Registro de objeto
    def _create_track(
        self,
        detection,
    ):

        track_id = (
            self.next_id
        )

        self.next_id += 1

        self.tracks[
            track_id
        ] = {

            "track_id":
                track_id,

            "bbox":
                tuple(
                    detection[
                        "bbox"
                    ]
                ),

            "embedding":
                detection[
                    "embedding"
                ].copy(),

            "velocity":
                (
                    0.0,
                    0.0,
                ),

            "hits":
                1,

            "missed":
                0,

            "confidence":
                float(
                    detection[
                        "confidence"
                    ]
                ),

            "panel_probability":
                float(
                    detection[
                        "panel_probability"
                    ]
                ),
        }

    # Atualização do rastreamento
    def update(
        self,
        detections,
    ):

        track_ids = list(
            self.tracks.keys()
        )

        candidates = []

        # Associação de objetos
        for track_id in track_ids:

            track = (
                self.tracks[
                    track_id
                ]
            )

            predicted_box = (
                self._predict_bbox(
                    track
                )
            )

            for det_index, detection in enumerate(
                detections
            ):

                appearance = (
                    cosine_similarity(

                        track[
                            "embedding"
                        ],

                        detection[
                            "embedding"
                        ],
                    )
                )

                center_distance = (
                    normalized_center_distance(

                        predicted_box,

                        detection[
                            "bbox"
                        ],
                    )
                )

                overlap = bbox_iou(

                    predicted_box,

                    detection[
                        "bbox"
                    ],
                )

                acceptable = (

                    appearance >= 0.66

                    or

                    center_distance <= 1.55

                    or

                    overlap >= 0.08
                )

                if not acceptable:

                    continue

                appearance_cost = (
                    1.0
                    -
                    max(
                        0.0,
                        min(
                            1.0,
                            appearance,
                        ),
                    )
                )

                center_cost = min(

                    1.0,

                    center_distance
                    /
                    2.2,
                )

                overlap_cost = (
                    1.0
                    -
                    overlap
                )

                # A associação combina características visuais, distância
# entre centros e sobreposição das caixas com pesos distintos.
                cost = (

                    0.42
                    * appearance_cost

                    +

                    0.38
                    * center_cost

                    +

                    0.20
                    * overlap_cost
                )

                candidates.append(

                    (
                        cost,
                        track_id,
                        det_index,
                        appearance,
                        center_distance,
                        overlap,
                    )
                )

        # Ordenação dos candidatos
        candidates.sort(
            key=lambda x:
                x[0]
        )

        matched_tracks = set()

        matched_detections = set()

        for (
            cost,
            track_id,
            det_index,
            appearance,
            center_distance,
            overlap,
        ) in candidates:

            if (
                track_id
                in matched_tracks
            ):

                continue

            if (
                det_index
                in matched_detections
            ):

                continue

            if cost > 0.72:

                continue

            track = (
                self.tracks[
                    track_id
                ]
            )

            detection = (
                detections[
                    det_index
                ]
            )

            old_cx, old_cy = (
                bbox_center(
                    track[
                        "bbox"
                    ]
                )
            )

            new_cx, new_cy = (
                bbox_center(
                    detection[
                        "bbox"
                    ]
                )
            )

            measured_vx = (
                new_cx - old_cx
            )

            measured_vy = (
                new_cy - old_cy
            )

            old_vx, old_vy = (
                track[
                    "velocity"
                ]
            )

            track[
                "velocity"
            ] = (

                0.55 * old_vx
                +
                0.45 * measured_vx,

                0.55 * old_vy
                +
                0.45 * measured_vy,
            )

            track[
                "bbox"
            ] = tuple(
                detection[
                    "bbox"
                ]
            )

            old_embedding = (
                track[
                    "embedding"
                ]
            )

            new_embedding = (
                detection[
                    "embedding"
                ]
            )

            blended = (

                0.75
                * old_embedding

                +

                0.25
                * new_embedding
            )

            norm = np.linalg.norm(
                blended
            )

            if norm > 1e-8:

                blended = (
                    blended / norm
                )

            track[
                "embedding"
            ] = blended.astype(
                np.float32
            )

            track[
                "confidence"
            ] = float(
                detection[
                    "confidence"
                ]
            )

            track[
                "panel_probability"
            ] = float(
                detection[
                    "panel_probability"
                ]
            )

            track[
                "hits"
            ] += 1

            track[
                "missed"
            ] = 0

            matched_tracks.add(
                track_id
            )

            matched_detections.add(
                det_index
            )

        # Objetos sem associação
        for track_id in list(
            self.tracks.keys()
        ):

            if track_id not in matched_tracks:

                self.tracks[
                    track_id
                ][
                    "missed"
                ] += 1

                vx, vy = (
                    self.tracks[
                        track_id
                    ][
                        "velocity"
                    ]
                )

                x1, y1, x2, y2 = map(
                    float,
                    self.tracks[
                        track_id
                    ][
                        "bbox"
                    ],
                )

                self.tracks[
                    track_id
                ][
                    "bbox"
                ] = (

                    x1 + vx,
                    y1 + vy,

                    x2 + vx,
                    y2 + vy,
                )

        # Registro de objetos
        for det_index, detection in enumerate(
            detections
        ):

            if det_index not in matched_detections:

                self._create_track(
                    detection
                )

        # Remoção de objetos
        stale = [

            track_id

            for track_id, track
            in self.tracks.items()

            if (
                track[
                    "missed"
                ]
                >
                self.max_missed
            )
        ]

        for track_id in stale:

            self.tracks.pop(
                track_id,
                None,
            )

        # Estado dos objetos
        output = []

        for track in (
            self.tracks.values()
        ):

            confirmed = (
                track[
                    "hits"
                ]
                >= self.min_hits
            )

            visible = (
                track[
                    "missed"
                ]
                <= self.visible_ttl
            )

            output.append({

                "track_id":
                    int(
                        track[
                            "track_id"
                        ]
                    ),

                "bbox":
                    tuple(
                        track[
                            "bbox"
                        ]
                    ),

                "confidence":
                    float(
                        track[
                            "confidence"
                        ]
                    ),

                "panel_probability":
                    float(
                        track[
                            "panel_probability"
                        ]
                    ),

                "hits":
                    int(
                        track[
                            "hits"
                        ]
                    ),

                "missed":
                    int(
                        track[
                            "missed"
                        ]
                    ),

                "confirmed":
                    bool(
                        confirmed
                    ),

                "visible":
                    bool(
                        visible
                    ),
            })

        return output
