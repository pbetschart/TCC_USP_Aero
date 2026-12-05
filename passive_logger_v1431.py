# Registra os resultados experimentais para avaliação
# da detecção, da contagem e do desempenho computacional
# Importação de bibliotecas
from pathlib import Path
from datetime import datetime
import csv
import json
import time
import numpy as np

# Registro experimental
class PassiveExperimentLoggerV1431:

    # Preparação dos arquivos
    def __init__(
        self,
        output_root,
    ):

        self.output_root = Path(
            output_root
        )

        timestamp = (
            datetime.now()
            .strftime(
                "%Y%m%d_%H%M%S"
            )
        )

        self.session_dir = (
            self.output_root
            /
            timestamp
        )

        self.session_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.frames_path = (
            self.session_dir
            /
            "frames.csv"
        )

        self.tracks_path = (
            self.session_dir
            /
            "tracks.csv"
        )

        self.summary_path = (
            self.session_dir
            /
            "summary.json"
        )

        self.frame_file = None

        self.track_file = None

        self.frame_writer = None

        self.track_writer = None

        self.start_time = None

        self.fps_values = []

        self.current_values = []

        self.seen_values = []

        self.track_ids_seen = set()

        self.anomaly_counts = {

            "CONFORME_VISUAL":
                0,

            "INDETERMINADO":
                0,

            "SUSPEITA_NAO_CONFORMIDADE":
                0,

            "OTHER":
                0,
        }

    # Início da sessão
    def start(self):

        self.start_time = (
            time.perf_counter()
        )

        self.frame_file = open(
            self.frames_path,
            "w",
            newline="",
            encoding="utf-8",
        )

        self.track_file = open(
            self.tracks_path,
            "w",
            newline="",
            encoding="utf-8",
        )

        self.frame_writer = (
            csv.DictWriter(
                self.frame_file,
                fieldnames=[

                    "frame",

                    "elapsed_s",

                    "yolo_base",

                    "yolo_context",

                    "yolo_fused",

                    "semantic_pv",

                    "visible",

                    "mature_raw",

                    "mature_unique",

                    "current",

                    "seen",

                    "fps",
                ],
            )
        )

        self.track_writer = (
            csv.DictWriter(
                self.track_file,
                fieldnames=[

                    "frame",

                    "elapsed_s",

                    "track_id",

                    "pv_probability",

                    "hits",

                    "missed",

                    "mature_unique",

                    "anomaly_state",

                    "anomaly_score",
                ],
            )
        )

        self.frame_writer.writeheader()

        self.track_writer.writeheader()

        print()
        print(
            "[PASSIVE LOGGER]"
        )

        print(
            f"Session: "
            f"{self.session_dir}"
        )

    # Tempo decorrido
    def elapsed(self):

        if self.start_time is None:

            return 0.0

        return float(
            time.perf_counter()
            -
            self.start_time
        )

    # Registro dos resultados
    def update(
        self,
        frame_number,
        proposal_result,
        semantic_count,
        visible_tracks,
        mature_raw,
        mature_unique,
        current,
        seen,
        fps,
        anomaly_cache,
    ):

        elapsed_s = (
            self.elapsed()
        )

        if fps > 0:

            self.fps_values.append(
                float(
                    fps
                )
            )

        self.current_values.append(
            int(
                current
            )
        )

        self.seen_values.append(
            int(
                seen
            )
        )

        # Registro dos quadros
        self.frame_writer.writerow({

            "frame":
                frame_number,

            "elapsed_s":
                f"{elapsed_s:.6f}",

            "yolo_base":
                proposal_result[
                    "base_count"
                ],

            "yolo_context":
                proposal_result[
                    "context_count"
                ],

            "yolo_fused":
                proposal_result[
                    "fused_count"
                ],

            "semantic_pv":
                semantic_count,

            "visible":
                len(
                    visible_tracks
                ),

            "mature_raw":
                len(
                    mature_raw
                ),

            "mature_unique":
                len(
                    mature_unique
                ),

            "current":
                current,

            "seen":
                seen,

            "fps":
                f"{fps:.6f}",
        })

        self.frame_file.flush()

        unique_ids = {

            int(
                track[
                    "track_id"
                ]
            )

            for track
            in mature_unique
        }

        # Registro dos objetos
        for track in visible_tracks:

            track_id = int(
                track[
                    "track_id"
                ]
            )

            self.track_ids_seen.add(
                track_id
            )

            anomaly = (
                anomaly_cache.get(
                    track_id,
                    {}
                )
            )

            state = anomaly.get(
                "target",
                "",
            )

            score = anomaly.get(
                "score_smoothed",
                anomaly.get(
                    "score",
                    "",
                ),
            )

            if state:

                if (
                    state
                    in
                    self.anomaly_counts
                ):

                    self.anomaly_counts[
                        state
                    ] += 1

                else:

                    self.anomaly_counts[
                        "OTHER"
                    ] += 1

            self.track_writer.writerow({

                "frame":
                    frame_number,

                "elapsed_s":
                    f"{elapsed_s:.6f}",

                "track_id":
                    track_id,

                "pv_probability":
                    f"{float(track.get('panel_probability',0)):.6f}",

                "hits":
                    int(
                        track.get(
                            "hits",
                            0,
                        )
                    ),

                "missed":
                    int(
                        track.get(
                            "missed",
                            0,
                        )
                    ),

                "mature_unique":
                    int(
                        track_id
                        in
                        unique_ids
                    ),

                "anomaly_state":
                    state,

                "anomaly_score":
                    score,
            })

        self.track_file.flush()

    # Encerramento da sessão
    def finish(self):

        duration = (
            self.elapsed()
        )

        # Estatísticas de desempenho
        fps_mean = (
            float(
                np.mean(
                    self.fps_values
                )
            )
            if self.fps_values
            else 0.0
        )

        fps_median = (
            float(
                np.median(
                    self.fps_values
                )
            )
            if self.fps_values
            else 0.0
        )

        fps_p5 = (
            float(
                np.percentile(
                    self.fps_values,
                    5,
                )
            )
            if self.fps_values
            else 0.0
        )

        summary = {

            "duration_seconds":
                float(
                    duration
                ),

            "fps_mean":
                fps_mean,

            "fps_median":
                fps_median,

            "fps_p5":
                fps_p5,

            "tracks_seen":
                len(
                    self.track_ids_seen
                ),

            "maximum_current":
                (
                    max(
                        self.current_values
                    )
                    if self.current_values
                    else 0
                ),

            "maximum_seen":
                (
                    max(
                        self.seen_values
                    )
                    if self.seen_values
                    else 0
                ),

            "anomaly_counts":
                self.anomaly_counts,
        }

        # Gravação do resumo
        with open(
            self.summary_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                summary,
                file,
                indent=2,
                ensure_ascii=False,
            )

        for handle in (
            self.frame_file,
            self.track_file,
        ):

            if (
                handle is not None
                and
                not handle.closed
            ):

                handle.flush()
                handle.close()

        print()
        print("=" * 84)

        print(
            "PASSIVE SUMMARY V14.3.1"
        )

        print("=" * 84)

        print(
            f"Duration      : "
            f"{duration:.1f} s"
        )

        print(
            f"FPS mean      : "
            f"{fps_mean:.2f}"
        )

        print(
            f"FPS median    : "
            f"{fps_median:.2f}"
        )

        print(
            f"FPS P5        : "
            f"{fps_p5:.2f}"
        )

        print(
            f"Tracks seen   : "
            f"{len(self.track_ids_seen)}"
        )

        print(
            f"Maximum CURRENT: "
            f"{summary['maximum_current']}"
        )

        print(
            f"Maximum SEEN   : "
            f"{summary['maximum_seen']}"
        )

        print(
            "Anomaly:"
        )

        for (
            key,
            value,
        ) in self.anomaly_counts.items():

            print(
                f"  {key}: "
                f"{value}"
            )

        print()
        print(
            f"Output: "
            f"{self.session_dir}"
        )

        print("=" * 84)
