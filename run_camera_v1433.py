# Integra a aquisição de imagens, a detecção, o rastreamento, a contagem e a análise de anomalias dos módulos fotovoltaicos.

# Importação das bibliotecas
from pathlib import Path
from collections import defaultdict, deque
import sys
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.trt_runtime_v1433 import (
    TensorRTPanelDetector,
    TensorRTSemanticVerifier,
)
from src.multiscale_proposal_v1431 import MultiScaleProposalV1431
from src.low_information_veto_v1432 import LowInformationVetoV1432
from src.semantic_cache_v1431 import SemanticCandidateCacheV1431
from src.appearance_motion_tracker_v13 import AppearanceMotionTrackerV13
from src.stable_count_v14r1 import StableCountV141
from src.track_dedup_v1431 import deduplicate_mature_tracks
from src.passive_logger_v1431 import PassiveExperimentLoggerV1431
from src.jetson_anomaly_v1433 import JetsonAnomalyV1433

# Parâmetros do sistema
CAMERA_INDEX = 0
WIDTH = 1280
HEIGHT = 720
CAMERA_FPS = 30
YOLO_CONF = 0.22

DETECTOR_ENGINE = ROOT / "models" / "engines" / "pv_panel_v1433_fp16.engine"
SEMANTIC_ENGINE = ROOT / "models" / "engines" / "pv_semantic_v1433_fp16.engine"
ANOMALY_PATH = ROOT / "models" / "anomaly" / "pv_nominal_memory_v14.npz"

ANOMALY_INTERVAL = 10
ANOMALY_HISTORY = 7
COUNT_MIN_HITS = 6
COUNT_MAX_MISSED = 1


# Captura de vídeo
def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("Arducam /dev/video0 nao abriu.")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    for _ in range(20):
        cap.read()

    return cap


# Recorte de imagem
def crop_bbox(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    return crop


# Cálculo de sobreposição
def overlap_metrics(a, b):
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - intersection
    iou = intersection / max(union, 1e-6)
    containment = intersection / max(min(area_a, area_b), 1e-6)
    return float(iou), float(containment)


# Remoção de duplicatas
def deduplicate(detections):
    ordered = sorted(
        detections,
        key=lambda detection: (
            float(detection["panel_probability"])
            * float(detection["confidence"])
        ),
        reverse=True,
    )
    kept = []

    for detection in ordered:
        duplicate = False

        for existing in kept:
            iou, containment = overlap_metrics(
                detection["bbox"], existing["bbox"]
            )

            if iou >= 0.48 or containment >= 0.76:
                duplicate = True
                break

        if not duplicate:
            kept.append(detection)

    return kept


# Mapa de calor
def draw_heatmap(output, bbox, heatmap):
    if heatmap is None:
        return

    x1, y1, x2, y2 = map(int, bbox)
    height, width = output.shape[:2]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))

    if x2 <= x1 or y2 <= y1:
        return

    hm = cv2.resize(
        heatmap, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC
    )
    minimum = float(np.min(hm))
    maximum = float(np.max(hm))

    if maximum <= minimum:
        return

    hm = ((hm - minimum) / (maximum - minimum) * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    roi = output[y1:y2, x1:x2]
    cv2.addWeighted(colored, 0.27, roi, 0.73, 0, roi)


# Inicialização do sistema
def main():
    if not DETECTOR_ENGINE.exists():
        raise RuntimeError("Detector TensorRT nao encontrado.")

    if not SEMANTIC_ENGINE.exists():
        raise RuntimeError("Semantic TensorRT nao encontrado.")

    if not ANOMALY_PATH.exists():
        raise RuntimeError("Anomaly memory V14 nao encontrada.")

    print()
    print("=" * 106)
    print("TCC_USP - PIPELINE V14.3.3 JETSON")
    print("=" * 106)
    print(
        "YOLO -> SEMANTIC HYSTERESIS -> APPEARANCE/MOTION TRACKER -> MATURE COUNT -> ANOMALY"
    )
    print()
    print("SEMANTIC:")
    print("  HARD + SOFT persistence + release hysteresis")
    print()
    print("COUNT:")
    print(f"  somente tracks H >= {COUNT_MIN_HITS}")
    print(f"  missed <= {COUNT_MAX_MISSED}")
    print()
    print("Q/ESC = sair")
    print("R = reset")

    # Carregamento dos modelos
    detector = TensorRTPanelDetector(
        DETECTOR_ENGINE,
        img_size=640,
        confidence=YOLO_CONF,
        iou_threshold=0.45,
        max_det=30,
    )
    proposal_detector = MultiScaleProposalV1431(
        detector,
        context_scale=0.68,
        sparse_proposal_threshold=2,
        fallback_stride=2,
        fusion_iou=0.50,
        fusion_containment=0.80,
    )
    verifier = TensorRTSemanticVerifier(SEMANTIC_ENGINE, threshold=0.46)
    low_information_veto = LowInformationVetoV1432(
        analysis_size=96,
        std_threshold=9.0,
        laplacian_threshold=16.0,
        edge_density_threshold=0.007,
        minimum_roi_side=24,
    )
    semantic_cache = SemanticCandidateCacheV1431(
        verifier,
        accepted_interval=6,
        rejected_interval=3,
        maximum_missing=18,
        ema_alpha=0.40,
    )
    tracker = AppearanceMotionTrackerV13(
        min_hits=3, max_missed=10, visible_ttl=2
    )
    count_manager = StableCountV141(
        mode_window=9,
        minimum_mode_support=0.55,
        increase_frames=5,
        decrease_frames=4,
        seen_confirmation_frames=18,
    )
    anomaly = JetsonAnomalyV1433(verifier, ANOMALY_PATH)

    # Preparação da sessão
    cap = open_camera()
    anomaly_cache = {}
    anomaly_histories = defaultdict(lambda: deque(maxlen=ANOMALY_HISTORY))
    frame_number = 0
    fps_smooth = 0.0
    show_hud = True
    passive_logger = PassiveExperimentLoggerV1431(
        ROOT / "runs" / "experiments_v1431"
    )
    passive_logger.start()
    count_state = count_manager.update(0)

    try:
        while True:
            # Aquisição de imagens
            ok, frame = cap.read()

            if not ok or frame is None:
                continue

            start = time.perf_counter()

            # Detecção de módulos
            proposal_result = proposal_detector.detect(frame, frame_number)
            raw_detections = proposal_result["detections"]

            # Filtragem de regiões
            low_info_result = low_information_veto.filter(frame, raw_detections)
            semantic_input = low_info_result["kept"]
            low_info_rejected = low_info_result["rejected"]

            # Verificação semântica
            semantic_records = semantic_cache.update(
                semantic_input, frame, frame_number, crop_bbox
            )
            semantic_candidates = [
                record for record in semantic_records
                if record["is_panel"] and record["embedding"] is not None
            ]
            semantic_rejected = [
                record for record in semantic_records if not record["is_panel"]
            ]
            semantic_candidates = deduplicate(semantic_candidates)

            # Rastreamento de objetos
            tracks = tracker.update(semantic_candidates)
            visible_confirmed = [
                track for track in tracks
                if track["confirmed"] and track["visible"]
            ]

            # Contagem de módulos
            mature_tracks = [
                track for track in visible_confirmed
                if track["hits"] >= COUNT_MIN_HITS
                and track["missed"] <= COUNT_MAX_MISSED
            ]
            raw_visible = len(visible_confirmed)
            mature_tracks_raw = list(mature_tracks)
            mature_tracks, duplicate_track_ids = deduplicate_mature_tracks(
                mature_tracks_raw,
                iou_threshold=0.42,
                containment_threshold=0.72,
            )
            raw_mature = len(mature_tracks)
            count_state = count_manager.update(raw_mature)
            current_panels = count_state["current"]
            seen_session = count_state["seen_session"]

            # Análise de anomalias
            mature_ids = {int(track["track_id"]) for track in mature_tracks}

            for track in mature_tracks:
                track_id = int(track["track_id"])

                if track["hits"] < 10:
                    continue

                should_run = (
                    track_id not in anomaly_cache
                    or frame_number % ANOMALY_INTERVAL == 0
                )

                if not should_run:
                    continue

                crop = crop_bbox(frame, track["bbox"])

                if crop is None:
                    continue

                result = anomaly.analyze(crop)

                if result["target"] not in ("INVALID", "ANOMALY_NOT_READY"):
                    anomaly_histories[track_id].append(float(result["score"]))
                    smooth_score = (
                        sum(anomaly_histories[track_id])
                        / len(anomaly_histories[track_id])
                    )
                    result["score_smoothed"] = float(smooth_score)
                    result["target"] = anomaly.classify_score(smooth_score)

                anomaly_cache[track_id] = result

            # Medição de desempenho
            elapsed = time.perf_counter() - start
            fps_now = 1.0 / elapsed if elapsed > 0 else 0.0

            if fps_smooth == 0:
                fps_smooth = fps_now
            else:
                fps_smooth = 0.90 * fps_smooth + 0.10 * fps_now

            # Registro experimental
            passive_logger.update(
                frame_number=frame_number,
                proposal_result=proposal_result,
                semantic_count=len(semantic_candidates),
                visible_tracks=visible_confirmed,
                mature_raw=mature_tracks_raw,
                mature_unique=mature_tracks,
                current=current_panels,
                seen=seen_session,
                fps=fps_smooth,
                anomaly_cache=anomaly_cache,
            )

            # Interface visual
            output = frame.copy()

            for detection in low_info_rejected:
                x1, y1, x2, y2 = map(int, detection["bbox"])
                cv2.rectangle(output, (x1, y1), (x2, y2), (150, 150, 150), 1)
                cv2.putText(
                    output,
                    "LOW_INFO",
                    (x1, max(14, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.32,
                    (170, 170, 170),
                    1,
                    cv2.LINE_AA,
                )

            for detection in semantic_rejected:
                x1, y1, x2, y2 = map(int, detection["bbox"])
                cv2.rectangle(output, (x1, y1), (x2, y2), (0, 0, 170), 2)
                cv2.putText(
                    output,
                    (
                        "NON_PV "
                        f"P:"
                        f"{detection['panel_probability']:.2f} "
                        f"R:"
                        f"{detection['panel_probability_raw']:.2f}"
                    ),
                    (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (0, 0, 255),
                    2,
                )

            # Classificação visual
            for track in tracks:
                if not track["visible"]:
                    continue

                track_id = int(track["track_id"])
                x1, y1, x2, y2 = map(int, track["bbox"])
                mature = track_id in mature_ids

                if mature:
                    result = anomaly_cache.get(track_id)

                    if track["hits"] < 10:
                        target = "ANOMALY_WARMUP"
                        score = 0.0
                    elif result is None:
                        target = "ANALISANDO"
                        score = 0.0
                    else:
                        target = result["target"]
                        score = float(
                            result.get("score_smoothed", result.get("score", 0.0))
                        )

                    if target == "CONFORME_VISUAL":
                        color = (0, 255, 0)
                    elif target == "INDETERMINADO":
                        color = (0, 255, 255)
                    elif target == "SUSPEITA_NAO_CONFORMIDADE":
                        color = (0, 165, 255)
                    else:
                        color = (0, 220, 120)

                    status = f"P{track_id} MATURE"

                elif track["confirmed"]:
                    color = (255, 255, 0)
                    status = f"P{track_id} TRACKING"
                    target = ""
                    score = 0.0
                else:
                    color = (180, 180, 0)
                    status = f"PENDING P{track_id}"
                    target = ""
                    score = 0.0

                cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
                cv2.putText(
                    output,
                    (
                        f"{status} "
                        f"PV:"
                        f"{track['panel_probability']:.2f} "
                        f"H:"
                        f"{track['hits']} "
                        f"M:"
                        f"{track['missed']}"
                    ),
                    (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.47,
                    color,
                    2,
                )

                if mature:
                    cv2.putText(
                        output,
                        f"{target} " f"A:" f"{score:.3f}",
                        (x1, min(output.shape[0] - 10, y2 + 22)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.44,
                        color,
                        2,
                    )

                    if target == "SUSPEITA_NAO_CONFORMIDADE" and result is not None:
                        draw_heatmap(output, track["bbox"], result.get("heatmap"))

            # Painel de indicadores
            if show_hud:
                line1 = (
                    f"CUR:{current_panels}  "
                    f"SEEN:{seen_session}  "
                    f"MATURE:{raw_mature}  "
                    f"PV:{len(semantic_candidates)}  "
                    f"FPS:{fps_smooth:.1f}"
                )
                fallback_text = "ON" if proposal_result["fallback_used"] else "OFF"
                line2 = (
                    f"YOLO B:"
                    f"{proposal_result['base_count']} "
                    f"C:"
                    f"{proposal_result['context_count']} "
                    f"F:"
                    f"{proposal_result['fused_count']}  "
                    f"CTX:{fallback_text}  "
                    f"LI:"
                    f"{len(low_info_rejected)}  "
                    f"PV H/S:"
                    f"{verifier.threshold:.2f}/"
                    f"{semantic_cache.soft_threshold:.2f}  "
                    f"ANOM:"
                    f"{anomaly.threshold_low:.2f}/"
                    f"{anomaly.threshold_high:.2f}"
                )
                overlay = output.copy()
                cv2.rectangle(
                    overlay, (6, 6), (min(output.shape[1] - 6, 920), 62), (0, 0, 0), -1
                )
                cv2.addWeighted(overlay, 0.58, output, 0.42, 0, output)
                cv2.putText(
                    output, line1, (14, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.49, (0, 255, 0), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    output, line2, (14, 52), cv2.FONT_HERSHEY_SIMPLEX,
                    0.41, (235, 235, 235), 1, cv2.LINE_AA,
                )

            cv2.imshow("TCC_USP - PIPELINE V14.3.3 JETSON", output)

            # Diagnóstico no terminal
            if frame_number % 30 == 0:
                verify_count = sum(
                    1 for record in semantic_records if not record["semantic_cached"]
                )
                cache_count = len(semantic_records) - verify_count
                print()
                print(
                    f"Frame "
                    f"{frame_number:5d} | "
                    f"YOLO "
                    f"{len(raw_detections):2d} "
                    f"(B"
                    f"{proposal_result['base_count']}/"
                    f"C"
                    f"{proposal_result['context_count']}) | "
                    f"SemanticPV "
                    f"{len(semantic_candidates):2d} | "
                    f"Visible "
                    f"{raw_visible:2d} | "
                    f"Mature "
                    f"{raw_mature:2d} | "
                    f"Current "
                    f"{current_panels:2d} | "
                    f"Seen "
                    f"{seen_session:2d} | "
                    f"Mode "
                    f"{count_state['mode']:2d} | "
                    f"Support "
                    f"{count_state['mode_support']:.2f} | "
                    f"Verify "
                    f"{verify_count:2d} | "
                    f"Cache "
                    f"{cache_count:2d} | "
                    f"FPS "
                    f"{fps_smooth:5.1f}"
                )

                if low_info_rejected:
                    print(f"  LOW_INFO rejected: " f"{len(low_info_rejected)}")

                    for rejected in low_info_rejected[:3]:
                        print(
                            "    "
                            f"STD="
                            f"{rejected['low_info_std']:.2f} | "
                            f"LAP="
                            f"{rejected['low_info_laplacian']:.2f} | "
                            f"EDGE="
                            f"{rejected['low_info_edge_density']:.4f}"
                        )

                for track in tracks:
                    if not track["visible"]:
                        continue

                    track_id = int(track["track_id"])
                    a = anomaly_cache.get(track_id, {})
                    print(
                        f"  P"
                        f"{track_id:02d} | "
                        f"PV="
                        f"{track['panel_probability']:.3f} | "
                        f"H="
                        f"{track['hits']:04d} | "
                        f"M="
                        f"{track['missed']:02d} | "
                        f"{'MATURE' if track_id in mature_ids else 'TRACKING'} | "
                        f"TARGET="
                        f"{a.get('target','-')} | "
                        f"A="
                        f"{a.get('score_smoothed',a.get('score',0)):.3f}"
                    )

            # Controle do programa
            frame_number += 1
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("h"), ord("H")):
                show_hud = not show_hud
                print(f"HUD: " f"{'ON' if show_hud else 'OFF'}")

            if key == 27 or key in (ord("q"), ord("Q")):
                break

            if key in (ord("r"), ord("R")):
                semantic_cache.reset()
                tracker.reset()
                count_manager.reset()
                anomaly_cache.clear()
                anomaly_histories.clear()
                count_state = count_manager.update(0)
                print()
                print("RESET COMPLETO")

    # Encerramento do sistema
    finally:
        cap.release()
        cv2.destroyAllWindows()
        passive_logger.finish()

    # Resumo da sessão
    print()
    print("=" * 106)
    print(f"RAW MATURE final   : " f"{raw_mature}")
    print(f"CURRENT final      : " f"{count_state['current']}")
    print(f"SEEN_SESSION final : " f"{count_state['seen_session']}")
    print(f"FPS final          : " f"{fps_smooth:.1f}")
    print("=" * 106)


if __name__ == "__main__":
    main()
