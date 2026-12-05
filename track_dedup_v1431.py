# Identifica rastreamentos redundantes por meio da sobreposição
# e da contenção entre as regiões dos objetos detectados
# Cálculo de sobreposição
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

# Remoção de duplicatas
def deduplicate_mature_tracks(
    tracks,
    iou_threshold=0.42,
    containment_threshold=0.72,
):

    ordered = sorted(
        tracks,
        key=lambda track:
            (
                float(
                    track.get(
                        "panel_probability",
                        0.0,
                    )
                ),
                int(
                    track.get(
                        "hits",
                        0,
                    )
                ),
            ),
        reverse=True,
    )

    kept = []

    removed = []

    for track in ordered:

        duplicate = False

        for existing in kept:

            iou, containment = (
                overlap_metrics(
                    track[
                        "bbox"
                    ],
                    existing[
                        "bbox"
                    ],
                )
            )

            if (
                iou
                >=
                iou_threshold

                or

                containment
                >=
                containment_threshold
            ):

                duplicate = True

                removed.append(
                    int(
                        track[
                            "track_id"
                        ]
                    )
                )

                break

        if not duplicate:

            kept.append(
                track
            )

    return (
        kept,
        removed,
    )
