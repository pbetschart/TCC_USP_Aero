# Padroniza as dimensões, os canais de cor e os valores dos pixels para a entrada da rede de verificação semântica.

# Importação das bibliotecas
import cv2
import numpy as np

# Parâmetros de normalização
IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32,
).reshape(
    3,
    1,
    1,
)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32,
).reshape(
    3,
    1,
    1,
)

# Ajuste de dimensões
def letterbox(
    image,
    size=224,
):

    height, width = image.shape[:2]

    if width <= 0 or height <= 0:
        return None

    scale = min(
        float(size) / float(width),
        float(size) / float(height),
    )

    new_width = max(
        1,
        int(round(width * scale)),
    )

    new_height = max(
        1,
        int(round(height * scale)),
    )

    interpolation = (
        cv2.INTER_AREA
        if scale < 1.0
        else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        image,
        (
            new_width,
            new_height,
        ),
        interpolation=interpolation,
    )

    canvas = np.full(
        (
            size,
            size,
            3,
        ),
        114,
        dtype=np.uint8,
    )

    x0 = (
        size - new_width
    ) // 2

    y0 = (
        size - new_height
    ) // 2

    canvas[
        y0:y0 + new_height,
        x0:x0 + new_width
    ] = resized

    return canvas

# Preparação da imagem
def preprocess(
    crop,
    grayscale=False,
):

    image = letterbox(
        crop,
        224,
    )

    if image is None:
        return None

    # Conversão de cores (A equalização do contraste favorece a análisede características locais sob diferentes condições de iluminação.)
    if grayscale:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(
                8,
                8,
            ),
        )

        gray = clahe.apply(
            gray
        )

        image = cv2.cvtColor(
            gray,
            cv2.COLOR_GRAY2RGB,
        )

    else:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

    # Normalização da imagem
    tensor = (
        image
        .astype(
            np.float32
        )
        .transpose(
            2,
            0,
            1,
        )
        /
        255.0
    )

    tensor = (
        tensor
        -
        IMAGENET_MEAN
    ) / IMAGENET_STD

    return np.ascontiguousarray(
        tensor[
            None,
            ...
        ],
        dtype=np.float32,
    )
