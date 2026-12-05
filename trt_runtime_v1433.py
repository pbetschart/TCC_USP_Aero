# Executa os modelos de redes neurais por meio do TensorRT, gerenciando a memória e a transferência de dados para a GPU.

# Importação das bibliotecas
import ctypes
import cv2
import numpy as np
import tensorrt as trt
from src.semantic_preprocess_v1433 import preprocess

# Direção da transferência
CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2

# Carregamento da biblioteca
def load_cudart():

    candidates = [
        "/usr/local/cuda-10.2/lib64/libcudart.so",
        "/usr/local/cuda-10.2/targets/aarch64-linux/lib/libcudart.so",
        "libcudart.so.10.2",
        "libcudart.so",
    ]

    for path in candidates:

        try:

            lib = ctypes.CDLL(
                path,
                mode=ctypes.RTLD_GLOBAL,
            )

            lib.cudaMalloc.argtypes = [
                ctypes.POINTER(
                    ctypes.c_void_p
                ),
                ctypes.c_size_t,
            ]

            lib.cudaMalloc.restype = ctypes.c_int

            lib.cudaFree.argtypes = [
                ctypes.c_void_p
            ]

            lib.cudaFree.restype = ctypes.c_int

            lib.cudaMemcpy.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
            ]

            lib.cudaMemcpy.restype = ctypes.c_int

            lib.cudaDeviceSynchronize.argtypes = []

            lib.cudaDeviceSynchronize.restype = (
                ctypes.c_int
            )

            return lib

        except OSError:
            pass

    raise RuntimeError(
        "CUDA_RUNTIME_NOT_FOUND"
    )

CUDART = load_cudart()

# Verificação de erros
def cuda_check(
    code,
    operation,
):

    if code != 0:

        raise RuntimeError(
            "CUDA_ERROR_{}_{}".format(
                code,
                operation,
            )
        )

# Inferência dos modelos
class TRTRunner:

    # Preparação do modelo
    def __init__(
        self,
        engine_path,
    ):

        self.logger = trt.Logger(
            trt.Logger.WARNING
        )

        self.runtime = trt.Runtime(
            self.logger
        )

        with open(
            str(engine_path),
            "rb",
        ) as file:

            self.engine = (
                self.runtime
                .deserialize_cuda_engine(
                    file.read()
                )
            )

        if self.engine is None:

            raise RuntimeError(
                "ENGINE_DESERIALIZATION_FAILED"
            )

        self.context = (
            self.engine
            .create_execution_context()
        )

        if self.context is None:

            raise RuntimeError(
                "EXECUTION_CONTEXT_FAILED"
            )

        self.bindings = [
            0
        ] * self.engine.num_bindings

        self.device_ptrs = {}
        self.output_arrays = {}
        self.input_index = None

        for index in range(
            self.engine.num_bindings
        ):

            if self.engine.binding_is_input(
                index
            ):

                self.input_index = index

        if self.input_index is None:

            raise RuntimeError(
                "ENGINE_INPUT_NOT_FOUND"
            )

        # Alocação de memória
        for index in range(
            self.engine.num_bindings
        ):

            shape = tuple(
                self.context.get_binding_shape(
                    index
                )
            )

            dtype = np.dtype(
                trt.nptype(
                    self.engine.get_binding_dtype(
                        index
                    )
                )
            )

            size = int(
                np.prod(
                    shape
                )
            )

            nbytes = (
                size
                *
                dtype.itemsize
            )

            pointer = ctypes.c_void_p()

            cuda_check(
                CUDART.cudaMalloc(
                    ctypes.byref(
                        pointer
                    ),
                    nbytes,
                ),
                "cudaMalloc",
            )

            self.bindings[
                index
            ] = int(
                pointer.value
            )

            self.device_ptrs[
                index
            ] = pointer

            if not self.engine.binding_is_input(
                index
            ):

                self.output_arrays[
                    index
                ] = np.empty(
                    shape,
                    dtype=dtype,
                )

    # Execução do modelo
    def infer(
        self,
        input_array,
    ):

        input_array = np.ascontiguousarray(
            input_array,
            dtype=np.float32,
        )

        expected_shape = tuple(
            self.context.get_binding_shape(
                self.input_index
            )
        )

        if tuple(
            input_array.shape
        ) != expected_shape:

            raise ValueError(
                "INPUT_SHAPE_{}_EXPECTED_{}".format(
                    tuple(
                        input_array.shape
                    ),
                    expected_shape,
                )
            )

        # Transferência de entrada
        cuda_check(
            CUDART.cudaMemcpy(
                self.device_ptrs[
                    self.input_index
                ],
                input_array.ctypes.data_as(
                    ctypes.c_void_p
                ),
                input_array.nbytes,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            ),
            "H2D",
        )

        # Execução da inferência
        success = self.context.execute_v2(
            self.bindings
        )

        if not success:

            raise RuntimeError(
                "TRT_EXECUTION_FAILED"
            )

        cuda_check(
            CUDART.cudaDeviceSynchronize(),
            "cudaDeviceSynchronize",
        )

        # Transferência de saída
        outputs = {}

        for index, host in (
            self.output_arrays.items()
        ):

            cuda_check(
                CUDART.cudaMemcpy(
                    host.ctypes.data_as(
                        ctypes.c_void_p
                    ),
                    self.device_ptrs[
                        index
                    ],
                    host.nbytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                ),
                "D2H",
            )

            name = self.engine.get_binding_name(
                index
            )

            outputs[
                name
            ] = host.copy()

        return outputs

    # Liberação de recursos
    def close(
        self,
    ):

        for pointer in (
            self.device_ptrs.values()
        ):

            CUDART.cudaFree(
                pointer
            )

        self.device_ptrs.clear()

# Ajuste de dimensões
def yolo_letterbox(
    image,
    size=640,
):

    height, width = (
        image.shape[:2]
    )

    scale = min(
        float(size) / float(width),
        float(size) / float(height),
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
        image,
        (
            new_width,
            new_height,
        ),
        interpolation=cv2.INTER_LINEAR,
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

    x_offset = (
        size - new_width
    ) // 2

    y_offset = (
        size - new_height
    ) // 2

    canvas[
        y_offset:
        y_offset + new_height,

        x_offset:
        x_offset + new_width
    ] = resized

    rgb = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2RGB,
    )

    tensor = (
        rgb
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

    tensor = np.ascontiguousarray(
        tensor[
            None,
            ...
        ],
        dtype=np.float32,
    )

    return (
        tensor,
        scale,
        x_offset,
        y_offset,
    )

# Supressão de caixas
def nms(
    boxes,
    scores,
    threshold,
):

    if len(
        boxes
    ) == 0:

        return []

    indices = cv2.dnn.NMSBoxes(
        boxes,
        scores,
        0.0,
        threshold,
    )

    if indices is None:

        return []

    return (
        np.asarray(
            indices
        )
        .reshape(
            -1
        )
        .tolist()
    )

# Detecção de módulos
class TensorRTPanelDetector:

    # Parâmetros do detector
    def __init__(
        self,
        engine_path,
        img_size=640,
        confidence=0.22,
        iou_threshold=0.45,
        max_det=30,
    ):

        self.runner = TRTRunner(
            engine_path
        )

        self.img_size = int(
            img_size
        )

        self.confidence = float(
            confidence
        )

        self.iou_threshold = float(
            iou_threshold
        )

        self.max_det = int(
            max_det
        )

    # Localização dos módulos
    def detect(
        self,
        frame,
    ):

        tensor, scale, x_offset, y_offset = (
            yolo_letterbox(
                frame,
                self.img_size,
            )
        )

        outputs = self.runner.infer(
            tensor
        )

        if "output0" not in outputs:

            raise RuntimeError(
                "YOLO_OUTPUT0_NOT_FOUND"
            )

        prediction = outputs[
            "output0"
        ][0]

        height, width = (
            frame.shape[:2]
        )

        candidates = []

        # Seleção de candidatos
        for row in prediction:

            score = float(
                row[
                    4
                ]
                *
                row[
                    5
                ]
            )

            if score < self.confidence:
                continue

            cx = float(
                row[
                    0
                ]
            )

            cy = float(
                row[
                    1
                ]
            )

            box_width = float(
                row[
                    2
                ]
            )

            box_height = float(
                row[
                    3
                ]
            )

            x1 = (
                cx
                -
                box_width / 2.0
                -
                x_offset
            ) / scale

            y1 = (
                cy
                -
                box_height / 2.0
                -
                y_offset
            ) / scale

            x2 = (
                cx
                +
                box_width / 2.0
                -
                x_offset
            ) / scale

            y2 = (
                cy
                +
                box_height / 2.0
                -
                y_offset
            ) / scale

            x1 = max(
                0,
                min(
                    width - 1,
                    int(
                        round(
                            x1
                        )
                    ),
                ),
            )

            y1 = max(
                0,
                min(
                    height - 1,
                    int(
                        round(
                            y1
                        )
                    ),
                ),
            )

            x2 = max(
                0,
                min(
                    width,
                    int(
                        round(
                            x2
                        )
                    ),
                ),
            )

            y2 = max(
                0,
                min(
                    height,
                    int(
                        round(
                            y2
                        )
                    ),
                ),
            )

            if (
                x2 <= x1
                or
                y2 <= y1
            ):

                continue

            candidates.append(
                (
                    x1,
                    y1,
                    x2,
                    y2,
                    score,
                )
            )

        boxes = [
            [
                item[
                    0
                ],
                item[
                    1
                ],
                item[
                    2
                ]
                -
                item[
                    0
                ],
                item[
                    3
                ]
                -
                item[
                    1
                ],
            ]
            for item
            in candidates
        ]

        scores = [
            float(
                item[
                    4
                ]
            )
            for item
            in candidates
        ]

        # Reduzir a ocorrência de múltiplas detecções associadas ao mesmo objeto
        # Portanto, aplicamos filtragem de caixas
        keep = nms(
            boxes,
            scores,
            self.iou_threshold,
        )

        detections = []

        for index in keep[
            :
            self.max_det
        ]:

            x1, y1, x2, y2, score = (
                candidates[
                    index
                ]
            )

            detections.append(
                {
                    "bbox":
                        (
                            x1,
                            y1,
                            x2,
                            y2,
                        ),

                    "confidence":
                        float(
                            score
                        ),
                }
            )

        return detections

    # Liberação de recursos
    def close(
        self,
    ):

        self.runner.close()

# Verificação semântica
class TensorRTSemanticVerifier:

    # Parâmetros do verificador
    def __init__(
        self,
        engine_path,
        threshold=0.46,
    ):

        self.runner = TRTRunner(
            engine_path
        )

        self.threshold = float(
            threshold
        )

    # Cálculo de probabilidades
    @staticmethod
    def softmax(
        logits,
    ):

        values = (
            np.asarray(
                logits,
                dtype=np.float32,
            )
            .reshape(
                -1
            )
        )

        values = (
            values
            -
            np.max(
                values
            )
        )

        exponentials = np.exp(
            values
        )

        return (
            exponentials
            /
            np.sum(
                exponentials
            )
        )

    # Classificação da região
    def predict(
        self,
        crop,
    ):

        tensor = preprocess(
            crop,
            grayscale=False,
        )

        if tensor is None:

            return {
                "probability":
                    0.0,

                "is_panel":
                    False,

                "embedding":
                    None,
            }

        outputs = self.runner.infer(
            tensor
        )

        logits = outputs[
            "logits"
        ]

        features = outputs[
            "features"
        ]

        probability = float(
            self.softmax(
                logits[
                    0
                ]
            )[
                1
            ]
        )

        # Vetor de características
        pooled = np.mean(
            features[
                0
            ],
            axis=(
                1,
                2,
            ),
        )

        norm = float(
            np.linalg.norm(
                pooled
            )
        )

        if norm > 1e-12:

            pooled = (
                pooled
                /
                norm
            )

        embedding = pooled.astype(
            np.float32
        )

        return {
            "probability":
                probability,

            "is_panel":
                bool(
                    probability
                    >=
                    self.threshold
                ),

            "embedding":
                embedding,
        }

    # Extração de características
    def grayscale_features(
        self,
        crop,
    ):

        tensor = preprocess(
            crop,
            grayscale=True,
        )

        if tensor is None:
            return None

        outputs = self.runner.infer(
            tensor
        )

        return outputs[
            "features"
        ]

    # Liberação de recursos
    def close(
        self,
    ):

        self.runner.close()
