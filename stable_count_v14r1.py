# Estabiliza a contagem dos módulos fotovoltaicos utilizando
# o histórico de detecções e sua persistência temporal
# Importação de bibliotecas
from collections import Counter, deque

# Contagem de módulos
class StableCountV141:

    # Parâmetros da contagem
    def __init__(
        self,
        mode_window=9,
        minimum_mode_support=0.55,
        increase_frames=5,
        decrease_frames=4,
        seen_confirmation_frames=18,
    ):

        self.history = deque(
            maxlen=int(
                mode_window
            )
        )

        self.minimum_mode_support = float(
            minimum_mode_support
        )

        self.increase_frames = int(
            increase_frames
        )

        self.decrease_frames = int(
            decrease_frames
        )

        self.seen_confirmation_frames = int(
            seen_confirmation_frames
        )

        self.current = 0

        self.seen_session = 0

        self.transition_candidate = None

        self.transition_frames = 0

        self.seen_candidate = None

        self.seen_frames = 0

    # Reinício da contagem
    def reset(self):

        self.history.clear()

        self.current = 0

        self.seen_session = 0

        self.transition_candidate = None

        self.transition_frames = 0

        self.seen_candidate = None

        self.seen_frames = 0

    # Atualização da contagem
    def update(
        self,
        raw_count,
    ):

        raw_count = int(
            raw_count
        )

        self.history.append(
            raw_count
        )

        # Cálculo da moda
        counter = Counter(
            self.history
        )

        mode_value, occurrences = (
            counter.most_common(
                1
            )[0]
        )

        support = (
            occurrences
            /
            len(
                self.history
            )
        )

        if (
            mode_value
            != self.current

            and

            support
            >= self.minimum_mode_support
        ):

            if (
                self.transition_candidate
                ==
                mode_value
            ):

                self.transition_frames += 1

            else:

                self.transition_candidate = (
                    mode_value
                )

                self.transition_frames = 1

            required = (

                self.increase_frames

                if mode_value
                >
                self.current

                else

                self.decrease_frames
            )

            if (
                self.transition_frames
                >= required
            ):

                self.current = int(
                    mode_value
                )

                self.transition_candidate = None

                self.transition_frames = 0

        else:

            self.transition_candidate = None

            self.transition_frames = 0

        # Máximo da sessão
        if (
            self.current
            >
            self.seen_session
        ):

            if (
                self.seen_candidate
                ==
                self.current
            ):

                self.seen_frames += 1

            else:

                self.seen_candidate = (
                    self.current
                )

                self.seen_frames = 1

            if (
                self.seen_frames
                >=
                self.seen_confirmation_frames
            ):

                self.seen_session = (
                    self.current
                )

                self.seen_candidate = None

                self.seen_frames = 0

        else:

            self.seen_candidate = None

            self.seen_frames = 0

        return {

            "raw":
                raw_count,

            "mode":
                int(
                    mode_value
                ),

            "mode_support":
                float(
                    support
                ),

            "current":
                int(
                    self.current
                ),

            "seen_session":
                int(
                    self.seen_session
                ),
        }
