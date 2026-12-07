from chunking.base import Chunk, Chunker, word_offsets


class DensitySnapChunker(Chunker):
    def __init__(
        self,
        window_words: int = 300,
        search_radius: int = 150,
        density_window: int = 20,
        sharpness_threshold: float = 0.3,
    ):
        self._window_words = window_words
        self._search_radius = search_radius
        self._density_window = density_window
        self._sharpness_threshold = sharpness_threshold

    def chunk(self, text: str) -> list[Chunk]:
        words = word_offsets(text)
        if not words:
            return []

        naive_cuts = []
        idx = self._window_words
        while idx < len(words):
            naive_cuts.append(words[idx - 1][1])
            idx += self._window_words

        if not naive_cuts:
            return [Chunk(text=text, start=0, end=len(text))] if text.strip() else []

        final_cuts = []
        prev_cut = 0
        for i, naive_pos in enumerate(naive_cuts):
            next_naive = naive_cuts[i + 1] if i + 1 < len(naive_cuts) else len(text)
            lower_bound = prev_cut + 1
            upper_bound = next_naive - 1
            snapped = self._snap(text, naive_pos, lower_bound, upper_bound)
            final_cuts.append(snapped)
            prev_cut = snapped

        boundaries = [0] + final_cuts + [len(text)]
        chunks = []
        for start, end in zip(boundaries, boundaries[1:]):
            piece = text[start:end]
            if piece.strip():
                chunks.append(Chunk(text=piece, start=start, end=end))
        return chunks

    def _snap(self, text: str, naive_pos: int, lower_bound: int, upper_bound: int) -> int:
        lo = max(lower_bound, naive_pos - self._search_radius)
        hi = min(upper_bound, naive_pos + self._search_radius)
        if hi <= lo:
            return naive_pos

        half = self._density_window // 2
        densities: dict[int, float] = {}
        for p in range(lo, hi):
            seg_start = max(0, p - half)
            seg_end = min(len(text), p + half)
            segment = text[seg_start:seg_end]
            if not segment:
                continue
            non_ws = sum(1 for ch in segment if not ch.isspace())
            densities[p] = non_ws / len(segment)

        if not densities:
            return naive_pos

        baseline = sum(densities.values()) / len(densities)
        if baseline == 0:
            return naive_pos

        best_pos = min(densities, key=densities.get)
        best_density = densities[best_pos]
        relative_drop = (baseline - best_density) / baseline

        return best_pos if relative_drop >= self._sharpness_threshold else naive_pos
