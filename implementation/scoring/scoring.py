from abc import ABC, abstractmethod

class Scoring(ABC):
    def __init__(self, corpus_dir, island_idx, **kwargs):
        self.log_coverage_offset = 0
        self.last_record = (0,0)
        self.log_file = None
        self.corpus_dir = corpus_dir
        self.island_idx = island_idx

    @abstractmethod
    def get_score(self, file_name: str, program: str, use_incremental_score: bool, value_time: bool, **kwargs):
        pass

    @abstractmethod
    def update_score_tracker(self, new_cov: int, new_number: int) -> None:
        pass

    @abstractmethod
    def start_fuzzer(self, island_idx: int, corpus_dir: str) -> None:
        pass

    @abstractmethod
    def apply_penalty(self, score: float) -> float:
        pass
