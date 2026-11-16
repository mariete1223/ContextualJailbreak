import os

from implementation.scoring.scoring import Scoring

class ZeroScoring(Scoring):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.total_time = 1
        self.total_progs = 1
        corpus_path = f"{self.corpus_dir}/corpus_island_{self.island_idx}"
        os.makedirs(corpus_path, exist_ok=True)
        self.fuzzer_log_offset = 0
        self.start_fuzzer()

    def start_fuzzer(self):
        return

    def clear_log_file(self):
        return


    def update_score_tracker(self, new_cov, new_number):
        return 


    def get_score(self, file_name, program, use_incremental_score, value_time, **kwargs):
        return 0, 0
    
    def apply_penalty(self, score: float) -> float:
        return 0
