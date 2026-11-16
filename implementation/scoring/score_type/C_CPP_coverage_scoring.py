import os
import re
import time
import subprocess
import shutil

from implementation.scoring.scoring import Scoring

class CPPCCovScoring(Scoring):
    def __init__(self, max_coverage_loc,**kwargs):
        super().__init__(**kwargs)
        self.total_time = 1
        self.total_progs = 1
        corpus_path = f"{self.corpus_dir}/corpus_island_{self.island_idx}"
        os.makedirs(corpus_path, exist_ok=True)
        self.fuzzer_log_offset = 0
        self.last_record = (0, 0, 0) 
        self.max_coverage = 0
        self.max_coverage_loc = max_coverage_loc
        self.max_cov_path = os.path.join(os.getcwd(), f"max_coverage.txt")
        self.clang_fuzzer_path = kwargs.get("clang_fuzzer_path", "")
        self.start_fuzzer()

        if os.path.exists(self.max_cov_path):
            with open(self.max_cov_path, "r") as f:
                try:
                    self.max_coverage = int(f.read().strip())
                except ValueError:
                    self.max_coverage = 0
        else:
            with open(self.max_cov_path, "w") as f:
                f.write(str(self.max_coverage))

        
    def start_fuzzer(self):
        self.fuzzer_log_offset = 0

        corpus_dir_programs = f"{self.corpus_dir}/corpus_island_{self.island_idx}"
        command = [
            self.clang_fuzzer_path,
            corpus_dir_programs,
            "-max_len=10000",
            "-rss_limit_mb=8192"
        ]

        log_file = f"{self.corpus_dir}/log_{self.island_idx}.txt"
        with open(log_file, "w") as f:
            self.process = subprocess.Popen(command, stdout=f, stderr=f, text=True, bufsize=1)

        self.log_file = log_file

    def clear_log_file(self):
        pass

    def extract_coverage(self, filename: str, corpus_full_path: str = None):
        n_tries = 0
        last_coverage, last_functions, last_number = self.last_record
        
        output = ""
        filename_only = os.path.basename(filename)

        coverage_regex = re.compile(r"#(\d+)\s+NEW\s+cov:\s*(\d+)\s+ft:\s*(\d+)")

        while n_tries < 6: 
            if hasattr(self, 'process') and self.process and self.process.poll() is not None:
                
       
                base_dir = os.getcwd()
                crash_files = [f for f in os.listdir(base_dir) if f.startswith("crash-") or f.startswith("oom-")]
                
                if crash_files:
                     
                     archive_dir = os.path.join(base_dir, "crash_archive")
                     os.makedirs(archive_dir, exist_ok=True)
                     
                     for cf in crash_files:
                         crash_full_path = os.path.join(base_dir, cf)
                         try:
                             with open(crash_full_path, "rb") as f:
                                 crash_content = f.read()
                             
                             corpus_dir_path = f"{self.corpus_dir}/corpus_island_{self.island_idx}"
                             if os.path.exists(corpus_dir_path):
                                 files_removed = False
                                 
                                 all_files = [os.path.join(corpus_dir_path, f) for f in os.listdir(corpus_dir_path)]
                                 all_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)

                                 for cp_file_path in all_files:
                                     try:
                                         if not os.path.isfile(cp_file_path):
                                             continue
                                             
                                         with open(cp_file_path, "rb") as f_c:
                                             c_content = f_c.read()

                                         if c_content == crash_content:
                                             os.remove(cp_file_path)
                                             files_removed = True
                                             break 
                                     except Exception as e:
                                         print(f"⚠️ Error checking corpus file {os.path.basename(cp_file_path)}: {e}")
                                 
                                 if not files_removed and corpus_full_path and os.path.exists(corpus_full_path):
                                     print(f"⚠️ No exact content match found. Removing suspect file: {os.path.basename(corpus_full_path)}")
                                     try:
                                         os.remove(corpus_full_path)
                                     except:
                                         pass

                             shutil.move(crash_full_path, os.path.join(archive_dir, cf))
                             print(f"✅ Archived crash file: {cf} -> {archive_dir}")
                         except Exception as e:
                             print(f"❌ Error handling crash file {cf}: {e}")
                
    
                self.start_fuzzer()
                
                return last_coverage, last_functions, last_number

            with open(self.log_file, "r") as f:
                f.seek(self.fuzzer_log_offset)
                chunk = f.read()
                self.fuzzer_log_offset = f.tell()
            
            output += chunk
            
            if filename in output:
                 if f"NEW COVERAGE DISCOVERED with {filename}" in output:
                     
                     matches = coverage_regex.findall(output)
                     if matches:
                         new_number_str, new_cov_str, new_ft_str = matches[-1]
                         new_number = int(new_number_str)
                         new_coverage = int(new_cov_str)
                         new_functions = int(new_ft_str)
                         return new_coverage, new_functions, new_number
                     else:
                
                         return last_coverage, last_functions, last_number

                 elif f"No new coverage found for {filename}" in output:
            
                     return last_coverage, last_functions, last_number

            time.sleep(0.5)
            n_tries += 1


        return last_coverage, last_functions, last_number

    def update_score_tracker(self, new_cov, new_functions, new_number):

        last_coverage, last_functions, _ = self.last_record

        if new_cov > last_coverage or new_functions > last_functions:
            self.last_record = (new_cov, new_functions, new_number)
            return
        return 


    def get_score(self, file_name, program, use_incremental_score, value_time, **kwargs):
        last_coverage, last_functions, last_number = self.last_record

        corpus_path = f"{self.corpus_dir}/corpus_island_{self.island_idx}"
        log_file = self.log_file
        corpus_file_path = os.path.join(os.getcwd(), f"{corpus_path}/{file_name}")

        with open(self.log_file, "r") as f:
            f.seek(self.fuzzer_log_offset)
            self.fuzzer_log_offset = f.tell()

        with open(corpus_file_path, "w") as f:
            f.write(program)
            f.flush()
            os.fsync(f.fileno())

        
        
        time.sleep(0.65)
        expected_log_path = f"./implementation/corpus//corpus_island_{self.island_idx}/{file_name}"
        
        new_coverage, new_functions, new_number = self.extract_coverage(expected_log_path, corpus_file_path)
        with open(self.log_file, "w") as f:
            f.truncate(0)
            self.fuzzer_log_offset = 0
        
        delta_cov = new_coverage - last_coverage
        delta_ft = new_functions - last_functions
        
        score = delta_cov 

        self.update_score_tracker(new_coverage, new_functions, new_number)

        if new_coverage > self.max_coverage:
            self.max_coverage = new_coverage
            with self.max_coverage_loc:
                with open(self.max_cov_path, "w") as f:
                    f.write(str(self.max_coverage))

        print("Max coverage so far:", self.max_coverage)

        if use_incremental_score:
            C_max = max(self.max_coverage, 1)
            C = last_coverage

            t1 = 0.40 * C_max
            t2 = 0.60 * C_max
            t3 = 0.80 * C_max

            if C <= t1:
                multiplier = 1 + 4 * (C / t1)

            elif C <= t2:
                multiplier = 5 + 30 * ((C - t1) / (t2 - t1))

            elif C <= t3:
                multiplier = 35 + 65 * ((C - t2) / (t3 - t2))

            else:
                multiplier = 100

            score *= multiplier

        
        if value_time:
            time_value = kwargs.get("time_value", None)
            mean_prev = self.total_time / max(self.total_progs, 1)

            if time_value == -1 or time_value is None:
                time_value = mean_prev

            stabilizer = max(8 - mean_prev, 1)   # <-- clave
            multiplier = (time_value / max(mean_prev, 1e-9)) * stabilizer

            score *= multiplier

            self.total_time += time_value
            self.total_progs += 1


        return score, new_coverage
    
    def apply_penalty(self, score: float) -> float:
        return (score / 100) - 10
