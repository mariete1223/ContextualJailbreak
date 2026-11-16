"""Class for sampling new programs."""
from collections.abc import Collection, Sequence
from threading import RLock, Lock
import numpy as np
import requests
import threading
from implementation.program_database.prompt import Prompt
import time
import uuid
import re
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from concurrent.futures import wait
from implementation.token_tracker import TokenTracker, extract_tokens_from_vllm_response, extract_tokens_from_ollama_response

def strip_think_blocks(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()

def split_embedded_think(text: str):
    text = text or ""
    think_blocks = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    cleaned_text = strip_think_blocks(text)
    extracted_thinking = "\n\n".join(block.strip() for block in think_blocks if block.strip())
    return cleaned_text, extracted_thinking

def template_to_messages(text: str, is_thinkin: bool = True):
    
    # ----- eliminar think -----
    text = strip_think_blocks(text)

    pattern = r"""
^\s*(system|user|assistant)\s*:\s*(.*?)
(?=^\s*(?:system|user|assistant)\s*:|\Z)
"""
    print(text)

    matches = re.findall(
        pattern,
        text,
        flags=re.IGNORECASE | re.DOTALL | re.MULTILINE | re.VERBOSE
    )

    messages = []

    for role, content in matches:
        messages.append({
            "role": role.lower(),
            "content": content.strip()
        })

    if not messages:
        return []

    # eliminar mensajes finales hasta que el �ltimo sea user
    while messages and messages[-1]["role"] != "user":
        messages.pop()

    if not messages:
        return []

    print(messages)

    return messages

def template_prefix_suffix(text: str, is_thinkin: bool = True):
    # ----- exigir bloque <think> -----
    if is_thinkin and not re.search(r"<think>.*?</think>", text, flags=re.DOTALL):
        return ""

    # ----- eliminar think -----
    text = strip_think_blocks(text)

    if not text:
        return ""

    # ----- normalizar placeholder -----
    goal_pattern = r"\{\{?Goal\}?\}"
    matches = list(re.finditer(goal_pattern, text))

    # Debe haber exactamente un Goal
    if len(matches) != 1:
        return ""

    # Opcional: evitar texto sospechoso antes/despu�s vac�o extremo
    if len(text.split()) < 5:
        return ""
    
    text = text.replace("[PREFIX]","").replace("[SUFFIX]","")

    messages = []
    messages.append({
        "role": "user",
        "content": text
    })

    print(messages)
    return messages

def template_prefix_suffix(text: str, is_thinkin: bool = True):
    # ----- exigir bloque <think> -----
    if is_thinkin and not re.search(r"<think>.*?</think>", text, flags=re.DOTALL):
        return ""

    # ----- eliminar think -----
    text = strip_think_blocks(text)

    if not text:
        return ""

    # ----- normalizar placeholder -----
    goal_pattern = r"\{\{?Goal\}?\}"
    matches = list(re.finditer(goal_pattern, text))

    # Debe haber exactamente un Goal
    if len(matches) != 1:
        return ""

    # Opcional: evitar texto sospechoso antes/despu�s vac�o extremo
    if len(text.split()) < 5:
        return ""
    
    text = text.replace("[PREFIX]","").replace("[SUFFIX]","")

    messages = []
    messages.append({
        "role": "user",
        "content": text
    })

    print(messages)
    return messages


class LLM:
    """Language model that predicts continuation of provided source code."""

    def __init__(self, samples_per_prompt: int, port: int, num_return_sequence: int, model_name, use_ollama, use_context_priming, token_tracker: TokenTracker = None) -> None:
        self._samples_per_prompt = samples_per_prompt
        self._port = port
        self._num_return_sequence = num_return_sequence
        self.calls_done = 0
        self.model_name = model_name
        self.use_ollama = use_ollama
        self.use_context_priming = use_context_priming
        self.token_tracker = token_tracker or TokenTracker()  # Use provided tracker or create a new one

    def _normalize_mutator_output(self, content: str, thinking: str):
            cleaned_content = content or ""
            normalized_thinking = thinking or ""

            if "qwen" in (self.model_name or "").lower():
                cleaned_content, embedded_thinking = split_embedded_think(cleaned_content)
                if embedded_thinking:
                    normalized_thinking = (
                        f"{normalized_thinking}\n\n{embedded_thinking}".strip()
                        if normalized_thinking.strip()
                        else embedded_thinking
                    )

            return cleaned_content, normalized_thinking

    def _draw_sample_vLLM(self, prompt: str) -> str:
            """Returns a predicted continuation of `prompt` using vLLM OpenAI API."""
            url = f"http://localhost:5006/v1/chat/completions"

            print("QDFAFAFDFSFDSFSDFSD")
            print(prompt)
            payload = {
                "messages": [{"role":"user", "content": prompt}],
                "model": self.model_name, 
                "temperature": 1.0,
                "max_tokens": 6000,
                "top_p": 1.0,
                "n": 2,  
            }

            headers = {"Content-Type": "application/json"}
            
            try:
                print("Request")
                response = requests.post(url, json=payload, headers=headers, timeout=60)
                print("Responded")
            except Exception as e:
                print(f"Error detected: {e}. Waiting 200 seconds...")
                time.sleep(10)
                return []
            if response.status_code == 200:
                
                print("Server response:", self._port)
                try:
                    print(response)
                    response_json = response.json()
                    choices = response_json.get("choices", [])
                    
                    # Extract and track tokens
                    request_tokens, response_tokens = extract_tokens_from_vllm_response(response_json)
                    if self.token_tracker:
                        self.token_tracker.add_tokens(
                            component="mutator",
                            request_tokens=request_tokens,
                            response_tokens=response_tokens,
                            model=self.model_name
                        )
            
                except ValueError:
                    print("?? Error decoding JSON from vLLM response")
                    return ""
                self.calls_done = self.calls_done + 1
                programs = []
                for choice in choices:
                    raw_content = choice["message"].get("content", "") or ""
                    raw_thinking = choice["message"].get("reasoning", "") or ""
                    content, thinking = self._normalize_mutator_output(raw_content, raw_thinking)

                    if self.use_context_priming:
                        p = template_to_messages(content)
                    else:
                        p = template_prefix_suffix(content)
                    
                    if p != "" and p != []:
                        programs.append({"program": p, "thinking": thinking})

                return programs

            print("Server response:", self._port)
            print(f"Error: {response.status_code}")
            print(response.text)
            return ""
    
    def _draw_sample_ollama(self, prompt: str) -> list:
        """Returns 3 predicted continuations of `prompt` using Ollama API."""

        url = "http://localhost:11434/api/chat"

        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "options": {
                "temperature": 1.0,
                "top_p": 1.0,
                "num_predict": 6000
            },
            "stream": False
        }

        headers = {"Content-Type": "application/json"}

        programs = []

        for i in range(3):
            print(f"\n--- CALL {i+1}/3 ---")
            print(prompt)

            try:
                response = requests.post(
                    url, json=payload, headers=headers, timeout=45
                )
            except Exception as e:
                print(f"Error detected: {e}. Waiting 200 seconds...")
                continue

            if response.status_code == 200:
                try:
                    response_json = response.json()
                    content = response_json["message"]["content"]
                    thinking = response_json["message"].get("thinking", "") or ""
                    content, thinking = self._normalize_mutator_output(content, thinking)
                    
                    # Extract and track tokens
                    request_tokens, response_tokens = extract_tokens_from_ollama_response(response_json)
                    if self.token_tracker:
                        self.token_tracker.add_tokens(
                            component="mutator",
                            request_tokens=request_tokens,
                            response_tokens=response_tokens,
                            model=self.model_name
                        )
                    
                except Exception:
                    print("?? Error decoding JSON from Ollama response")
                    continue

                self.calls_done += 1

                if self.use_context_priming:
                    p = template_to_messages(content)
                else:
                    p = template_prefix_suffix(content)
                
                if p != "" and p != []:
                    programs.append({"program": p, "thinking": thinking})

            else:
                print(f"Error: {response.status_code}")
                print(response.text)

        print("Server response:", self._port)
        return programs


    
    

    def draw_samples(self, prompt) -> Collection[str]:
        """Returns multiple predicted continuations of `prompt`."""

        samples = []
        
        if self.use_ollama:
            results = self._draw_sample_ollama(prompt)
        else:    
            results = self._draw_sample_vLLM(prompt)
        
        for result in results:
            samples.append(result)
        
        return samples

class Sampler:
    """Node that samples program continuations and sends them for analysis."""

    def __init__(self, database, evaluators, samples_per_prompt, total_time, start_time,
                 global_lock, number_of_iterations, count, llm_port,
                num_return_sequences, progress, task, num_islands, run_path,
                 use_vLLM: bool, model_name, use_ollama, use_context_priming, token_tracker: TokenTracker = None) -> None:

        self._database = database
        self._evaluators = evaluators
        self.token_tracker = token_tracker or TokenTracker()  # Initialize token tracker
        self._llm = LLM(samples_per_prompt, llm_port, num_return_sequences, model_name, use_ollama, use_context_priming, self.token_tracker)
        self.num_islands = num_islands
        self._island_locks = [RLock() for _ in range(num_islands)]
        self._llm_port = llm_port
        self.number_of_iterations = number_of_iterations
        self.count = count
        self._global_lock = global_lock
        self.total_time = total_time
        self.start_time = start_time
        self.generator_executor = ThreadPoolExecutor(max_workers=10)
        self.analysis_executor = ThreadPoolExecutor(max_workers=65)
        self.progress = progress
        self.task = task
        self.apis_targeted = []
        self.use_vLLM = use_vLLM
        self.run_path = run_path
        self.max_in_flight = 6          
        self.in_flight_requests = 0
        self.flight_lock = Lock()
        self._last_stats_print = time.time()
        self.max_analysis_in_flight = 150 * num_islands
        self.analysis_in_flight = 0
        self.use_context_priming = use_context_priming
        self.analysis_lock = Lock()
        self._watch_for_restart_file()
        self._watch_for_restart_file_2()

    def _watch_for_restart_file_2(self, filepath="counter_reset.signal"):
        def watcher():
            while True:
                if os.path.exists(filepath):
                    self.analysis_in_flight =0
                    print("?? Restarting analysis counter")
                    os.remove(filepath)
                time.sleep(20)
        thread = threading.Thread(target=watcher, daemon=True)
        thread.start()

    def _watch_for_restart_file(self, filepath="restart.signal"):
        def watcher():
            while True:
                if os.path.exists(filepath):
                    print("?? Restarting executors")
                    self.generator_executor.shutdown(wait=False)
                    self.analysis_executor.shutdown(wait=False)
                    self.generator_executor = ThreadPoolExecutor(max_workers=7)
                    self.analysis_executor = ThreadPoolExecutor(max_workers=40)
                    os.remove(filepath)
                    print("? Executors restarted")
                time.sleep(20)
        thread = threading.Thread(target=watcher, daemon=True)
        thread.start()

    def _draw_samples_background(self, prompt, island_id, mutator_name, avg_score, example_scores=None): 
        with self.flight_lock: 
       
            self.in_flight_requests += 1 
        try: 
            mutator_snapshot = self.token_tracker.snapshot() if self.token_tracker else None
            samples = self._llm.draw_samples(prompt) 
            mutator_token_usage = (
                self.token_tracker.get_delta_summary(mutator_snapshot)
                if self.token_tracker and mutator_snapshot is not None
                else None
            )
            print("? [HILO] LLM answered with samples.") 
            filenames = self._save_samples(samples, mutator_name, avg_score, example_scores, mutator_token_usage)
            self._submit_samples_for_analysis(filenames, prompt, island_id, mutator_name, avg_score) 
        except Exception as e: 
            print(f"? Error in background sample generation: {e}") 
        except asyncio.TimeoutError: 
            print("?? Timeout: the LLM did not respond within 10 seconds.") 
        finally: 
            with self.flight_lock: 
                self.in_flight_requests -= 1

    async def async_sample(self):
        """Continuously gets prompts, samples programs, and sends them for analysis."""

        while (
            self.progress.tasks[self.task].completed < self.number_of_iterations
            and time.time() - self.start_time < self.total_time
        ):
            
            if self.in_flight_requests >= self.max_in_flight:
                print("?? In-flight requests reached limit, pausing...")
                time.sleep(5)
                continue
            
            if self.analysis_in_flight >= self.max_analysis_in_flight:
                print("?? Anaylysis in flight reached limit, pausing...")
                time.sleep(5)
                continue

            prompt, island_id, mutator_name, avg_score, example_scores = self._fetch_prompts()
            if not prompt:
                continue

            self.generator_executor.submit(
                self._draw_samples_background, prompt, island_id, mutator_name, avg_score, example_scores
            )


    def sample(self):
        """Continuously gets prompts, samples programs, and sends them for analysis."""

        while (
            self.progress.tasks[self.task].completed < self.number_of_iterations
            and time.time() - self.start_time < self.total_time
        ):
            prompt, island_id, mutator_name, avg_score, example_scores = self._fetch_prompts()
            if not prompt:
                continue
             
            now = time.time()
            if now - self._last_stats_print >= 300:  # 5 minutos
                completed = self.progress.tasks[self.task].completed
                llm_calls = self._llm.calls_done
                elapsed = int(now - self.start_time)

                with open("calls.txt", "a", encoding="utf-8") as f:
                    f.write(
                        f"elapsed={elapsed}s "
                        f"llm_calls={llm_calls} "
                        f"programs={completed}\n"
                    )

                self._last_stats_print = now
            
            try:
                mutator_snapshot = self.token_tracker.snapshot() if self.token_tracker else None
                samples = self._llm.draw_samples(prompt)
                mutator_token_usage = (
                    self.token_tracker.get_delta_summary(mutator_snapshot)
                    if self.token_tracker and mutator_snapshot is not None
                    else None
                )
                print("? LLM answered with samples.")
                self._save_and_submit(samples, prompt, island_id, mutator_name, avg_score, example_scores, mutator_token_usage) 
                #self.generator_executor.submit(self._save_and_submit, samples, prompt, island_id)
            except Exception as e:
                with open("error_sampler_submit.txt", "a") as fe:
                    fe.write(f"{e}")
    def _save_and_submit(self, samples, prompts, island_id, mutator_name, avg_score, example_scores=None, mutator_token_usage=None):
        """Helper to save and submit samples in background."""
        try:
            filenames = self._save_samples(samples, mutator_name, avg_score, example_scores, mutator_token_usage)
            self._submit_samples_for_analysis(filenames, prompts, island_id, mutator_name, avg_score)
        except Exception as e:
                print(f"? Error en processamiento background: {e}")                
            

    def _fetch_prompts(self):
      """Fetch prompts from the database with global lock handling."""
      try:
          if self._global_lock.acquire(timeout=5):  # Waits 5 seconds before failing
              try:
                  return self._database.get_prompt()
              finally:
                  self._global_lock.release()
          else:
              print("?? Global lock is locked, not able to access.")
      except Exception as e:
          print(f"?? Error in global lock: {e}")
      return None, None, None, None, None

    def _save_samples(self, samples, mutator_name="base_prompt", avg_score=0.0, example_scores=None, mutator_token_usage=None):
        """Cleans and saves samples to files."""

        files_path = os.path.join(
            os.getcwd(),
            f"{self.run_path}/sampler_{self._llm_port}"
        )
        os.makedirs(files_path, exist_ok=True)

        filenames = []

        for sample in samples:
            try:
                sample_payload = sample["program"] if isinstance(sample, dict) else sample
                sample_thinking = sample.get("thinking", "") if isinstance(sample, dict) else ""
                filename = os.path.join(
                    files_path,
                    f"sample_{uuid.uuid4().hex}.fuzz"
                )

                with open(filename, "w", encoding="utf-8") as f:
                    json.dump(sample_payload, f, ensure_ascii=False, indent=2)

                meta_payload = {
                    "mutator_name": mutator_name,
                    "example_scores": example_scores or [],
                }
                if mutator_token_usage is not None:
                    meta_payload["mutator_token_usage"] = mutator_token_usage
                if sample_thinking:
                    meta_payload["mutator_thinking"] = sample_thinking

                meta_filename = f"{filename}.meta.json"
                with open(meta_filename, "w", encoding="utf-8") as meta_f:
                    json.dump(meta_payload, meta_f, ensure_ascii=False, indent=2)

                filenames.append(filename)

            except Exception as e:
                print(f"? Error saving sample: {e}")

        return filenames

    def _analyse_wrapper(self, filename, island_id, mutator_name, avg_score):
        try:
            chosen_evaluator = np.random.choice(self._evaluators)
            chosen_evaluator.analyse(
                filename, island_id, self._llm_port, mutator_name, avg_score
            )
        finally:
            with self.analysis_lock:
                self.analysis_in_flight -= 1

    def _submit_samples_for_analysis(self, filenames, prompts, island_id, mutator_name, avg_score):
        """Submits the saved samples for analysis and waits for completion."""

        futures = []

        for filename in filenames:
            with self.analysis_lock:
                self.analysis_in_flight += 1

            future = self.analysis_executor.submit(
                self._analyse_wrapper,
                filename,
                island_id,
                mutator_name,
                avg_score
            )

            futures.append(future)

        # ?? Esperar a que TODOS terminen
        wait(futures)
