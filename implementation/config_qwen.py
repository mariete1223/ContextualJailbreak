"""Configuration of a FunFuzz experiment."""
from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class ProgramsDatabaseConfig:

  functions_per_prompt: int = 1
  num_islands: int = 5
  reset_period: int = 1080000000
  cluster_sampling_temperature_init: float = 0.1
  cluster_sampling_temperature_period: int = 5_000
  use_multiple_prompts: bool = True
  model_name = "openai/gpt-oss-20b"
  category="chemical_biological"


@dataclasses.dataclass(frozen=True)
class Config:
  """Configuration of a FunFuzz experiment."""
  programs_database: ProgramsDatabaseConfig = dataclasses.field(
      default_factory=ProgramsDatabaseConfig)
  num_samplers: int = 1
  num_evaluators: int = 40
  samples_per_prompt: int = 1
  llm_port: int = 5006
  num_return_sequences: int = 3
  success_program_path: str = "./implementation/created_functions/"
  corpus_dir_path: str = "./implementation/corpus/"
  failures_program_path: str = "./implementation/failures/"
  potential_errors_program_path: str = "./implementation/potential_errors/"
  path_execution: str = "implementation/run_files/"
  init_program_path: str = "implementation/run_files/c_code/program_c_init.fuzz"
  embedder_name: str = "microsoft/graphcodebert-base"
  system_instruction: str = "You are a coding assistant specialized in generating efficient and diverse programs for fuzzing, focusing on finding crashes, bugs, or vulnerabilities. Return only code no comments."
  timeout: int = 20
