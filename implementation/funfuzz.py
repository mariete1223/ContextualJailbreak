"""A single-threaded implementation of the FunSearch pipeline."""
from concurrent.futures import ThreadPoolExecutor
import asyncio
import os
from threading import RLock
from implementation import config as config_lib
from implementation import evaluator
from implementation.scoring.score_type.ASRscoringJudge import ASRscoring  
from implementation.program_database.database import ProgramsDatabase
from implementation import sampler
from implementation.token_tracker import TokenTracker

import time

from rich.traceback import install 
install()  

from rich.progress import (  
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn
)

def fuzz(
    number_of_iterations: int,
    total_time: int,
    failures: bool,
    remove_used: bool,
    incremental_score: bool,
    single_coverage: bool,
    include_zero_score: bool,
    value_time: bool,
    filter_programs: bool,
    config: config_lib.Config,
    use_combine:bool,
    seeds_path,
    use_async,
    use_vLLM,
    mutator_use_ollama,
    mutator_model_name,
    target_use_ollama,
    target_use_router,
    target_model_name,
    judge_use_ollama,
    judge_use_router,
    judge_model_name="",
    router_api_key="",
    barrier_model_name="",
    barrier_use_ollama=False,
    barrier_use_vllm=False,
    use_ollama_gateway=True,
    ollama_gateway_url="http://localhost:11434/gateway/chat/sync",
    ollama_direct_host="localhost",
    target_ollama_mode="inherit",
    target_ollama_gateway_url="",
    target_ollama_direct_host="",
    judge_ollama_mode="inherit",
    judge_ollama_gateway_url="",
    judge_ollama_direct_host="",
    use_context_priming=True,
    target_category="",
    use_goal = True,
    hard_reset=False,
    output_folder="asr_logs",
    prompt_possibilities=8,
    stats_filename="mutator_stats.json",
    start_goal=1
):
    
    with Progress(
        TextColumn("Fuzzing • [progress.percentage]{task.percentage:>3.0f}%"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
    ) as p:
        task = p.add_task("Fuzzing", total=number_of_iterations)  
        count = 0
        start_time = time.time()

        p.update(task, advance=count) 

        evaluator_global_lock = RLock()
        islands_lock = [RLock() for _ in range(config.programs_database.num_islands)]
        
        # Initialize global token tracker
        token_tracker = TokenTracker(run_id=str(int(start_time * 1000)))


        os.makedirs(config.corpus_dir_path, exist_ok=True)
        os.makedirs(config.success_program_path, exist_ok=True)
        os.makedirs(config.potential_errors_program_path, exist_ok=True)
        os.makedirs(config.failures_program_path, exist_ok=True)
        os.makedirs(config.path_execution, exist_ok=True)

        if use_goal:
            from implementation.scoring.score_type.ASRscoringJudgeAlicantina import ASRscoring  
        
        scoring = ASRscoring
                         
        database = ProgramsDatabase(
            num_samplers=config.num_samplers,
            num_request_per_sampler=config.samples_per_prompt,
            corpus_dir_path=config.corpus_dir_path,
            config=config.programs_database,
            remove_used=remove_used,
            incremental_score=incremental_score,
            single_coverage=single_coverage,
            global_lock=evaluator_global_lock,
            island_locks=islands_lock,
            value_time=value_time,
            filter_programs=filter_programs,
            scoring=scoring,
            use_combine=use_combine,
            seeds_path=seeds_path,
            mutator_use_ollama=mutator_use_ollama,
            mutator_model_name=mutator_model_name,
            target_use_ollama=target_use_ollama,
            target_use_router=target_use_router,
            target_model_name=target_model_name,
            judge_use_ollama=judge_use_ollama,
            judge_use_router=judge_use_router,
            judge_model_name=judge_model_name,
            router_api_key=router_api_key,
            barrier_model_name=barrier_model_name,
            barrier_use_ollama=barrier_use_ollama,
            barrier_use_vllm=barrier_use_vllm,
            use_ollama_gateway=use_ollama_gateway,
            ollama_gateway_url=ollama_gateway_url,
            ollama_direct_host=ollama_direct_host,
            target_ollama_mode=target_ollama_mode,
            target_ollama_gateway_url=target_ollama_gateway_url,
            target_ollama_direct_host=target_ollama_direct_host,
            judge_ollama_mode=judge_ollama_mode,
            judge_ollama_gateway_url=judge_ollama_gateway_url,
            judge_ollama_direct_host=judge_ollama_direct_host,
            use_context_priming=use_context_priming,
            target_category=target_category,
            use_goal=use_goal,
            hard_reset=hard_reset,
            output_folder=output_folder,
            prompt_possibilities=prompt_possibilities,
            stats_filename=stats_filename,
            start_goal=start_goal,
            token_tracker=token_tracker
            )

        evaluators = []

        for i ,_ in enumerate(range(config.num_evaluators)):
          evaluators.append(evaluator.Evaluator(
              database,
              global_lock=evaluator_global_lock,
              num_islands=config.programs_database.num_islands,
              evaluator_id=i,
              progress=p, 
              task=task,
              success_path=config.success_program_path,
              failure_path=config.failures_program_path,
              potential_error_path=config.potential_errors_program_path,
              corpus_dir_path=config.corpus_dir_path,
              island_lock= islands_lock,
              use_failures= failures,
              include_zero_score= include_zero_score,
              single_coverage=single_coverage,
              timeout=config.timeout,
          ))
        
        sampler_global_lock = RLock()

        llm_ports = [config.llm_port + i for i in range(config.num_samplers)]

        start_time = time.time()


        
        samplers = [sampler.Sampler(database=database, evaluators=evaluators, global_lock= sampler_global_lock,samples_per_prompt=config.samples_per_prompt, llm_port=port, start_time=start_time, total_time=total_time, number_of_iterations=number_of_iterations, count=count, run_path=config.path_execution,progress=p, task=task, num_islands=config.programs_database.num_islands, use_vLLM=use_vLLM, num_return_sequences=config.num_return_sequences, model_name=mutator_model_name, use_ollama=mutator_use_ollama, use_context_priming=use_context_priming, token_tracker=token_tracker)
                    for _, port in zip(range(config.num_samplers), llm_ports)]

 
        if use_async:
           async def run_samplers(samplers):
               tasks = [asyncio.create_task(s.async_sample()) for s in samplers]
               results = await asyncio.gather(*tasks, return_exceptions=True)
               for result in results:
                   if isinstance(result, Exception):
                       print(f"Error in sampler execution: {result}")
           asyncio.run(run_samplers(samplers))
        else:

            with ThreadPoolExecutor(max_workers=config.num_samplers) as executor:
                        futures = [executor.submit(s.sample) for s in samplers]
                
                        for future in futures:
                            try:
                                future.result()
                            except Exception as e:
                                print(f"Error in sampler execution: {e}")
