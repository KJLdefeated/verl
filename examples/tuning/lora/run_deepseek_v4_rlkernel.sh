#!/usr/bin/env bash
# GRPO + LoRA | DeepSeek-V4-Flash / V4.1-Flash | zero train-rollout log-prob mismatch
# Actor: RL-Kernel's `rlkernel` engine; rollout: vLLM with RL-Kernel's model plugin. Both run
# RL-Kernel's batch-invariant kernels, so training/rollout_logprobs_mismatch_count is 0 at every
# step. verl and vLLM are unmodified: RL-Kernel plugs in through model.external_lib (an
# EngineRegistry backend) and vLLM's worker classes. Guide: docs/advance/rl_kernel_zero_mismatch.md
#
#   MODEL_PATH=/models/DeepSeek-V4-Flash DATA=/data/dapo bash examples/tuning/lora/run_deepseek_v4_rlkernel.sh
#
# DATA holds train.parquet / test.parquet with a `prompt` column (e.g. DAPO-Math-17k, AIME).
# Defaults: one node of 8 x H200, the full model, expert parallel 8 in the actor and the rollout.

set -xeuo pipefail

# ---- user-adjustable ----
MODEL_PATH=${MODEL_PATH:?checkpoint directory}
DATA=${DATA:?directory with train.parquet / test.parquet}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

train_batch_size=${TRAIN_BATCH_SIZE:-32}
rollout_n=${ROLLOUT_N:-8}
max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_response_length=${MAX_RESPONSE_LENGTH:-2048}
max_model_len=$((max_prompt_length + max_response_length))
tokens_per_gpu=${TOKENS_PER_GPU:-8192}

lora_rank=${LORA_RANK:-16}
lora_alpha=${LORA_ALPHA:-32}
actor_lr=${ACTOR_LR:-1e-4}

actor_ep=${ACTOR_EP:-8}        # routed experts split over this many actor ranks
rollout_dp=${ROLLOUT_DP:-8}    # GPUs per vLLM replica (data-parallel attention, EP = DP)
graph=${GRAPH:-1}              # 1: CUDA graphs in the rollout's decode
total_steps=${TOTAL_STEPS:-100}

# ---- the RL-Kernel switch ----
# The checkpoint's architecture picks the family: dsv4 or dsv41.
family=dsv4
grep -q DeepseekV41ForCausalLM "$MODEL_PATH/config.json" && family=dsv41
worker=rl_engine.integrations.$family.vllm_worker
rlk=(
    "hydra.searchpath=[pkg://rl_engine.integrations.dsv4.verl_config]"
    model_engine=rlkernel
    actor_rollout_ref.model.external_lib=rl_engine.integrations.dsv4.verl_engine
    # The adapters live in RL-Kernel; model.lora_rank stays 0 (it would turn on vLLM's LoRA).
    actor_rollout_ref.actor.rlkernel.lora_rank=$lora_rank
    actor_rollout_ref.actor.rlkernel.lora_alpha=$lora_alpha
    actor_rollout_ref.actor.rlkernel.expert_parallel_size=$actor_ep
    actor_rollout_ref.actor.rlkernel.activation_recompute=True
    # The rollout loads the frozen base weights itself; only the BF16 adapters are synced.
    actor_rollout_ref.rollout.load_format=auto
    actor_rollout_ref.rollout.calculate_log_probs=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls=$worker.RlkWorker
    +actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=$worker.RlkWorkerExtension
    +actor_rollout_ref.rollout.engine_kwargs.vllm.enable_flashinfer_autotune=False
)
# E4M3 expert weights are expanded per call, not kept: the full model fits; same bytes.
export RL_KERNEL_DSV4_PERSIST_W8=0
if [[ $family == dsv41 ]]; then
    # vLLM keeps scheduling and caches and stays eager; GRAPH=1 is the plugin's decode graphs.
    export RL_KERNEL_DSV41_ROLLOUT=1 RL_KERNEL_DSV41_GRAPH=$graph
    enforce_eager=True
    gpu_util=${GPU_UTIL:-0.55}
    rlk+=(actor_rollout_ref.rollout.enable_prefix_caching=False
        actor_rollout_ref.actor.rlkernel.max_model_len=$max_model_len)
else
    # Adapters reserved at load, so the rollout's CUDA graphs read the synced weights.
    export RL_KERNEL_DSV4_ROLLOUT=1 RL_KERNEL_DSV4_LORA=$lora_rank,$lora_alpha
    # vLLM's batch-invariant DS4 indexer top-k (vLLM's csrc/ds4_bi_topk_extension.cu).
    export DS4_BI_TOPK_LIB=${DS4_BI_TOPK_LIB:?vLLM ds4_bi_topk library}
    export VLLM_BATCH_INVARIANT=1 VLLM_DS4_DECODE_KERNEL=sparse
    [[ $graph == 1 ]] && enforce_eager=False || enforce_eager=True
    gpu_util=${GPU_UTIL:-0.4}
    rlk+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=fp8)
fi

python3 -m verl.trainer.main_ppo \
    "${rlk[@]}" \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="$DATA/train.parquet" \
    data.val_files="$DATA/test.parquet" \
    data.prompt_key=prompt \
    data.train_batch_size=$train_batch_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.filter_overlong_prompts=False \
    data.truncation=left \
    data.trust_remote_code=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    +data.continuous_token.enable=True \
    +data.continuous_token.model_family=deepseek${family#ds} \
    reward.reward_manager.name=dapo \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.actor.optim.lr=$actor_lr \
    actor_rollout_ref.actor.optim.weight_decay=0 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$train_batch_size \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$tokens_per_gpu \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$tokens_per_gpu \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.data_parallel_size=$rollout_dp \
    actor_rollout_ref.rollout.expert_parallel_size=$rollout_dp \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_util \
    actor_rollout_ref.rollout.n=$rollout_n \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.max_model_len=$max_model_len \
    actor_rollout_ref.rollout.max_num_seqs=64 \
    actor_rollout_ref.rollout.enforce_eager=$enforce_eager \
    trainer.logger='["console"]' \
    trainer.project_name=verl_rlkernel_$family \
    trainer.experiment_name=grpo_lora_zero_mismatch \
    trainer.n_gpus_per_node=$NGPUS_PER_NODE \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.total_training_steps=$total_steps \
    trainer.total_epochs=1 \
    "$@"
