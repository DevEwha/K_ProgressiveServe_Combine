#!/usr/bin/env python3
"""
Progressive Serving Chatbot
============================

Interactive chatbot with stage switching support
"""

import os
import sys
import json

# GPU 4번 사용
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# vLLM v1: 멀티프로세싱 비활성화 (모델 직접 접근 필요)
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm import LLM, SamplingParams
from vllm.model_executor.models.registry import ModelRegistry

# ============================================================================
# Configuration
# ============================================================================

# Import universal progressive model
sys.path.insert(0, "/home/devewha/K_combine_J/K_ProgressiveServe_Combine/progressive_serve")
from progressive_for_causal_lm import ProgressiveForCausalLM

MODELS = {
    "llama":   "/acpl-ssd30/7b_results/pruning/A",
    "mistral": "/home/devewha/entropy_routing/25_mistral_results/pruning/A",
}

STAGE_B_CHECKPOINTS = {
    "llama": "/acpl-ssd30/7b_results/pruning/checkpoints/stage2_layers_B.safetensors",
    "mistral": "/acpl-ssd30/25_mistral_results/pruning/bundles/stage2_layers_B.safetensors",
}

STAGE_C_CHECKPOINTS = {
    "llama": "/acpl-ssd30/7b_results/pruning/checkpoints/stage3_layers_C.safetensors",
    "mistral": "/acpl-ssd30/25_mistral_results/pruning/bundles/stage3_layers_C.safetensors",
}

# ============================================================================
# Helper Functions
# ============================================================================

def format_conversation(history, tokenizer):
    """
    대화 기록을 프롬프트 형식으로 변환
    tokenizer의 chat template을 사용하여 모델에 최적화된 형식으로 변환
    """
    if not history:
        return ""

    # 대화 기록을 chat format으로 변환
    messages = []
    for turn in history:
        messages.append({"role": "user", "content": turn['user']})
        if turn.get('assistant'):
            messages.append({"role": "assistant", "content": turn['assistant']})

    # tokenizer의 chat template 사용
    # add_generation_prompt=True: 마지막에 assistant 응답을 받을 수 있도록 프롬프트 추가
    try:
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        return formatted
    except Exception as e:
        # chat template이 없는 경우 fallback
        print(f"⚠️  Chat template not available, using simple format: {e}")
        formatted = []
        for turn in history:
            formatted.append(f"[INST] {turn['user']} [/INST]")
            if turn.get('assistant'):
                formatted.append(turn['assistant'])
        return " ".join(formatted) + " "


def switch_to_stage2(model, model_name):
    """Stage 2로 전환 (KV Cache 재계산)"""
    if model_name not in STAGE_B_CHECKPOINTS:
        print(f"❌ Stage 2 checkpoint not available for {model_name}")
        return False

    checkpoint = STAGE_B_CHECKPOINTS[model_name]
    print(f"\n{'='*60}")
    print(f"SWITCHING TO STAGE 2...")
    print(f"{'='*60}")

    # Prefetch and instant switch
    model.prefetch_stage2(checkpoint)
    model.advance_to_stage2_instant()

    print(f"✅ Switched to Stage 2")
    print(f"⚠️  KV Cache will be recalculated on next generation")
    return True


def switch_to_stage3(model, model_name):
    """Stage 3로 전환 (KV Cache 재계산)"""
    if model_name not in STAGE_C_CHECKPOINTS:
        print(f"❌ Stage 3 checkpoint not available for {model_name}")
        return False

    checkpoint = STAGE_C_CHECKPOINTS[model_name]
    print(f"\n{'='*60}")
    print(f"SWITCHING TO STAGE 3 (FULL MODEL)...")
    print(f"{'='*60}")

    # Prefetch and instant switch
    model.prefetch_stage3(checkpoint)
    model.advance_to_stage3_instant()

    print(f"✅ Switched to Stage 3 (Full Model)")
    print(f"⚠️  KV Cache will be recalculated on next generation")
    return True


def print_help():
    """도움말 출력"""
    print(f"\n{'='*60}")
    print("COMMANDS")
    print(f"{'='*60}")
    print("  /stage2    - Switch to Stage 2")
    print("  /stage3    - Switch to Stage 3 (Full Model)")
    print("  /status    - Show current model status")
    print("  /clear     - Clear conversation history")
    print("  /help      - Show this help message")
    print("  /exit      - Exit chatbot")
    print(f"{'='*60}\n")


# ============================================================================
# Main Chatbot
# ============================================================================

def main():
    # 모델 선택
    MODEL_NAME = "llama"  # 여기를 바꿔서 다른 모델 사용 가능
    MODEL_PATH = MODELS[MODEL_NAME]

    # 모델 등록
    with open(os.path.join(MODEL_PATH, "config.json")) as f:
        _arch = json.load(f)["architectures"][0]

    ModelRegistry.register_model(_arch, ProgressiveForCausalLM)
    print(f"✅ Registered ProgressiveForCausalLM as: {_arch}")

    # 모델 로드
    print(f"\n{'='*60}")
    print(f"Loading Model: {MODEL_NAME}")
    print(f"Path: {MODEL_PATH}")
    print(f"{'='*60}")

    llm = LLM(
        model=MODEL_PATH,
        trust_remote_code=True,
        gpu_memory_utilization=0.4,
        max_model_len=2048,
        enforce_eager=False,  # CUDA Graph 활성화
    )

    # 모델 직접 접근
    model = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.model

    # Tokenizer 가져오기 (chat template 사용)
    tokenizer = llm.llm_engine.tokenizer

    print(f"✅ {MODEL_NAME.upper()} model loaded at Stage 1")
    print(f"✅ Using chat template: {tokenizer.chat_template is not None}")

    # Sampling 파라미터
    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=512,
    )

    # 대화 기록
    conversation_history = []
    current_stage = 1

    # 시작 메시지
    print(f"\n{'='*60}")
    print(f"PROGRESSIVE SERVING CHATBOT - STAGE {current_stage}")
    print(f"{'='*60}")
    print("Type /help for commands, /exit to quit")
    print(f"{'='*60}\n")

    # 챗봇 루프
    while True:
        try:
            # 사용자 입력
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            # 명령어 처리
            if user_input.startswith('/'):
                command = user_input.lower()

                if command == '/exit':
                    print("\n👋 Goodbye!")
                    break

                elif command == '/help':
                    print_help()
                    continue

                elif command == '/clear':
                    conversation_history = []
                    print("✅ Conversation history cleared")
                    print("⚠️  KV Cache will be reset on next generation")
                    continue

                elif command == '/status':
                    stage_info = model.get_stage_info()
                    print(f"\n{'='*60}")
                    print("MODEL STATUS")
                    print(f"{'='*60}")
                    print(f"Model Type: {stage_info['model_type']}")
                    print(f"Current Stage: {stage_info['stage']}")
                    print(f"Active Layers: {len(stage_info['active_layers'])}")
                    print(f"Inactive Layers: {len(stage_info['inactive_layers'])}")
                    print(f"Progress: {stage_info['activation_progress']}")
                    print(f"Conversation Turns: {len(conversation_history)}")
                    print(f"{'='*60}")
                    continue

                elif command == '/stage2':
                    if current_stage >= 2:
                        print("⚠️  Already at Stage 2 or higher")
                        continue

                    if switch_to_stage2(model, MODEL_NAME):
                        current_stage = 2
                        print(f"\n{'='*60}")
                        print(f"NOW IN STAGE {current_stage}")
                        print(f"{'='*60}")
                        # 대화 기록 유지, KV Cache는 다음 생성 시 재계산됨
                    continue

                elif command == '/stage3':
                    if current_stage >= 3:
                        print("⚠️  Already at Stage 3")
                        continue

                    if switch_to_stage3(model, MODEL_NAME):
                        current_stage = 3
                        print(f"\n{'='*60}")
                        print(f"NOW IN STAGE {current_stage}")
                        print(f"{'='*60}")
                        # 대화 기록 유지, KV Cache는 다음 생성 시 재계산됨
                    continue

                else:
                    print(f"❌ Unknown command: {user_input}")
                    print("Type /help for available commands")
                    continue

            # 대화 기록에 사용자 입력 추가
            current_turn = {'user': user_input}
            conversation_history.append(current_turn)

            # 전체 대화를 프롬프트로 변환 (tokenizer의 chat template 사용)
            full_prompt = format_conversation(conversation_history, tokenizer)

            # 생성 (KV Cache 자동 활용)
            outputs = llm.generate([full_prompt], sampling_params)
            response = outputs[0].outputs[0].text.strip()

            # 응답 출력
            print(f"\nAssistant: {response}")

            # 대화 기록에 응답 추가
            current_turn['assistant'] = response

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
            continue


if __name__ == "__main__":
    main()
