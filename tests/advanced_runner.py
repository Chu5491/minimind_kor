"""
advanced_runner.py — 심화 트레이너 하나를 보상 모델 stub 과 함께 실행한다 (tests/smoke_advanced.py 가 subprocess 로 부른다)

사용: python tests/advanced_runner.py <트리 루트> <트레이너 .py 경로> [트레이너 인자 ...]

PPO · GRPO · agent RL 은 외부 보상 모델(internlm2-1_8b-reward)을 불러온다. 테스트에서는 내려받지 않고
응답 문자열만 보는 결정적 점수 함수(StubRewardModel)로 바꿔 끼운 뒤, 트레이너 파일을 __main__ 으로 그대로 실행한다.
"""
import sys
import runpy
import importlib


class StubRewardModel:
    """LMForRewardModel 과 같은 생성자 · get_score 를 가진 가짜 보상 모델."""

    def __init__(self, model_path, device='cpu', dtype=None):
        self.device = device

    def get_score(self, messages, response):
        # 대화 문맥(messages)은 보지 않는다: 보상 모델에 넣는 문장의 언어가 바뀌어도 점수가 같아야 비교할 수 있다
        return (sum(map(ord, response)) % 61) / 10.0 - 3.0  # [-3.0, 3.0], 실제 보상 모델의 clip 범위와 같다


if __name__ == '__main__':
    root, trainer_path = sys.argv[1], sys.argv[2]
    sys.path.insert(0, root)
    # 트레이너가 `from ... import LMForRewardModel` 을 실행하기 전에, 그 이름을 정의한 모듈의 것을 stub 으로 바꿔 둔다
    # (Phase 5c 부터 trainer/advanced/rl_utils.py, 그 전 코드(BASE_REV)에서는 trainer/trainer_utils.py 에 있다)
    for name in ('trainer.advanced.rl_utils', 'trainer.trainer_utils'):
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError:
            continue
        if hasattr(module, 'LMForRewardModel'):
            module.LMForRewardModel = StubRewardModel
    sys.argv = [trainer_path] + sys.argv[3:]
    runpy.run_path(trainer_path, run_name='__main__')
