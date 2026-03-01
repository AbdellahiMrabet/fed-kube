# Register the environment so we can create it with gym.make()
from gymnasium.envs.registration import register
register(
    id="flkubernetes/to-v0",
    entry_point="flkubernetes.envs:TaskOffloading",
    max_episode_steps=300,  # Prevent infinite episodes
)