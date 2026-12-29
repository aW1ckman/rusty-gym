"""Presents a batch as a Gymnasium vector environment. Needs Gymnasium installed."""

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import Batch, BatchStep

try:
    from gymnasium import spaces, vector
    from gymnasium.vector.utils import batch_space
except ImportError as err:
    raise ImportError(
        "rusty_gym.gymnasium needs Gymnasium; install rusty-gym with the gymnasium extra"
    ) from err

__all__ = ["VectorEnv"]


class VectorEnv(vector.VectorEnv[NDArray[np.float32], ArrayLike, NDArray[Any]]):
    """Steps many copies of one environment through Gymnasium's vector interface.

    The arguments and errors are those of `Batch`, except that `autoreset` defaults to
    "next_step", as in Gymnasium's own vector environments. Every environment setting is optional
    and passed by keyword, `settings` shows them all with their values, and
    `VectorEnv(env, num_envs, **other.settings)` opens a batch like another one. A finished
    environment then returns its last observation, and restarts on the following step. That step
    ignores the action and gives a reward of 0 and no flags, so training must skip its row.

    With "same_step", the last observations are in `infos["final_obs"]`, as Gymnasium defines.
    Several of its wrappers, such as NormalizeObservation, refuse that mode, and it is slower.
    Before Gymnasium 1.4, RecordEpisodeStatistics miscounts episodes in that mode.
    """

    def __init__(
        self,
        env: str,
        num_envs: int,
        *,
        address: str | None = None,
        timeout: float = 30.0,
        autoreset: Literal["next_step", "same_step"] = "next_step",
        **settings: Any,
    ) -> None:
        self._batch = Batch(
            env, num_envs, address=address, timeout=timeout, autoreset=autoreset, **settings
        )
        self.num_envs = self._batch.env_count
        mode = (
            vector.AutoresetMode.NEXT_STEP
            if autoreset == "next_step"
            else vector.AutoresetMode.SAME_STEP
        )
        self.metadata = {"autoreset_mode": mode}
        self.single_observation_space = spaces.Box(
            self._batch.observation_low, self._batch.observation_high, dtype=np.float32
        )
        self.single_action_space = spaces.Discrete(self._batch.action_count)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    @property
    def settings(self) -> dict[str, Any]:
        """Every setting of the environment with its value, as a new dictionary."""
        return self._batch.settings

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Starts a new episode in every environment and returns the first observations.

        One seed covers the whole batch. Raises ValueError if `options` holds anything, because
        no environment has any and a batch cannot reset only some environments.
        """
        if options:
            raise ValueError(f"reset options {sorted(options)} are not supported; pass none")
        observations = self._batch.reset(seed)
        # Gymnasium takes only Python's own integers, and `Batch` takes NumPy's as well.
        super().reset(seed=None if seed is None else int(seed))
        return observations, {}

    def step(
        self, actions: ArrayLike
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.bool_],
        NDArray[np.bool_],
        dict[str, Any],
    ]:
        """Steps every environment with the matching action."""
        step = self._batch.step(np.asarray(actions))
        infos = {}
        if self._batch.autoreset == "same_step" and len(step.final_indices):
            infos = self._final_infos(step)
        return step.observations, step.rewards, step.terminated, step.truncated, infos

    def close_extras(self, **kwargs: Any) -> None:
        """Ends the batch. Call `close`, which calls this once."""
        # Gymnasium before 1.3 also closes an environment whose constructor failed.
        if hasattr(self, "_batch"):
            self._batch.close()

    def _final_infos(self, step: BatchStep) -> dict[str, Any]:
        final_obs = np.full(self.num_envs, None, dtype=object)
        for index, observation in zip(step.final_indices, step.final_observations, strict=True):
            final_obs[index] = observation
        finished = step.terminated | step.truncated
        return {
            "final_obs": final_obs,
            "_final_obs": finished,
            "final_info": {},
            "_final_info": finished.copy(),
        }
