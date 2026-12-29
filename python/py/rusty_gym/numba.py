"""Environments written as plain Python functions and compiled with Numba.

Needs Numba installed (install rusty-gym with the numba extra).
"""

from __future__ import annotations

import collections
import dataclasses
import keyword
import math
import types as py_types
import typing
import weakref
from typing import Any, Callable, Literal

import numpy as np

from ._native import MAX_OBSERVATION_PARTS, CompiledEnvironment, Space

try:
    import numba
    from numba import carray, cfunc, njit, types
    from numba.core.caching import NullCache
    from numba.core.compiler_lock import global_compiler_lock
    from numba.core.dispatcher import Dispatcher
except ImportError as err:
    raise ImportError(
        "rusty_gym.numba needs Numba; install rusty-gym with the numba extra"
    ) from err

__all__ = ["Environment", "RuleError", "check_environment", "integers", "normal", "uniform"]

# `Batch` and `VectorEnv` take settings beside these arguments.
_RESERVED_NAMES = {"env", "count", "num_envs", "address", "timeout", "autoreset"}
_U32_MAX = 2**32 - 1
_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1
_F32_MAX = float(np.finfo(np.float32).max)

_OUTCOME_DTYPE = np.dtype(
    [
        ("reward", np.float32),
        ("terminated", np.uint8),
        ("truncated", np.uint8),
        ("finished", np.uint8),
    ],
    align=True,
)

_ScalarKind = Literal["int", "float", "bool"]
_SCALAR_MAP: dict[type, _ScalarKind] = {int: "int", float: "float", bool: "bool"}
_SCALAR_DTYPE: dict[_ScalarKind, type[np.generic]] = {
    "int": np.int64,
    "float": np.float32,
    "bool": np.bool_,
}
_SCALAR_EXPECTED: dict[_ScalarKind, str] = {
    "int": "a whole number",
    "float": "a number",
    "bool": "a boolean",
}


@njit(inline="always")
def _next_u64(rng: np.ndarray) -> np.uint64:
    """Advances a 4-word Xoshiro256++ state and returns the next uint64."""
    s0 = rng[0]
    s1 = rng[1]
    s2 = rng[2]
    s3 = rng[3]

    sum03 = np.uint64(s0 + s3)
    result = np.uint64(((sum03 << np.uint64(23)) | (sum03 >> np.uint64(41))) + s0)

    t = np.uint64(s1 << np.uint64(17))
    s2 = np.uint64(s2 ^ s0)
    s3 = np.uint64(s3 ^ s1)
    s1 = np.uint64(s1 ^ s2)
    s0 = np.uint64(s0 ^ s3)
    s2 = np.uint64(s2 ^ t)
    s3 = np.uint64((s3 << np.uint64(45)) | (s3 >> np.uint64(19)))

    rng[0] = s0
    rng[1] = s1
    rng[2] = s2
    rng[3] = s3
    return result


@njit(inline="always")
def uniform(rng: np.ndarray, low: float, high: float) -> float:
    """Draws a real number from `low` up to but not including `high`, or `low` if they are equal.

    Raises ValueError if `low` is above `high` or either is NaN.
    """
    low_f = np.float64(low)
    high_f = np.float64(high)
    if not (low_f <= high_f):
        raise ValueError("low must be at most high")
    u = np.float64(_next_u64(rng) >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    value = low_f + u * (high_f - low_f)
    # Rounding can reach `high`.
    if value >= high_f:
        value = np.nextafter(high_f, low_f)
    return value


@njit(inline="always")
def integers(rng: np.ndarray, low: int, high: int) -> int:
    """Draws a whole number uniformly from [low, high) without modulo bias.

    Raises ValueError unless low < high.
    """
    low_i = np.int64(low)
    high_i = np.int64(high)
    if low_i >= high_i:
        raise ValueError("low must be less than high")
    span = np.uint64(high_i) - np.uint64(low_i)
    threshold = np.uint64(np.uint64(~span) + np.uint64(1)) % span
    while True:
        draw = _next_u64(rng)
        if draw >= threshold:
            return np.int64(np.uint64(low_i) + (draw % span))


@njit(inline="always")
def normal(rng: np.ndarray, mean: float = 0.0, deviation: float = 1.0) -> float:
    """Draws a float64 from a normal distribution with `mean` and `deviation`.

    Raises ValueError if `deviation` is negative or NaN.
    """
    mean_f = np.float64(mean)
    dev_f = np.float64(deviation)
    if not (dev_f >= 0.0):
        raise ValueError("deviation must be at least 0")
    while True:
        u1 = np.float64(_next_u64(rng) >> np.uint64(11)) * (2.0 / 9007199254740992.0) - 1.0
        u2 = np.float64(_next_u64(rng) >> np.uint64(11)) * (2.0 / 9007199254740992.0) - 1.0
        s = u1 * u1 + u2 * u2
        if 0.0 < s < 1.0:
            scale = math.sqrt(-2.0 * math.log(s) / s)
            return mean_f + dev_f * (u1 * scale)


@dataclasses.dataclass(frozen=True)
class _TupleSpec:
    elements: tuple[_ScalarKind, ...] | None
    repeat: _ScalarKind | None


@dataclasses.dataclass(frozen=True)
class _SettingSpec:
    name: str
    kind: _ScalarKind | _TupleSpec
    optional: bool

    def expected(self, *, allow_none: bool) -> str:
        if isinstance(self.kind, _TupleSpec):
            if self.kind.elements is not None:
                inner = ", ".join(_SCALAR_EXPECTED[item] for item in self.kind.elements)
                base = f"a tuple of ({inner})"
            else:
                assert self.kind.repeat is not None
                base = f"a tuple of {_SCALAR_EXPECTED[self.kind.repeat]} values"
        else:
            base = _SCALAR_EXPECTED[self.kind]
        if allow_none and self.optional:
            return f"{base} or None"
        return base


def _is_valid_field_name(name: str) -> bool:
    return name.isidentifier() and not keyword.iskeyword(name) and not name.startswith("_")


def _parse_setting_annotation(field_name: str, annotation: Any) -> _SettingSpec:
    optional = False
    inner = annotation
    origin = typing.get_origin(inner)
    if origin is py_types.UnionType or origin is typing.Union:
        args = typing.get_args(inner)
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) != 1 or len(args) != 2:
            raise TypeError(
                f"setting {field_name!r} has unsupported type {annotation!r}; "
                "use int, float, bool, a tuple of those, or one with | None"
            )
        optional = True
        inner = non_none[0]
        origin = typing.get_origin(inner)

    if inner in _SCALAR_MAP:
        return _SettingSpec(field_name, _SCALAR_MAP[inner], optional)

    if origin is tuple:
        args = typing.get_args(inner)
        if not args or args == ((),):
            raise TypeError(
                f"setting {field_name!r} has unsupported type {annotation!r}; "
                "give the element types of the tuple"
            )
        if len(args) == 2 and args[1] is Ellipsis:
            if args[0] not in _SCALAR_MAP:
                raise TypeError(
                    f"setting {field_name!r} has unsupported type {annotation!r}; "
                    "tuple elements must be int, float or bool"
                )
            return _SettingSpec(
                field_name,
                _TupleSpec(elements=None, repeat=_SCALAR_MAP[args[0]]),
                optional,
            )
        elements: list[_ScalarKind] = []
        for arg in args:
            if arg not in _SCALAR_MAP:
                raise TypeError(
                    f"setting {field_name!r} has unsupported type {annotation!r}; "
                    "tuple elements must be int, float or bool"
                )
            elements.append(_SCALAR_MAP[arg])
        return _SettingSpec(
            field_name,
            _TupleSpec(elements=tuple(elements), repeat=None),
            optional,
        )

    raise TypeError(
        f"setting {field_name!r} has unsupported type {annotation!r}; "
        "use int, float, bool, a tuple of those, or one with | None"
    )


def _parse_settings_class(settings_cls: type) -> list[_SettingSpec]:
    if not isinstance(settings_cls, type) or not dataclasses.is_dataclass(settings_cls):
        raise TypeError("settings must be a dataclass type or None")
    hints = typing.get_type_hints(settings_cls)
    specs: list[_SettingSpec] = []
    for field in dataclasses.fields(settings_cls):
        if not field.init:
            raise ValueError(f"setting {field.name!r} must be an init field with a default")
        if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
            raise ValueError(f"setting {field.name!r} must have a default")
        if not _is_valid_field_name(field.name):
            raise ValueError(
                f"setting name {field.name!r} cannot be used as a field name; "
                "use a valid Python identifier that does not start with '_'"
            )
        if field.name in _RESERVED_NAMES:
            raise ValueError(
                f"setting name {field.name!r} is an argument of Batch or VectorEnv; use another name"
            )
        if field.name not in hints:
            raise TypeError(
                f"setting {field.name!r} has no type annotation; "
                "annotate it with int, float, bool, a tuple of those, or one with | None"
            )
        specs.append(_parse_setting_annotation(field.name, hints[field.name]))
    return specs


def _unwrap_scalar(value: Any) -> Any:
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _wrong_type(name: str, expected: str) -> TypeError:
    return TypeError(f"{name} has the wrong type; pass {expected}")


def _validate_scalar(name: str, kind: _ScalarKind, value: Any, expected: str) -> Any:
    unwrapped = _unwrap_scalar(value)
    if kind == "bool":
        if isinstance(unwrapped, bool):
            return unwrapped
        raise _wrong_type(name, expected)
    if isinstance(unwrapped, bool):
        raise _wrong_type(name, expected)
    if kind == "int":
        if not isinstance(unwrapped, int):
            raise _wrong_type(name, expected)
        if not (_I64_MIN <= unwrapped <= _I64_MAX):
            raise ValueError(
                f"{name} is {unwrapped}, which is out of range; "
                f"use a whole number between {_I64_MIN} and {_I64_MAX}"
            )
        return unwrapped
    # kind == "float"
    if not isinstance(unwrapped, (int, float)):
        raise _wrong_type(name, expected)
    try:
        as_float = float(unwrapped)
    except OverflowError as err:
        raise ValueError(
            f"{name} is {value}, which overflows float32; use a number within float32 range"
        ) from err
    if math.isfinite(as_float) and abs(as_float) > _F32_MAX:
        raise ValueError(
            f"{name} is {value}, which overflows float32; use a number within float32 range"
        )
    return as_float


def _validate_setting_value(spec: _SettingSpec, value: Any, *, allow_none: bool) -> Any:
    expected = spec.expected(allow_none=allow_none)
    if value is None:
        if allow_none and spec.optional:
            return None
        if not allow_none and spec.optional:
            raise ValueError(
                f"setting {spec.name!r} is still None after __post_init__; set a value for it"
            )
        raise _wrong_type(spec.name, expected)

    if not isinstance(spec.kind, _TupleSpec):
        return _validate_scalar(spec.name, spec.kind, value, expected)

    if isinstance(value, (str, bytes, bytearray, dict)):
        raise _wrong_type(spec.name, expected)
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise _wrong_type(spec.name, expected)
        items = list(value)
    elif isinstance(value, (tuple, list)):
        items = list(value)
    else:
        raise _wrong_type(spec.name, expected)

    if spec.kind.elements is not None:
        if len(items) != len(spec.kind.elements):
            raise ValueError(
                f"{spec.name} must have {len(spec.kind.elements)} values, got {len(items)}"
            )
        return tuple(
            _validate_scalar(spec.name, elem_kind, item, expected)
            for elem_kind, item in zip(spec.kind.elements, items, strict=True)
        )

    assert spec.kind.repeat is not None
    return tuple(_validate_scalar(spec.name, spec.kind.repeat, item, expected) for item in items)


def _pack_settings(
    specs: list[_SettingSpec], resolved: dict[str, Any]
) -> tuple[tuple[Any, ...], np.dtype[Any], bytes, list[tuple[str, tuple[int, ...] | int]]]:
    """Builds the settings layout key, aligned NumPy record dtype, bytes and field mapping."""
    layout_items: list[tuple[str, Any]] = []
    dtype_fields: list[tuple[str, type[np.generic]]] = []
    field_map: list[tuple[str, tuple[int, ...] | int]] = []
    flat_values: list[Any] = []

    for spec in specs:
        value = resolved[spec.name]
        if isinstance(spec.kind, _TupleSpec):
            if spec.kind.elements is not None:
                elem_kinds = spec.kind.elements
            else:
                assert spec.kind.repeat is not None
                elem_kinds = (spec.kind.repeat,) * len(value)
            indices: list[int] = []
            for elem_kind, elem in zip(elem_kinds, value, strict=True):
                idx = len(dtype_fields)
                dtype_fields.append((f"f{idx}", _SCALAR_DTYPE[elem_kind]))
                flat_values.append(_SCALAR_DTYPE[elem_kind](elem))
                indices.append(idx)
            layout_items.append((spec.name, elem_kinds))
            field_map.append((spec.name, tuple(indices)))
        else:
            idx = len(dtype_fields)
            dtype_fields.append((f"f{idx}", _SCALAR_DTYPE[spec.kind]))
            flat_values.append(_SCALAR_DTYPE[spec.kind](value))
            layout_items.append((spec.name, spec.kind))
            field_map.append((spec.name, idx))

    if not dtype_fields:
        settings_dtype = np.dtype([("dummy", np.uint8)], align=True)
        return tuple(layout_items), settings_dtype, b"\x00", field_map

    settings_dtype = np.dtype(dtype_fields, align=True)
    record = np.zeros(1, dtype=settings_dtype)
    for idx, val in enumerate(flat_values):
        record[0][f"f{idx}"] = val
    return tuple(layout_items), settings_dtype, record.tobytes(), field_map


def _validate_state_dtype(fields: Any) -> np.dtype[Any]:
    try:
        dtype = np.dtype(fields, align=True)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"state is not a valid structured NumPy dtype: {err}; "
            "pass a list of (name, dtype[, shape]) fields"
        ) from err
    if not dtype.names or dtype.fields is None:
        raise ValueError("state must be a structured dtype with at least one field")
    for name in dtype.names:
        field_dtype = dtype.fields[name][0]
        if field_dtype.subdtype is not None:
            base_dtype, sub_shape = field_dtype.subdtype
            if any(dim == 0 for dim in sub_shape):
                raise ValueError(
                    f"state field {name!r} has an empty array shape {sub_shape}; "
                    "use positive dimensions"
                )
        else:
            base_dtype = field_dtype
        if (
            base_dtype.names is not None
            or base_dtype.kind not in ("b", "i", "u", "f")
            or base_dtype.itemsize > 8
            or not base_dtype.isnative
        ):
            raise ValueError(
                f"state field {name!r} has unsupported dtype {field_dtype}; "
                "use a boolean, whole number or real number of at most 8 bytes, "
                "or a fixed-size array of one"
            )
    if dtype.itemsize == 0:
        raise ValueError("state must have non-zero size")
    return dtype


def _validate_observation_space(raw: Any) -> tuple[bool, list[tuple[str, Space]]]:
    if isinstance(raw, Space):
        return True, [("observation", raw)]
    if isinstance(raw, dict):
        if not raw:
            raise ValueError("observation_space must have at least one part")
        parts: list[tuple[str, Space]] = []
        for name, space in raw.items():
            if not isinstance(name, str):
                raise TypeError(f"observation part name {name!r} must be a string")
            if not _is_valid_field_name(name):
                raise ValueError(
                    f"observation part name {name!r} cannot be used as a field name; "
                    "use a valid Python identifier that does not start with '_'"
                )
            if not isinstance(space, Space):
                raise TypeError(f"observation part {name!r} must be a Space")
            parts.append((name, space))
        if len(parts) > MAX_OBSERVATION_PARTS:
            raise ValueError(
                f"observation space has {len(parts)} parts, which exceeds the limit of "
                f"{MAX_OBSERVATION_PARTS}; combine parts into at most {MAX_OBSERVATION_PARTS}"
            )
        return False, parts
    raise TypeError(
        "observation_space must be a Space, a dict of Spaces, or a function returning one"
    )


def _validate_action_space(raw: Any) -> Space:
    if not isinstance(raw, Space):
        raise TypeError("action_space must be a Space or a function returning one")
    if raw.kind == "discrete" or (raw.kind == "real" and len(raw.shape) == 1):
        return raw
    raise ValueError(
        "action space must be discrete or one-dimensional real; "
        "pass Space.discrete(...) or Space.real((n,), ...)"
    )


def _code_names(code: py_types.CodeType) -> set[str]:
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, py_types.CodeType):
            names.update(_code_names(const))
    return names


def _reachable_dispatchers(roots: list[Any]) -> list[Dispatcher]:
    """Finds Numba dispatchers reachable from `roots`, ordered innermost first."""
    visited: set[int] = set()
    post_order: list[Dispatcher] = []

    def walk(fn: Any) -> None:
        fn_id = id(fn)
        if fn_id in visited:
            return
        visited.add(fn_id)
        py_func = fn.py_func if isinstance(fn, Dispatcher) else fn
        code = getattr(py_func, "__code__", None)
        if isinstance(code, py_types.CodeType):
            names = _code_names(code)
            candidates: list[Any] = []
            globals_dict = getattr(py_func, "__globals__", None)
            if isinstance(globals_dict, dict):
                for name in names:
                    if name in globals_dict:
                        candidates.append(globals_dict[name])
            closure = getattr(py_func, "__closure__", None)
            if closure:
                for cell in closure:
                    try:
                        candidates.append(cell.cell_contents)
                    except ValueError:
                        pass
            seen_modules: set[int] = set()
            while candidates:
                obj = candidates.pop()
                if isinstance(obj, Dispatcher):
                    walk(obj)
                elif isinstance(obj, py_types.ModuleType):
                    if id(obj) in seen_modules:
                        continue
                    seen_modules.add(id(obj))
                    for name in names:
                        attr = getattr(obj, name, None)
                        if isinstance(attr, (Dispatcher, py_types.ModuleType)):
                            candidates.append(attr)
        if isinstance(fn, Dispatcher):
            post_order.append(fn)

    for root in roots:
        walk(root)
    return post_order


# The signatures of each helper that were compiled with bounds checks, so that opening another shape
# does not compile them again. Used only while holding the compiler lock.
_checked_signatures: weakref.WeakKeyDictionary[Dispatcher, set[Any]] = weakref.WeakKeyDictionary()


def _format_settings_expr(field_map: list[tuple[str, tuple[int, ...] | int]]) -> str:
    args: list[str] = []
    for _name, target in field_map:
        if isinstance(target, tuple):
            if len(target) == 0:
                args.append("()")
            elif len(target) == 1:
                args.append(f"(raw_settings.f{target[0]},)")
            else:
                elems = ", ".join(f"raw_settings.f{idx}" for idx in target)
                args.append(f"({elems})")
        else:
            args.append(f"raw_settings.f{target}")
    return f"SettingsTuple({', '.join(args)})"


def _format_observation_expr(single_obs: bool, parts: list[tuple[str, Space]]) -> str:
    part_exprs: list[str] = []
    for index, (_name, space) in enumerate(parts):
        if space.kind == "real":
            part_exprs.append(f"carray(parts[{index}], {space.shape!r}, np.float32)")
        elif space.kind == "byte":
            part_exprs.append(f"carray(parts[{index}], {space.shape!r}, np.uint8)")
        elif space.kind == "discrete":
            part_exprs.append(f"carray(parts[{index}], (1,), np.uint32)")
        else:
            raise ValueError(f"unsupported space kind {space.kind!r}")
    if single_obs:
        return part_exprs[0]
    return f"ObservationTuple({', '.join(part_exprs)})"


def _compile_error(
    env_name: str,
    fn_name: str,
    state_dtype: np.dtype[Any],
    err: Exception,
) -> TypeError:
    if isinstance(err, KeyError):
        missing = err.args[0] if err.args else str(err)
        fields = ", ".join(state_dtype.names or ())
        return TypeError(
            f'cannot compile {fn_name} of "{env_name}": '
            f"state has no field {missing!r}; available fields are {fields}"
        )
    hint = (
        "return the reward, terminated and truncated from every path. " if fn_name == "step" else ""
    )
    return TypeError(f'cannot compile {fn_name} of "{env_name}": {hint}{err}')


class Environment:
    """An environment written as Python functions and compiled with Numba when a batch opens.

    Pass an instance to `Batch` or `VectorEnv` in place of a built-in environment name.
    """

    def __init__(
        self,
        name: str,
        *,
        state: Any,
        observation_space: Space | dict[str, Space] | Callable[[Any], Space | dict[str, Space]],
        action_space: Space | Callable[[Any], Space],
        reset: Callable[..., Any],
        step: Callable[..., Any],
        settings: type | None = None,
        version: int = 1,
    ) -> None:
        if not isinstance(name, str):
            raise TypeError("name has the wrong type; pass a string")
        if not name:
            raise ValueError("name must not be empty; pass a non-empty name")
        if isinstance(version, (bool, np.bool_)) or not isinstance(version, (int, np.integer)):
            raise TypeError("version has the wrong type; pass a whole number")
        version_int = int(version)
        if not (0 <= version_int <= _U32_MAX):
            raise ValueError(
                f"version is {version_int}, which is out of range; "
                f"use a whole number from 0 to {_U32_MAX}"
            )
        if not callable(reset):
            raise TypeError("reset has the wrong type; pass a function")
        if not callable(step):
            raise TypeError("step has the wrong type; pass a function")

        if settings is None:
            setting_specs: list[_SettingSpec] = []
        else:
            setting_specs = _parse_settings_class(settings)

        self._name = name
        self._version = version_int
        self._state = state
        self._observation_space = observation_space
        self._action_space = action_space
        self._reset = reset
        self._step = step
        self._settings_cls = settings
        self._setting_specs = setting_specs
        self._specs_by_name = {spec.name: spec for spec in setting_specs}
        self._compiled: dict[Any, tuple[Any, Any]] = {}

    @property
    def name(self) -> str:
        """Name of the environment."""
        return self._name

    @property
    def version(self) -> int:
        """Version of the environment."""
        return self._version

    def _resolve_settings(self, given: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        known = [spec.name for spec in self._setting_specs]
        for key in given:
            if key not in self._specs_by_name:
                if not known:
                    raise TypeError(f'no setting "{key}"; this environment has no settings')
                raise TypeError(f'no setting "{key}"; use {", ".join(known)}')

        if self._settings_cls is None:
            return None, {}

        validated_given = {
            key: _validate_setting_value(self._specs_by_name[key], value, allow_none=True)
            for key, value in given.items()
        }
        instance = self._settings_cls(**validated_given)

        resolved: dict[str, Any] = {}
        for spec in self._setting_specs:
            value = getattr(instance, spec.name)
            resolved[spec.name] = _validate_setting_value(spec, value, allow_none=False)
        return instance, resolved

    def _compile(self, given: dict[str, Any]) -> CompiledEnvironment:
        # 1. Settings
        settings_instance, resolved = self._resolve_settings(given)
        settings_layout, settings_dtype, settings_record, field_map = _pack_settings(
            self._setting_specs, resolved
        )

        # 2. Spaces and state
        raw_obs = (
            self._observation_space(settings_instance)
            if callable(self._observation_space)
            else self._observation_space
        )
        single_obs, observation_parts = _validate_observation_space(raw_obs)

        raw_act = (
            self._action_space(settings_instance)
            if callable(self._action_space)
            else self._action_space
        )
        act_space = _validate_action_space(raw_act)

        raw_state = (
            self._state(settings_instance)
            if callable(self._state) and not isinstance(self._state, type)
            else self._state
        )
        state_dtype = _validate_state_dtype(raw_state)

        # 3. Compile or reuse cached compiled code
        action_key = (
            ("discrete", 1) if act_space.kind == "discrete" else ("real", act_space.shape[0])
        )
        obs_key = (
            single_obs,
            tuple((part_name, space.kind, space.shape) for part_name, space in observation_parts),
        )
        cache_key = (state_dtype, settings_layout, action_key, obs_key)

        with global_compiler_lock:
            cached = self._compiled.get(cache_key)
            if cached is None:
                cached = self._compile_pair(
                    state_dtype=state_dtype,
                    settings_dtype=settings_dtype,
                    field_map=field_map,
                    single_obs=single_obs,
                    observation_parts=observation_parts,
                    act_space=act_space,
                )
                self._compiled[cache_key] = cached
            reset_cfunc, step_cfunc = cached

        return CompiledEnvironment(
            name=self._name,
            version=self._version,
            reset_address=reset_cfunc.address,
            step_address=step_cfunc.address,
            state_size=state_dtype.itemsize,
            settings_record=settings_record,
            settings=resolved,
            observation_parts=observation_parts,
            action_space=act_space,
            code=(reset_cfunc, step_cfunc),
        )

    def _compile_pair(
        self,
        *,
        state_dtype: np.dtype[Any],
        settings_dtype: np.dtype[Any],
        field_map: list[tuple[str, tuple[int, ...] | int]],
        single_obs: bool,
        observation_parts: list[tuple[str, Space]],
        act_space: Space,
    ) -> tuple[Any, Any]:
        full_state_dtype = np.dtype([("rng", np.uint64, (4,)), ("user", state_dtype)], align=True)
        state_ptr_ty = types.CPointer(numba.from_dtype(full_state_dtype))
        settings_ptr_ty = types.CPointer(numba.from_dtype(settings_dtype))
        parts_ptr_ty = types.CPointer(types.voidptr)
        outcome_ptr_ty = types.CPointer(numba.from_dtype(_OUTCOME_DTYPE))
        action_ptr_ty = (
            types.CPointer(types.uint32)
            if act_space.kind == "discrete"
            else types.CPointer(types.float32)
        )

        settings_tuple_cls = collections.namedtuple("Settings", [name for name, _ in field_map])
        settings_expr = _format_settings_expr(field_map)
        obs_expr = _format_observation_expr(single_obs, observation_parts)
        obs_tuple_cls = (
            None
            if single_obs
            else collections.namedtuple("Observation", [name for name, _ in observation_parts])
        )
        if act_space.kind == "discrete":
            action_expr = "np.int64(carray(action_ptr, 1)[0])"
        else:
            action_expr = f"carray(action_ptr, ({act_space.shape[0]},), np.float32)"

        # These must stay functions of their own. Numba cannot print or call Python from code that is
        # inlined into a `cfunc`, and ends the process.
        user_reset = self._reset if isinstance(self._reset, Dispatcher) else njit(self._reset)
        user_step = self._step if isinstance(self._step, Dispatcher) else njit(self._step)
        helpers = _reachable_dispatchers([user_reset, user_step])

        # Numba reads its environment variables again when it compiles, if one has changed, which would
        # undo the setting below. Doing it first leaves nothing to change.
        numba.config.reload_config()
        old_boundscheck = numba.config.BOUNDSCHECK
        old_caches = [(helper, helper._cache) for helper in helpers]
        try:
            numba.config.BOUNDSCHECK = 1
            # Numba's cache on disk may hold a helper that was compiled without bounds checks.
            for helper in helpers:
                helper._cache = NullCache()
            for helper in helpers:
                if not _checked_signatures.get(helper, set()).issuperset(helper.signatures):
                    helper.recompile()
                    _checked_signatures[helper] = set(helper.signatures)

            namespace: dict[str, Any] = {
                "np": np,
                "carray": carray,
                "SettingsTuple": settings_tuple_cls,
                "ObservationTuple": obs_tuple_cls,
                "user_reset": user_reset,
                "user_step": user_step,
            }
            reset_source = (
                "def reset_wrapper(state_ptr, settings_ptr, parts, outcome_ptr):\n"
                "    record = carray(state_ptr, 1)[0]\n"
                "    raw_settings = carray(settings_ptr, 1)[0]\n"
                f"    settings = {settings_expr}\n"
                f"    observation = {obs_expr}\n"
                "    user_reset(record.user, record.rng, settings, observation)\n"
                "    out = carray(outcome_ptr, 1)[0]\n"
                "    out.finished = np.uint8(1)\n"
            )
            step_source = (
                "def step_wrapper(state_ptr, settings_ptr, action_ptr, parts, outcome_ptr):\n"
                "    record = carray(state_ptr, 1)[0]\n"
                "    raw_settings = carray(settings_ptr, 1)[0]\n"
                f"    settings = {settings_expr}\n"
                f"    action = {action_expr}\n"
                f"    observation = {obs_expr}\n"
                "    reward, terminated, truncated = user_step(\n"
                "        record.user, record.rng, settings, action, observation\n"
                "    )\n"
                "    out = carray(outcome_ptr, 1)[0]\n"
                "    out.reward = np.float32(reward)\n"
                "    out.terminated = np.uint8(1 if terminated else 0)\n"
                "    out.truncated = np.uint8(1 if truncated else 0)\n"
                "    out.finished = np.uint8(1)\n"
            )
            exec(reset_source, namespace)
            exec(step_source, namespace)

            reset_sig = types.void(state_ptr_ty, settings_ptr_ty, parts_ptr_ty, outcome_ptr_ty)
            step_sig = types.void(
                state_ptr_ty,
                settings_ptr_ty,
                action_ptr_ty,
                parts_ptr_ty,
                outcome_ptr_ty,
            )

            try:
                reset_cfunc = cfunc(reset_sig)(namespace["reset_wrapper"])
            except Exception as err:
                raise _compile_error(self._name, "reset", state_dtype, err) from err

            try:
                step_cfunc = cfunc(step_sig)(namespace["step_wrapper"])
            except Exception as err:
                raise _compile_error(self._name, "step", state_dtype, err) from err

            for helper in helpers:
                _checked_signatures[helper] = set(helper.signatures)
            return reset_cfunc, step_cfunc
        finally:
            numba.config.BOUNDSCHECK = old_boundscheck
            for helper, cache in old_caches:
                helper._cache = cache


class RuleError(AssertionError):
    """A rule that an environment breaks, and what happened."""

    def __init__(self, rule: str, detail: str) -> None:
        super().__init__(f"broken rule: {rule}. {detail}")
        self.rule = rule
        self.detail = detail


def check_environment(environment: Environment, /, **settings: Any) -> None:
    """Tests `environment` with these settings against the rules that every batch relies on.

    Meant for an author's own tests. It plays several seeded episodes with fixed actions, and stops
    each after 10,000 steps. Raises RuleError for the first rule that is broken, RuntimeError if
    `reset` or `step` raises an exception, and the errors of `Batch` for a wrong setting or code
    that does not compile.
    """
    if not isinstance(environment, Environment):
        raise TypeError("environment has the wrong type; pass a rusty_gym.numba.Environment")
    broken = environment._compile(settings).broken_rule()
    if broken is not None:
        raise RuleError(*broken)
