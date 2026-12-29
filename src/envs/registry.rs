use std::{collections::BTreeMap, fmt, marker::PhantomData};

use crate::core::batch::Batch;
use crate::envs::{
    cartpole::CartPoleConfig,
    gridworld::GridWorldConfig,
    minigrid::{door_key::MiniGridDoorKeyConfig, empty::MiniGridEmptyConfig},
    pendulum::PendulumConfig,
    pong::PongConfig,
    setting::Value,
    spec::{BatchSpec, BatchSpecError, EnvConfig, PreparedBatch, prepare_config},
};
use crate::open::OpenError;

/// Description of one setting of a registered environment.
#[derive(Debug, Clone, PartialEq)]
pub struct SettingInfo {
    pub name: String,
    pub default: Value,
    pub description: String,
}

/// Description of a registered environment, its version and its settings.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvInfo {
    pub name: String,
    pub version: u32,
    pub settings: Vec<SettingInfo>,
}

/// Errors returned when adding an environment to a [`Registry`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RegistryError {
    EmptyName,
    DuplicateName { name: String },
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegistryError::EmptyName => {
                write!(
                    f,
                    "environment name must not be empty; choose a non-empty name"
                )
            }
            RegistryError::DuplicateName { name } => {
                write!(
                    f,
                    "environment {name:?} is already registered; choose a unique name"
                )
            }
        }
    }
}

impl std::error::Error for RegistryError {}

trait Entry: Send + Sync {
    fn info(&self) -> EnvInfo;
    fn version(&self) -> u32;
    fn prepare(
        &self,
        settings: &[(String, Value)],
    ) -> Result<Box<dyn PreparedBatch>, BatchSpecError>;
}

struct ConfigEntry<C: EnvConfig>(PhantomData<fn() -> C>);

impl<C: EnvConfig> Entry for ConfigEntry<C> {
    fn info(&self) -> EnvInfo {
        let defaults = C::default().resolved().list();
        let descriptions = C::describe();
        let settings = defaults
            .into_iter()
            .map(|(name, default)| {
                let description = descriptions
                    .iter()
                    .find(|(desc_name, _)| *desc_name == name)
                    .map(|(_, desc)| desc.clone())
                    .unwrap_or_default();
                SettingInfo {
                    name: name.to_string(),
                    default,
                    description,
                }
            })
            .collect();
        EnvInfo {
            name: C::NAME.to_string(),
            version: C::VERSION,
            settings,
        }
    }

    fn version(&self) -> u32 {
        C::VERSION
    }

    fn prepare(
        &self,
        settings: &[(String, Value)],
    ) -> Result<Box<dyn PreparedBatch>, BatchSpecError> {
        let mut config = C::default();
        for (name, value) in settings {
            config
                .set(name, value)
                .map_err(BatchSpecError::Environment)?;
        }
        prepare_config(config)
    }
}

/// Environments registered by name, sorted alphabetically.
pub struct Registry {
    entries: BTreeMap<String, Box<dyn Entry>>,
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

impl Registry {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Registry {
            entries: BTreeMap::new(),
        }
    }

    /// Creates a registry containing the built-in environments.
    pub fn with_builtins() -> Self {
        let mut registry = Registry::new();
        registry
            .add::<CartPoleConfig>()
            .expect("built-in CartPole name is unique and non-empty");
        registry
            .add::<GridWorldConfig>()
            .expect("built-in GridWorld name is unique and non-empty");
        registry
            .add::<MiniGridDoorKeyConfig>()
            .expect("built-in MiniGridDoorKey name is unique and non-empty");
        registry
            .add::<MiniGridEmptyConfig>()
            .expect("built-in MiniGridEmpty name is unique and non-empty");
        registry
            .add::<PendulumConfig>()
            .expect("built-in Pendulum name is unique and non-empty");
        registry
            .add::<PongConfig>()
            .expect("built-in Pong name is unique and non-empty");
        registry
    }

    /// Registers `C` under `C::NAME`.
    /// Fails with [`RegistryError::EmptyName`] if `C::NAME` is empty or
    /// [`RegistryError::DuplicateName`] if that name is already registered.
    pub fn add<C: EnvConfig>(&mut self) -> Result<(), RegistryError> {
        if C::NAME.is_empty() {
            return Err(RegistryError::EmptyName);
        }
        let name = C::NAME.to_string();
        if self.entries.contains_key(&name) {
            return Err(RegistryError::DuplicateName { name });
        }
        self.entries
            .insert(name, Box::new(ConfigEntry::<C>(PhantomData)));
        Ok(())
    }

    /// Returns information about every registered environment, sorted by name, with resolved
    /// defaults.
    pub fn environments(&self) -> Vec<EnvInfo> {
        self.entries.values().map(|entry| entry.info()).collect()
    }

    /// Opens a batch in-process. A named spec is looked up in this registry; a spec made from a
    /// config uses that config directly.
    /// Fails with [`OpenError::Spec`] if the environment is unknown, a setting is invalid or
    /// creating the batch fails.
    pub fn open(&self, spec: &BatchSpec) -> Result<Box<dyn Batch>, OpenError> {
        let prepared = spec
            .prepare_in_process(Some(self))
            .map_err(OpenError::Spec)?;
        prepared
            .build(spec.count, spec.autoreset)
            .map_err(OpenError::Spec)
    }

    pub(crate) fn known_names(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    pub(crate) fn version_of(&self, name: &str) -> Result<u32, BatchSpecError> {
        self.entries
            .get(name)
            .map(|entry| entry.version())
            .ok_or_else(|| BatchSpecError::UnknownEnvironment {
                name: name.to_string(),
                known: self.known_names(),
            })
    }

    pub(crate) fn prepare_named(
        &self,
        name: &str,
        settings: &[(String, Value)],
    ) -> Result<Box<dyn PreparedBatch>, BatchSpecError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| BatchSpecError::UnknownEnvironment {
                name: name.to_string(),
                known: self.known_names(),
            })?;
        entry.prepare(settings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        environment::{Environment, StepError, StepOutcome},
        layout::{Array, Discrete},
        spaces::{ActionSpace, ObservationSpace, Space},
    };
    use crate::envs::setting::SettingError;
    use crate::settings;

    settings! {
        #[derive(Copy)]
        struct EmptyNameConfig {
            pub size: usize = 2,
        }
    }

    struct DummyEnv;

    impl Environment for DummyEnv {
        type Action = Discrete;
        type Observation = Array<f32>;

        fn action_space(&self) -> ActionSpace {
            ActionSpace::Discrete(2)
        }

        fn observation_space(&self) -> ObservationSpace {
            ObservationSpace::single(
                "state",
                Space::Real {
                    shape: vec![1],
                    low: vec![0.0],
                    high: vec![1.0],
                    labels: vec![],
                },
            )
        }

        fn reset_into(&mut self, _seed: Option<u64>, observation: &mut [f32]) {
            observation[0] = 0.0;
        }

        fn step_into(
            &mut self,
            _action: u32,
            observation: &mut [f32],
        ) -> Result<StepOutcome, StepError> {
            observation[0] = 1.0;
            Ok(StepOutcome {
                reward: 0.0,
                terminated: false,
                truncated: false,
            })
        }
    }

    impl EnvConfig for EmptyNameConfig {
        const NAME: &'static str = "";
        const VERSION: u32 = 1;
        type Env = DummyEnv;

        fn build(&self) -> Result<Self::Env, SettingError> {
            Ok(DummyEnv)
        }
    }

    #[test]
    fn test_builtins_are_sorted_and_resolved() {
        let registry = Registry::with_builtins();
        let envs = registry.environments();
        let names: Vec<&str> = envs.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "CartPole",
                "GridWorld",
                "MiniGridDoorKey",
                "MiniGridEmpty",
                "Pendulum",
                "Pong",
            ]
        );
        assert!(envs.iter().all(|e| e.version == 1));

        let grid = envs.iter().find(|e| e.name == "GridWorld").unwrap();
        let goal = grid.settings.iter().find(|s| s.name == "goal_pos").unwrap();
        assert_eq!(goal.default, Value::from((4i32, 4i32)));
        assert!(goal.description.contains("far corner"));

        let empty = envs.iter().find(|e| e.name == "MiniGridEmpty").unwrap();
        let empty_steps = empty
            .settings
            .iter()
            .find(|s| s.name == "max_steps")
            .unwrap();
        assert_eq!(empty_steps.default, Value::Whole(256));

        let doorkey = envs.iter().find(|e| e.name == "MiniGridDoorKey").unwrap();
        let doorkey_steps = doorkey
            .settings
            .iter()
            .find(|s| s.name == "max_steps")
            .unwrap();
        assert_eq!(doorkey_steps.default, Value::Whole(640));
    }

    #[test]
    fn test_add_rejects_empty_and_duplicate_names() {
        let mut registry = Registry::new();
        assert_eq!(
            registry.add::<EmptyNameConfig>(),
            Err(RegistryError::EmptyName)
        );
        assert!(registry.add::<CartPoleConfig>().is_ok());
        assert_eq!(
            registry.add::<CartPoleConfig>(),
            Err(RegistryError::DuplicateName {
                name: "CartPole".to_string(),
            })
        );
    }

    #[test]
    fn test_registry_open_uses_named_and_typed_specs() {
        let registry = Registry::with_builtins();
        let named = BatchSpec::named("GridWorld", 2).set("grid_size", (4, 6));
        let batch = registry.open(&named).unwrap();
        let desc = batch.env().unwrap();
        assert_eq!(desc.name, "GridWorld");
        assert_eq!(desc.version, 1);
        assert!(
            desc.settings
                .contains(&("goal_pos".to_string(), Value::from((3i32, 5i32))))
        );

        // An empty registry still opens a typed spec, because typed specs do not look up names.
        let empty = Registry::new();
        let typed = BatchSpec::new(CartPoleConfig::default(), 2);
        assert!(empty.open(&typed).is_ok());
        assert!(matches!(
            empty.open(&BatchSpec::named("CartPole", 2)).err(),
            Some(OpenError::Spec(BatchSpecError::UnknownEnvironment {
                name,
                known,
            })) if name == "CartPole" && known.is_empty()
        ));
    }
}
