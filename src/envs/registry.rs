use std::{collections::BTreeMap, fmt, marker::PhantomData};

use crate::core::batch::Batch;
#[cfg(feature = "minigrid")]
use crate::envs::minigrid::{door_key::MiniGridDoorKeyConfig, empty::MiniGridEmptyConfig};
use crate::envs::{
    cartpole::CartPoleConfig,
    gridworld::GridWorldConfig,
    pendulum::PendulumConfig,
    pong::PongConfig,
    setting::Value,
    spec::{BatchSpec, BatchSpecError, EnvConfig, PreparedBatch, prepare_config},
};
use crate::open::OpenError;
use crate::remote::protocol::{
    MAX_LIST_DEPTH, MAX_LIST_LEN, MAX_NAME_LEN, MAX_SETTINGS, MAX_TEXT_LEN, MAX_VALUES,
    encode_listing,
};

/// Description of one setting of a registered environment.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SettingInfo {
    pub name: String,
    pub default: Value,
    pub description: String,
}

/// Description of a registered environment, its version and its settings.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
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
    DuplicateName {
        name: String,
    },
    /// A listing could not carry the environment with those already added, so no client could list
    /// any.
    TooLarge {
        name: String,
        reason: String,
    },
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
            RegistryError::TooLarge { name, reason } => {
                write!(f, "environment {name:?} is too large to list: {reason}")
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

/// Describes `C` as a listing sends it, with the resolved settings of `config` as the defaults.
pub(crate) fn describe_env<C: EnvConfig>(config: &C) -> EnvInfo {
    let descriptions = C::describe();
    let settings = config
        .resolved()
        .list()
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

/// Says which name, setting or description of `env` is too long to send, or returns `None`.
pub(crate) fn message_problem(env: &EnvInfo) -> Option<String> {
    fn length(what: &str, len: usize, limit: usize) -> Result<(), String> {
        if len > limit {
            return Err(format!("{what} has {len} bytes; use at most {limit}"));
        }
        Ok(())
    }

    fn check_value(
        setting: &str,
        value: &Value,
        depth: usize,
        values: &mut usize,
    ) -> Result<(), String> {
        if *values >= MAX_VALUES {
            return Err(format!(
                "the settings hold more than {MAX_VALUES} values; use at most {MAX_VALUES}"
            ));
        }
        *values += 1;
        match value {
            Value::Text(text) => {
                let what = format!("the value of setting {setting}");
                length(&what, text.len(), MAX_TEXT_LEN)
            }
            Value::List(_) if depth >= MAX_LIST_DEPTH => Err(format!(
                "the value of setting {setting} nests lists too deeply; use at most {MAX_LIST_DEPTH} levels"
            )),
            Value::List(items) if items.len() > MAX_LIST_LEN => Err(format!(
                "the value of setting {setting} has a list of {} items; use at most {MAX_LIST_LEN}",
                items.len()
            )),
            Value::List(items) => items
                .iter()
                .try_for_each(|item| check_value(setting, item, depth + 1, values)),
            _ => Ok(()),
        }
    }

    let check = || -> Result<(), String> {
        if env.settings.len() > MAX_SETTINGS {
            return Err(format!(
                "there are {} settings; declare at most {MAX_SETTINGS}",
                env.settings.len()
            ));
        }
        length("the name", env.name.len(), MAX_NAME_LEN)?;
        let mut values = 0;
        for SettingInfo {
            name,
            default,
            description,
        } in &env.settings
        {
            length("a setting name", name.len(), MAX_NAME_LEN)?;
            check_value(name, default, 0, &mut values)?;
            let what = format!("the description of setting {name}");
            length(&what, description.len(), MAX_TEXT_LEN)?;
        }
        Ok(())
    };
    check().err()
}

impl<C: EnvConfig> Entry for ConfigEntry<C> {
    fn info(&self) -> EnvInfo {
        describe_env(&C::default())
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
        #[cfg(feature = "minigrid")]
        registry
            .add::<MiniGridDoorKeyConfig>()
            .expect("built-in MiniGridDoorKey name is unique and non-empty");
        #[cfg(feature = "minigrid")]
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
    /// Fails with [`RegistryError::EmptyName`] if `C::NAME` is empty,
    /// [`RegistryError::TooLarge`] if a listing could not carry its name, settings, descriptions
    /// or defaults, or [`RegistryError::DuplicateName`] if that name is already registered.
    pub fn add<C: EnvConfig>(&mut self) -> Result<(), RegistryError> {
        if C::NAME.is_empty() {
            return Err(RegistryError::EmptyName);
        }
        let name = C::NAME.to_string();
        if self.entries.contains_key(&name) {
            return Err(RegistryError::DuplicateName { name });
        }
        let info = describe_env(&C::default());
        if let Some(reason) = message_problem(&info) {
            return Err(RegistryError::TooLarge { name, reason });
        }
        // One listing carries every environment, so each may fit while all of them do not.
        let mut listed = self.environments();
        listed.push(info);
        if let Err(err) = encode_listing(&listed, &mut Vec::new()) {
            let reason = format!("the whole listing does not fit in a message ({err})");
            return Err(RegistryError::TooLarge { name, reason });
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
    use std::time::Duration;

    use super::*;
    use crate::core::{
        environment::{Environment, StepError, StepOutcome},
        layout::{Array, Discrete},
        spaces::{ActionSpace, ObservationSpace, Space},
    };
    use crate::envs::setting::{SettingError, Settings};
    use crate::open::{Location, environments};
    use crate::remote::protocol::MAX_LISTING_MESSAGE;
    use crate::remote::{
        client::RemoteConfig,
        server::{Server, ServerConfig},
    };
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
            [
                "CartPole",
                "GridWorld",
                #[cfg(feature = "minigrid")]
                "MiniGridDoorKey",
                #[cfg(feature = "minigrid")]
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

        #[cfg(feature = "minigrid")]
        {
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

    const LONG_NAME: &str = match std::str::from_utf8(&[b'n'; MAX_NAME_LEN + 1]) {
        Ok(name) => name,
        Err(_) => panic!("the name is ASCII"),
    };

    settings! {
        #[derive(Copy)]
        struct LongNameConfig {
            pub size: usize = 2,
        }
    }

    impl EnvConfig for LongNameConfig {
        const NAME: &'static str = LONG_NAME;
        const VERSION: u32 = 1;
        type Env = DummyEnv;

        fn build(&self) -> Result<Self::Env, SettingError> {
            Ok(DummyEnv)
        }
    }

    /// `COUNT` settings, each with a description of `LEN` bytes.
    #[derive(Debug, Clone, Default)]
    struct WordyConfig<const COUNT: usize, const LEN: usize>;

    impl<const COUNT: usize, const LEN: usize> Settings for WordyConfig<COUNT, LEN> {
        fn list(&self) -> Vec<(&'static str, Value)> {
            vec![("size", Value::Whole(2)); COUNT]
        }

        fn describe() -> Vec<(&'static str, String)> {
            vec![("size", "d".repeat(LEN))]
        }

        fn set(&mut self, _setting: &str, _value: &Value) -> Result<(), SettingError> {
            Ok(())
        }
    }

    impl<const COUNT: usize, const LEN: usize> EnvConfig for WordyConfig<COUNT, LEN> {
        const NAME: &'static str = "Wordy";
        const VERSION: u32 = 1;
        type Env = DummyEnv;

        fn build(&self) -> Result<Self::Env, SettingError> {
            Ok(DummyEnv)
        }
    }

    #[derive(Debug, Clone, Default)]
    struct OtherWordyConfig(WordyConfig<150, MAX_TEXT_LEN>);

    impl Settings for OtherWordyConfig {
        fn list(&self) -> Vec<(&'static str, Value)> {
            self.0.list()
        }

        fn describe() -> Vec<(&'static str, String)> {
            WordyConfig::<150, MAX_TEXT_LEN>::describe()
        }

        fn set(&mut self, setting: &str, value: &Value) -> Result<(), SettingError> {
            self.0.set(setting, value)
        }
    }

    impl EnvConfig for OtherWordyConfig {
        const NAME: &'static str = "OtherWordy";
        const VERSION: u32 = 1;
        type Env = DummyEnv;

        fn build(&self) -> Result<Self::Env, SettingError> {
            Ok(DummyEnv)
        }
    }

    fn info(name: &str, default: Value, description: &str) -> EnvInfo {
        EnvInfo {
            name: "Env".to_string(),
            version: 1,
            settings: vec![SettingInfo {
                name: name.to_string(),
                default,
                description: description.to_string(),
            }],
        }
    }

    #[track_caller]
    fn assert_too_large<C: EnvConfig>(said: &str) {
        let mut registry = Registry::new();
        match registry.add::<C>() {
            Err(RegistryError::TooLarge { name, reason }) => {
                assert_eq!(name, C::NAME);
                assert!(reason.contains(said), "{reason}");
            }
            other => panic!("expected TooLarge, got {other:?}"),
        }
        assert!(registry.environments().is_empty());
    }

    #[test]
    fn test_listing_limits_are_exact() {
        let name = "n".repeat(MAX_NAME_LEN);
        let text = "t".repeat(MAX_TEXT_LEN);
        let list = Value::List(vec![Value::None; MAX_LIST_LEN]);
        let mut nested = Value::None;
        for _ in 0..MAX_LIST_DEPTH {
            nested = Value::List(vec![nested]);
        }
        for fits in [
            info(&name, Value::Text(text.clone()), &text),
            info("list", list, ""),
            info("nested", nested.clone(), ""),
        ] {
            assert_eq!(message_problem(&fits), None);
        }

        let long_name = "n".repeat(MAX_NAME_LEN + 1);
        let long_text = "t".repeat(MAX_TEXT_LEN + 1);
        let long_list = Value::List(vec![Value::None; MAX_LIST_LEN + 1]);
        let mut long_env_name = info("size", Value::None, "");
        long_env_name.name = long_name.clone();
        for too_large in [
            long_env_name,
            info(&long_name, Value::None, ""),
            info("text", Value::Text(long_text.clone()), ""),
            info("description", Value::None, &long_text),
            info("list", long_list, ""),
            info("nested", Value::List(vec![nested]), ""),
        ] {
            assert!(message_problem(&too_large).is_some(), "{too_large:?}");
        }

        // Exact MAX_VALUES passes; one more fails and names the settings and the limit.
        let env_with_values = |mut remaining: usize| {
            let leaf = Value::List(vec![Value::None; MAX_LIST_LEN]);
            let two_level = Value::List(vec![leaf.clone(); MAX_LIST_LEN]);
            let two_level_values = 1 + MAX_LIST_LEN * (1 + MAX_LIST_LEN);
            let one_level_values = 1 + MAX_LIST_LEN;
            let mut settings = Vec::new();
            while remaining >= two_level_values {
                settings.push(SettingInfo {
                    name: format!("s{}", settings.len()),
                    default: two_level.clone(),
                    description: String::new(),
                });
                remaining -= two_level_values;
            }
            while remaining >= one_level_values {
                settings.push(SettingInfo {
                    name: format!("s{}", settings.len()),
                    default: leaf.clone(),
                    description: String::new(),
                });
                remaining -= one_level_values;
            }
            if remaining >= 2 {
                settings.push(SettingInfo {
                    name: format!("s{}", settings.len()),
                    default: Value::List(vec![Value::None; remaining - 1]),
                    description: String::new(),
                });
                remaining = 0;
            }
            if remaining == 1 {
                settings.push(SettingInfo {
                    name: format!("s{}", settings.len()),
                    default: Value::None,
                    description: String::new(),
                });
            }
            EnvInfo {
                name: "Env".to_string(),
                version: 1,
                settings,
            }
        };
        assert_eq!(message_problem(&env_with_values(MAX_VALUES)), None);
        let problem = message_problem(&env_with_values(MAX_VALUES + 1)).unwrap();
        assert!(problem.contains("settings"), "{problem}");
        assert!(problem.contains(&MAX_VALUES.to_string()), "{problem}");
    }

    #[test]
    fn test_add_rejects_what_a_listing_cannot_carry() {
        assert_too_large::<LongNameConfig>("the name");
        assert_too_large::<WordyConfig<1, { MAX_TEXT_LEN + 1 }>>("description");
        assert_too_large::<WordyConfig<{ MAX_SETTINGS + 1 }, 1>>("settings");
        // Each part fits, but together they do not.
        assert_too_large::<WordyConfig<{ MAX_SETTINGS }, { MAX_TEXT_LEN }>>("listing");

        // Two environments fit one by one, but not in the same listing.
        let mut registry = Registry::with_builtins();
        registry
            .add::<WordyConfig<150, { MAX_TEXT_LEN }>>()
            .unwrap();
        let names = registry.known_names();
        let second = registry.add::<OtherWordyConfig>();
        assert!(
            matches!(second, Err(RegistryError::TooLarge { .. })),
            "{second:?}"
        );
        assert_eq!(registry.known_names(), names);
    }

    #[test]
    fn test_largest_accepted_environment_is_listed_by_a_server() {
        // 255 settings of 4,101 bytes each come within a few thousand bytes of the largest listing.
        type Largest = WordyConfig<255, { MAX_TEXT_LEN - 16 }>;
        let size = 12 + 4 + "Wordy".len() + 255 * (8 + 9 + 4 + MAX_TEXT_LEN - 16);
        assert!(MAX_LISTING_MESSAGE - size < 4096);

        let mut registry = Registry::new();
        registry.add::<Largest>().unwrap();
        let server = Server::bind(
            ServerConfig {
                address: "127.0.0.1:0".to_string(),
                ..Default::default()
            },
            registry,
        )
        .unwrap();
        let address = server.local_addr().unwrap().to_string();
        std::thread::spawn(move || server.run());

        let listed = environments(&Location::Remote(RemoteConfig {
            timeout: Duration::from_secs(10),
            ..RemoteConfig::new(address)
        }))
        .unwrap();
        assert_eq!(listed[0].settings.len(), 255);
    }
}
