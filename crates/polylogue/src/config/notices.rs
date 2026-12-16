//! A deployment supplies the outlets. A rule can only name them.
use super::Error;
use serde::Deserialize;
use signal_delivery::outlets::{Loopback, OutletSettings, Outlets};
use std::path::Path;

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Deployment {
    #[serde(default)]
    outlets: OutletSettings,
}

pub(super) fn read(path: &Path) -> Result<Outlets, Error> {
    let deployment: Deployment = super::optional_file(path)?
        .map(|text| {
            toml::from_str(&text)
                .map_err(|error| Error::Invalid(format!("{}: {error}", path.display())))
        })
        .transpose()?
        .unwrap_or_default();
    Outlets::new(deployment.outlets, &["claude", "codex"], Loopback::Refused)
        .map_err(|error| Error::Invalid(format!("{}: {error}", path.display())))
}
