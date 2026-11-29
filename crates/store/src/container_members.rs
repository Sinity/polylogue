//! Checks a container membership before it is stored: positions and
//! lengths fit, the kind and format are named, and no container holds itself.
use crate::{Batch, InContainer, Result, StoreError};
pub(crate) fn container_of(batch: &Batch) -> Option<&InContainer> {
    batch.observation.as_ref()?.container.as_ref()
}

/// The membership's shape, through every container it is nested in.
pub(crate) fn check_shape(container: &InContainer) -> Result<InContainer> {
    let mut level = Some(container);
    let mut seen = Vec::new();
    while let Some(container) = level {
        for value in [
            container.position,
            container.container_length,
            container.member_count,
        ]
        .into_iter()
        .chain(container.stored_length)
        .chain(
            container
                .directories
                .iter()
                .map(|directory| directory.position),
        ) {
            i64::try_from(value).map_err(|_| {
                StoreError::Internal("a container position or length exceeds SQLite's range".into())
            })?;
        }
        if container.kind.is_empty() || container.format.is_empty() {
            return Err(StoreError::Internal(
                "a container member's kind or format is empty".into(),
            ));
        }
        if seen.contains(&container.container) {
            return Err(StoreError::Internal("a container holds itself".into()));
        }
        seen.push(container.container);
        level = container.within.as_deref();
    }
    Ok(container.clone())
}
#[cfg(test)]
mod tests;
